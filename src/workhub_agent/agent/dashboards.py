"""Checks a dashboard the model designed against its query result and shapes the rows for the
browser. No I/O: the tool runs the query, this module only judges and converts.

Every rule here exists so that a mistake reaches the model as a message it can fix, instead of
reaching the user as an empty or broken panel.
"""

import re
from collections import Counter
from collections.abc import Sequence
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from workhub_agent.models import (
    DashboardColumn,
    DashboardData,
    DashboardSpec,
    Kpi,
    Panel,
    QueryResult,
    SavedDashboard,
    Segment,
)

MAX_KPIS = 6
MAX_PANELS = 12
MAX_TOP = 20
DEFAULT_TOP = 10
# Distinct values a category column may have before a filter list becomes unusable.
MAX_FILTER_VALUES = 300
UNKNOWN = "Тодорхойгүй"
# Words that ask for a dashboard. render_dashboard is offered to the model only when the question
# contains one, so an ordinary question never turns into a dashboard and pays nothing for it.
DASHBOARD_WORDS = re.compile(r"dash\s*-?\s*board|даш\s*-?\s*бо?а?рд|самбар", re.IGNORECASE)
MONTH = re.compile(r"^\d{4}-\d{2}")

# Which fields each panel type needs.
NEEDS_COLUMN = {"donut", "pie", "bar", "stacked_bar"}
NEEDS_MONTH = {"timeline", "month_bars"}
MIN_SEGMENTS = {"timeline": 1, "radar": 3, "funnel": 2}


class DashboardRejected(ValueError):
    """The dashboard does not fit its result; the message tells the model what to change."""


def wants_dashboard(question: str) -> bool:
    return DASHBOARD_WORDS.search(question) is not None


def public_spec(saved: SavedDashboard) -> DashboardSpec:
    """The dashboard without its query, as the client gets it."""
    return DashboardSpec.model_validate(saved.model_dump(exclude={"sql"}))


# --- values -------------------------------------------------------------------------------------


def _month(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime | date):
        return f"{value.year:04d}-{value.month:02d}"
    text = str(value)
    return text[:7] if MONTH.match(text) else None


def _category(value: Any) -> str:
    if value is None or value == "":
        return UNKNOWN
    if isinstance(value, bool):
        return "Тийм" if value else "Үгүй"
    return str(value)


def _number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float | Decimal):
        return float(value)
    try:
        return float(str(value))
    except ValueError:
        raise DashboardRejected(f"value {value!r} is not a number") from None


def shape_rows(columns: Sequence[DashboardColumn], result: QueryResult) -> DashboardData:
    """The rows the browser gets: only the dashboard's columns, months as YYYY-MM, categories as
    text (NULL becomes «Тодорхойгүй», booleans Тийм/Үгүй), numbers as floats."""
    index = {name: i for i, name in enumerate(result.columns)}
    missing = [c.name for c in columns if c.name not in index]
    if missing:
        raise DashboardRejected(f"columns {missing} are not in the result; it has {result.columns}")

    convert = {"month": _month, "category": _category, "number": _number}
    rows: list[list[str | float | None]] = []
    for raw in result.rows:
        row: list[str | float | None] = []
        for column in columns:
            try:
                row.append(convert[column.kind](raw[index[column.name]]))
            except DashboardRejected as error:
                raise DashboardRejected(f"column {column.name}: {error}") from None
        rows.append(row)
    return DashboardData(columns=[c.name for c in columns], rows=rows, truncated=result.truncated)


# --- layout -------------------------------------------------------------------------------------


def _check_columns(columns: Sequence[DashboardColumn]) -> dict[str, DashboardColumn]:
    if not columns:
        raise DashboardRejected("list the result columns the dashboard uses in `columns`")
    by_name: dict[str, DashboardColumn] = {}
    for column in columns:
        if column.name in by_name:
            raise DashboardRejected(f"column {column.name} is listed twice")
        if not column.label.strip() or column.label == column.name:
            raise DashboardRejected(f"give column {column.name} a Mongolian label")
        by_name[column.name] = column
    months = [c.name for c in columns if c.kind == "month"]
    if len(months) > 1:
        raise DashboardRejected(f"only one month column is allowed, got {months}")
    return by_name


def _require(by_name: dict[str, DashboardColumn], name: str | None, kind: str, where: str) -> None:
    if name is None:
        raise DashboardRejected(f"{where} needs a {kind} column")
    column = by_name.get(name)
    if column is None:
        raise DashboardRejected(f"{where} uses {name}, which is not in `columns`")
    if column.kind != kind:
        raise DashboardRejected(
            f"{where} uses {name} as a {kind} column, but it is a {column.kind}"
        )


def _check_value(by_name: dict[str, DashboardColumn], value: str | None, where: str) -> None:
    if value is not None:
        _require(by_name, value, "number", f"{where} value")


def _check_segment(by_name: dict[str, DashboardColumn], segment: Segment, where: str) -> None:
    if not segment.label.strip():
        raise DashboardRejected(f"{where} needs a label")
    if segment.column is None:
        if segment.values:
            raise DashboardRejected(f"{where} has values but no column")
        return
    _require(by_name, segment.column, "category", where)
    if not segment.values:
        raise DashboardRejected(f"{where} filters on {segment.column} but lists no values")


def _check_panel(by_name: dict[str, DashboardColumn], panel: Panel, n: int) -> None:
    where = f"panel {n} ({panel.type} «{panel.title}»)"
    if not panel.title.strip():
        raise DashboardRejected(f"panel {n} needs a Mongolian title")
    _check_value(by_name, panel.value, where)
    if panel.top is not None and not 1 <= panel.top <= MAX_TOP:
        raise DashboardRejected(f"{where}: top must be 1-{MAX_TOP}")

    if panel.type in NEEDS_COLUMN:
        _require(by_name, panel.column, "category", where)
    if panel.type == "stacked_bar":
        _require(by_name, panel.stack_by, "category", f"{where} stack_by")
    if panel.type == "month_bars" and panel.stack_by is not None:
        _require(by_name, panel.stack_by, "category", f"{where} stack_by")
    if panel.type in NEEDS_MONTH and not any(c.kind == "month" for c in by_name.values()):
        raise DashboardRejected(f"{where} needs a month column in `columns`")

    least = MIN_SEGMENTS.get(panel.type)
    if least is not None and len(panel.segments) < least:
        raise DashboardRejected(f"{where} needs at least {least} segments")
    for i, segment in enumerate(panel.segments, 1):
        _check_segment(by_name, segment, f"{where} segment {i}")

    if panel.type == "table":
        if not panel.columns:
            raise DashboardRejected(f"{where} lists no columns")
        unknown = [c for c in panel.columns if c not in by_name]
        if unknown:
            raise DashboardRejected(f"{where} uses {unknown}, which are not in `columns`")


def _distinct(data: DashboardData, name: str) -> Counter[str]:
    i = data.columns.index(name)
    return Counter(str(row[i]) for row in data.rows)


def _segments(kpis: Sequence[Kpi], panels: Sequence[Panel]) -> list[Segment]:
    found = [k.segment for k in kpis]
    for panel in panels:
        found.extend(panel.segments)
    return found


def build_dashboard(
    *,
    dashboard_id: str,
    title: str,
    subtitle: str,
    sql: str,
    result: QueryResult,
    columns: Sequence[DashboardColumn],
    filters: Sequence[str],
    kpis: Sequence[Kpi],
    panels: Sequence[Panel],
) -> tuple[SavedDashboard, DashboardData, list[str]]:
    """The checked dashboard, its rows, and warnings the model should read (segment values that
    match no row, usually a misspelt status)."""
    if not title.strip():
        raise DashboardRejected("give the dashboard a Mongolian title")
    if not result.rows:
        raise DashboardRejected("the query returned no rows; there is nothing to show")
    if len(kpis) > MAX_KPIS:
        raise DashboardRejected(f"at most {MAX_KPIS} KPIs")
    if not panels or len(panels) > MAX_PANELS:
        raise DashboardRejected(f"give 1-{MAX_PANELS} panels")

    by_name = _check_columns(columns)
    for name in filters:
        column = by_name.get(name)
        if column is None:
            raise DashboardRejected(f"filter {name} is not in `columns`")
        if column.kind == "number":
            raise DashboardRejected(
                f"filter {name} is a number column; filter on categories or the month"
            )
    for i, kpi in enumerate(kpis, 1):
        _check_segment(by_name, kpi.segment, f"KPI {i} «{kpi.label}»")
        _check_value(by_name, kpi.value, f"KPI {i}")
    for i, panel in enumerate(panels, 1):
        _check_panel(by_name, panel, i)

    data = shape_rows(columns, result)

    for name in filters:
        if by_name[name].kind == "category":
            count = len(_distinct(data, name))
            if count > MAX_FILTER_VALUES:
                raise DashboardRejected(
                    f"filter {name} has {count} values, too many for a list; drop it"
                )

    warnings: list[str] = []
    seen: dict[str, Counter[str]] = {}
    for segment in _segments(kpis, panels):
        if segment.column is None:
            continue
        present = seen.setdefault(segment.column, _distinct(data, segment.column))
        absent = [v for v in segment.values if v not in present]
        if absent:
            known = ", ".join(v for v, _ in present.most_common(15))
            warnings.append(
                f"segment «{segment.label}»: {absent} match no row of {segment.column} "
                f"(values present: {known})"
            )

    dashboard = SavedDashboard(
        id=dashboard_id,
        title=title.strip(),
        subtitle=subtitle.strip(),
        columns=list(columns),
        filters=list(filters),
        kpis=list(kpis),
        panels=[
            p.model_copy(update={"top": p.top or DEFAULT_TOP}) if p.type in NEEDS_COLUMN else p
            for p in panels
        ],
        sql=sql,
    )
    return dashboard, data, warnings


def summarize(dashboard: SavedDashboard, data: DashboardData) -> str:
    """What the model is told: sizes and the most common values, never the rows."""
    lines = [
        f"{len(data.rows)} rows" + (" (capped; later rows are left out)" if data.truncated else "")
    ]
    for column in dashboard.columns:
        if column.kind == "category":
            counts = _distinct(data, column.name)
            common = counts.most_common(5)
            if common[0][1] == 1:  # an identifier: its values say nothing about the data
                lines.append(f"{column.name}: {len(counts)} values, all different")
                continue
            top = ", ".join(f"{v} {n}" for v, n in common)
            lines.append(f"{column.name}: {len(counts)} values; most common {top}")
        elif column.kind == "month":
            months = sorted(v for v in _distinct(data, column.name) if v != "None")
            if months:
                lines.append(f"{column.name}: {months[0]} to {months[-1]}")
    return "\n".join(lines)
