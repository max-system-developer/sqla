from collections.abc import Callable, Sequence
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from workhub_agent.models import ChartSpec, ChartType, ChartUnit, Dataset, SavedResult

MAX_SERIES = 8
MAX_PIE_SLICES = 8


class ChartRejected(ValueError):
    """Charts not constructed from the current data."""


def _number(value: Any, column: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ChartRejected(
            f"""Column '{column}' is not numeric (found {value!r}).
            Plot aggregate column like COUNT, SUM or AVG."""
        )
    return float(value)


QUARTERS = {1: "I", 4: "II", 7: "III", 10: "IV"}


def _as_date(value: Any) -> date | None:
    """A date, or a timestamp at midnight (what date_trunc returns); None for anything else."""
    if isinstance(value, datetime):
        return value.date() if value.time() == datetime.min.time() else None
    if isinstance(value, date):
        return value
    return None


def _date_format(dates: Sequence[date]) -> Callable[[date], str]:
    """Picks the coarsest label the dates allow: year, quarter, month or day."""
    if all(d.day == 1 for d in dates):
        months = {d.month for d in dates}
        if months == {1}:
            return lambda d: str(d.year)
        steps = [
            (b.year - a.year) * 12 + b.month - a.month
            for a, b in zip(sorted(dates), sorted(dates)[1:], strict=False)
        ]
        if months <= set(QUARTERS) and len(dates) > 1 and all(s % 3 == 0 for s in steps):
            return lambda d: f"{d.year} {QUARTERS[d.month]} улирал"
        return lambda d: f"{d.year}.{d.month:02d}"
    return lambda d: f"{d.year}.{d.month:02d}.{d.day:02d}"


def _labeler(values: Sequence[Any]) -> Callable[[Any], str]:
    """Labels for the x values: dates read as «2026.01», «2026 III улирал» or «2026»."""
    dates = [_as_date(v) for v in values if v is not None]
    if dates and all(d is not None for d in dates):
        fmt = _date_format([d for d in dates if d is not None])
    else:
        fmt = None

    def label(value: Any) -> str:
        if value is None:
            return "(хоосон)"
        if fmt is not None:
            day = _as_date(value)
            if day is not None:
                return fmt(day)
        if isinstance(value, datetime):
            return value.strftime("%Y.%m.%d %H:%M")
        if isinstance(value, date):
            return value.isoformat()
        return str(value)

    return label


def build_chart(
    chart_id: str,
    result_id: str,
    saved: SavedResult,
    *,
    kind: ChartType,
    x: str,
    y: list[str],
    series: str | None,
    title: str,
    y_title: str,
    max_points: int,
    x_title: str = "",
    y_labels: Sequence[str] | None = None,
    unit: ChartUnit = "number",
) -> ChartSpec:
    result = saved.result
    if result.truncated:
        raise ChartRejected(
            f"""{result_id} was cut off at {len(result.rows)} rows, so a chart
            would be incomplete. Run an aggregated query (GROUP BY) returning
            fewer rows, then chart the result out."""
        )

    if not result.rows:
        raise ChartRejected(
            f"{result_id} has no rows. Tell user no data matched instead of charting."
        )
    missing = [c for c in [x, *y, *([series] if series else [])] if c not in result.columns]
    if missing:
        raise ChartRejected(
            f"Columns {missing} are not in {result_id}. Received columns are: {result.columns}"
        )

    if y_labels and len(y_labels) != len(y):
        raise ChartRejected(
            f"y_labels has {len(y_labels)} names for {len(y)} y columns. Give one name per column."
        )

    col_id = {name: i for i, name in enumerate(result.columns)}
    _label = _labeler([row[col_id[x]] for row in result.rows])
    names = dict(zip(y, y_labels or y, strict=True))

    if series:
        # long format -> pivot into wide format datasets
        if len(y) != 1:
            raise ChartRejected("With series=..., give exactly one y column.")

        _group = _labeler([row[col_id[series]] for row in result.rows])
        labels: dict[str, None] = {}
        groups: dict[str, dict[str, float | None]] = {}

        for row in result.rows:
            label, group = _label(row[col_id[x]]), _group(row[col_id[series]])
            labels[label] = None
            points = groups.setdefault(group, {})
            if label in points:
                raise ChartRejected(
                    f"""'{group}' has more than one row for {x} = {label} in
                    {result_id}. Aggregate with GROUP BY {x}, {series} first."""
                )
            points[label] = _number(row[col_id[y[0]]], y[0])

        label_list = list(labels)
        datasets = [
            Dataset(label=g, data=[pts.get(lb) for lb in label_list]) for g, pts in groups.items()
        ]

    else:
        label_list = [_label(row[col_id[x]]) for row in result.rows]
        if len(set(label_list)) != len(label_list):
            raise ChartRejected(
                f"""Values in '{x}' repeat in {result_id}, so it isn't one row per {x}. Aggregate with
                GROUP BY {x}, or pass series=<column> if the repeats belong to different groups."""
            )

        datasets = [
            Dataset(label=names[c], data=[_number(row[col_id[c]], c) for row in result.rows])
            for c in y
        ]

    if len(label_list) > max_points:
        raise ChartRejected(
            f"""{len(label_list)} points is too many for a readable chart (max {max_points}).
            Group into larger periods or keep the top categories, then chart the new result."""
        )
    if len(datasets) > MAX_SERIES:
        raise ChartRejected(
            f"{len(datasets)} series is too many (max {MAX_SERIES}). Keep the largest groups."
        )
    if kind == "pie" and (len(datasets) != 1 or len(label_list) > MAX_PIE_SLICES):
        raise ChartRejected(
            f"A pie shows one series with at most {MAX_PIE_SLICES} slices. Use a bar chart instead."
        )

    return ChartSpec(
        id=chart_id,
        type=kind,
        title=title,
        labels=label_list,
        datasets=datasets,
        x_title=x_title,
        y_title=y_title,
        source=saved.purpose,
        unit=unit,
    )
