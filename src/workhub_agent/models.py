"""Value types shared across layers: query results and chart specifications."""

import json
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list[Any]]
    truncated: bool

    def to_json(self, result_id: str | None = None) -> str:
        payload: dict[str, Any] = {"result_id": result_id} if result_id else {}
        payload |= {
            "columns": self.columns,
            "rows": self.rows,
            "row_count": len(self.rows),
            "truncated": self.truncated,
        }

        if self.truncated:
            payload["hint"] = "Results truncated.Process data efficiently.Use filter or grouping."

        return json.dumps(payload, default=str, ensure_ascii=False)


@dataclass(frozen=True)
class SavedResult:
    """DBMS query results with the chart purpose."""

    purpose: str
    result: QueryResult


ChartType = Literal["bar", "line", "pie"]
# How the client formats values: count (ширхэг), money (MNT, compact «сая ₮»), percent, number.
ChartUnit = Literal["count", "money", "percent", "number"]


class Dataset(BaseModel):
    label: str
    data: list[float | None]


class ChartSpec(BaseModel):
    """Chart.js graphics specification."""

    id: str
    type: ChartType
    title: str
    labels: list[str]
    datasets: list[Dataset]
    x_title: str
    y_title: str
    source: str
    unit: ChartUnit = "number"


# --- dashboards ---------------------------------------------------------------------------------
# A dashboard is one row-level query plus a layout. The rows go to the browser, which filters and
# aggregates them itself, so changing a filter costs no model call. The model sees only a summary.

DashboardColumnKind = Literal["category", "month", "number"]
PanelType = Literal[
    "timeline", "donut", "pie", "bar", "stacked_bar", "month_bars", "radar", "funnel", "table"
]
PanelWidth = Literal[4, 6, 8, 12]
KpiTone = Literal["neutral", "good", "bad", "warning", "accent"]


class DashboardColumn(BaseModel):
    name: str  # column of the query result
    label: str  # Mongolian name shown to the user
    kind: DashboardColumnKind
    unit: ChartUnit  # how a number column is formatted; ignored for the other kinds


class Segment(BaseModel):
    """A named set of rows: those whose `column` is one of `values`, or every row when `column`
    is None."""

    label: str
    column: str | None
    values: list[str]


class Kpi(BaseModel):
    label: str
    segment: Segment
    value: str | None  # number column to sum; None counts rows
    tone: KpiTone
    show_share: bool  # also show the segment's share of all filtered rows


class Panel(BaseModel):
    type: PanelType
    title: str
    width: PanelWidth
    column: str | None  # category column to group by (donut, pie, bar, stacked_bar)
    stack_by: str | None  # category column split into stacks (stacked_bar, month_bars)
    value: str | None  # number column to sum; None counts rows
    top: int | None  # largest groups kept (bar, stacked_bar, donut, pie)
    segments: list[Segment]  # timeline lines, radar axes or funnel stages
    cumulative: bool  # timeline: running totals
    columns: list[str]  # table columns


class DashboardSpec(BaseModel):
    """What the client needs to lay out a dashboard. The rows come separately."""

    kind: Literal["dashboard"] = "dashboard"
    id: str
    title: str
    subtitle: str
    columns: list[DashboardColumn]
    filters: list[str]
    kpis: list[Kpi]
    panels: list[Panel]


class SavedDashboard(DashboardSpec):
    """The stored form: also the query, so the rows can be fetched again with the reader's
    current access. Never sent to the client."""

    sql: str


class DashboardData(BaseModel):
    columns: list[str]
    rows: list[list[str | float | None]]
    truncated: bool
