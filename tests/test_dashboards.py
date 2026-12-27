"""render_dashboard: what is offered when, what is checked, and what reaches the browser."""

import json
from collections.abc import Callable
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import pytest
from agents import Agent, RunContextWrapper
from agents.tool_context import ToolContext

from workhub_agent.agent import tools
from workhub_agent.agent.context import AgentDeps
from workhub_agent.agent.dashboards import (
    DashboardRejected,
    build_dashboard,
    public_spec,
    shape_rows,
    wants_dashboard,
)
from workhub_agent.agent.streaming import EventTranslator
from workhub_agent.models import (
    ChartSpec,
    DashboardColumn,
    DashboardData,
    Kpi,
    Panel,
    QueryResult,
    SavedDashboard,
    Segment,
)
from workhub_agent.store.conversations import Turn

# --- when it is offered -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "question",
    [
        "Захиалгын хүсэлтийн дашбоард гаргаж өгөөч",
        "PR-ийн дашборд хэрэгтэй",
        "2026 оны хүсэлтүүдээр самбар хий",
        "make a Dashboard of payments",
        "dash-board",
    ],
)
def test_dashboard_questions_are_recognised(question: str) -> None:
    assert wants_dashboard(question)


@pytest.mark.parametrize(
    "question",
    ["Энэ сард хэдэн PR ирсэн бэ?", "Төлбөрийн хүсэлтийг сараар график болгож харуул", ""],
)
def test_other_questions_are_not(question: str) -> None:
    assert not wants_dashboard(question)


@pytest.mark.anyio
@pytest.mark.parametrize("asked", [True, False])
async def test_the_tool_is_offered_only_when_asked(
    make_deps: Callable[..., AgentDeps], asked: bool
) -> None:
    deps = make_deps()
    deps.wants_dashboard = asked
    agent = Agent[AgentDeps](name="t", tools=tools.ALL_TOOLS)

    offered = {t.name for t in await agent.get_all_tools(RunContextWrapper(deps))}

    assert ("render_dashboard" in offered) is asked
    assert {"run_query", "render_chart"} <= offered


# --- building -----------------------------------------------------------------------------------

RESULT = QueryResult(
    columns=["pr", "company", "status", "urgent", "month", "items"],
    rows=[
        ["PR-1", "Макс Өргөө ХХК", "Баталгаажсан", True, date(2026, 12, 1), 3],
        ["PR-2", "Арж капитал ХХК", "Цуцалсан", False, datetime(2026, 11, 1), Decimal("2")],
        ["PR-3", None, "Илгээсэн", None, None, None],
    ],
    truncated=False,
)

COLUMNS = [
    DashboardColumn(name="pr", label="PR дугаар", kind="category", unit="number"),
    DashboardColumn(name="company", label="Компани", kind="category", unit="number"),
    DashboardColumn(name="status", label="Төлөв", kind="category", unit="number"),
    DashboardColumn(name="urgent", label="Яаралтай", kind="category", unit="number"),
    DashboardColumn(name="month", label="Сар", kind="month", unit="number"),
    DashboardColumn(name="items", label="Мөр", kind="number", unit="count"),
]


def segment(label: str, column: str | None = None, *values: str) -> Segment:
    return Segment(label=label, column=column, values=list(values))


def panel(type_: Any, **fields: Any) -> Panel:
    base: dict[str, Any] = {
        "type": type_,
        "title": "Самбар",
        "width": 6,
        "column": None,
        "stack_by": None,
        "value": None,
        "top": None,
        "segments": [],
        "cumulative": False,
        "columns": [],
    }
    return Panel.model_validate(base | fields)


KPIS = [
    Kpi(label="Нийт", segment=segment("Нийт"), value=None, tone="neutral", show_share=False),
    Kpi(
        label="Баталгаажсан",
        segment=segment("Баталгаажсан", "status", "Баталгаажсан"),
        value=None,
        tone="good",
        show_share=True,
    ),
]

PANELS = [
    panel(
        "timeline",
        width=12,
        cumulative=True,
        segments=[segment("Нийт"), segment("Цуцалсан", "status", "Цуцалсан")],
    ),
    panel("donut", column="status"),
    panel("stacked_bar", column="company", stack_by="status", top=5),
    panel("table", columns=["pr", "status", "items"]),
]


def build(**overrides: Any) -> tuple[SavedDashboard, DashboardData, list[str]]:
    arguments: dict[str, Any] = {
        "dashboard_id": "Dashboard_1",
        "title": "Захиалгын хүсэлтийн самбар",
        "subtitle": "Хүсэлт бүр нэг мөр",
        "sql": "SELECT 1",
        "result": RESULT,
        "columns": COLUMNS,
        "filters": ["status", "company", "month"],
        "kpis": KPIS,
        "panels": PANELS,
    }
    return build_dashboard(**(arguments | overrides))


def test_rows_reach_the_browser_in_display_form() -> None:
    dashboard, data, warnings = build()

    assert warnings == []
    assert data.columns == ["pr", "company", "status", "urgent", "month", "items"]
    assert data.rows == [
        ["PR-1", "Макс Өргөө ХХК", "Баталгаажсан", "Тийм", "2026-12", 3.0],
        ["PR-2", "Арж капитал ХХК", "Цуцалсан", "Үгүй", "2026-11", 2.0],
        ["PR-3", "Тодорхойгүй", "Илгээсэн", "Тодорхойгүй", None, None],
    ]
    # grouped panels get a default size; others are left as the model sent them
    assert [p.top for p in dashboard.panels] == [None, 10, 5, None]


def test_the_client_never_gets_the_query() -> None:
    dashboard, _, _ = build(sql="SELECT secret FROM request")

    spec = public_spec(dashboard)

    assert "sql" not in spec.model_dump()
    assert "secret" not in spec.model_dump_json()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        pytest.param({"title": " "}, "title", id="no-title"),
        pytest.param({"result": QueryResult(["pr"], [], False)}, "no rows", id="empty"),
        pytest.param({"filters": ["nope"]}, "filter nope", id="unknown-filter"),
        pytest.param({"filters": ["items"]}, "number column", id="number-filter"),
        pytest.param({"panels": []}, "panels", id="no-panels"),
        pytest.param({"panels": [panel("donut")]}, "needs a category column", id="donut-no-column"),
        pytest.param(
            {"panels": [panel("bar", column="month")]}, "but it is a month", id="wrong-kind"
        ),
        pytest.param(
            {"panels": [panel("bar", column="status", value="status")]},
            "value uses status as a number",
            id="sum-of-text",
        ),
        pytest.param(
            {"panels": [panel("radar", segments=[segment("Нийт")])]},
            "at least 3 segments",
            id="thin-radar",
        ),
        pytest.param(
            {"panels": [panel("table", columns=["pr", "ghost"])]}, "ghost", id="table-unknown"
        ),
        pytest.param(
            {
                "columns": [
                    *COLUMNS,
                    DashboardColumn(name="x", label="x", kind="category", unit="number"),
                ]
            },
            "Mongolian label",
            id="label-is-name",
        ),
        pytest.param(
            {
                "columns": [c for c in COLUMNS if c.kind != "month"],
                "filters": ["status"],
                "panels": [panel("month_bars")],
            },
            "needs a month column",
            id="month-panel-without-month",
        ),
    ],
)
def test_mistakes_are_explained_to_the_model(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(DashboardRejected, match=message):
        build(**overrides)


def test_columns_missing_from_the_result_are_named() -> None:
    result = QueryResult(columns=["pr"], rows=[["PR-1"]], truncated=False)
    with pytest.raises(DashboardRejected, match=r"\['company'"):
        shape_rows(COLUMNS[:2], result)


def test_a_segment_value_that_matches_nothing_is_reported_with_the_real_values() -> None:
    kpis = [
        Kpi(
            label="Батлагдсан",
            segment=segment("Батлагдсан", "status", "Батлагдсан"),
            value=None,
            tone="good",
            show_share=True,
        )
    ]

    _, _, warnings = build(kpis=kpis)

    assert len(warnings) == 1
    assert "Батлагдсан" in warnings[0] and "Баталгаажсан" in warnings[0]


# --- the tool -----------------------------------------------------------------------------------


def _arguments(**overrides: Any) -> str:
    arguments: dict[str, Any] = {
        "status": "Самбар бэлдэж байна",
        "sql": "SELECT pr, company, status, urgent, month, items FROM request",
        "title": "Захиалгын хүсэлтийн самбар",
        "subtitle": "Хүсэлт бүр нэг мөр",
        "columns": [c.model_dump() for c in COLUMNS],
        "filters": ["status", "company", "month"],
        "kpis": [k.model_dump() for k in KPIS],
        "panels": [p.model_dump() for p in PANELS],
    }
    return json.dumps(arguments | overrides, ensure_ascii=False)


async def _call(deps: AgentDeps, arguments: str) -> str:
    ctx = ToolContext(
        context=deps, tool_name="render_dashboard", tool_call_id="c1", tool_arguments=arguments
    )
    return str(await tools.render_dashboard.on_invoke_tool(ctx, arguments))


@pytest.fixture
def fetched(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    calls: list[tuple[str, int]] = []

    async def fake_fetch(pool: Any, sql: str, *, max_rows: int, timeout_ms: int) -> QueryResult:
        calls.append((sql, max_rows))
        return RESULT

    monkeypatch.setattr(tools, "fetch", fake_fetch)
    return calls


@pytest.mark.anyio
async def test_the_model_gets_a_summary_and_the_rows_stay_server_side(
    make_deps: Callable[..., AgentDeps], fetched: list[tuple[str, int]]
) -> None:
    deps = make_deps()

    output = await _call(deps, _arguments())

    assert output.startswith("Dashboard_1 created"), output
    assert "[[chart:Dashboard_1]]" in output
    assert "PR-1" not in output  # a row never reaches the model
    assert "status: 3 values" in output
    assert fetched[0][1] == deps.settings.max_dashboard_rows
    assert "WHERE" in fetched[0][0]  # the user's row filter was applied
    assert [d.id for d in deps.dashboards] == ["Dashboard_1"]
    assert len(deps.dashboard_rows["Dashboard_1"].rows) == 3


@pytest.mark.anyio
async def test_a_dashboard_with_a_misspelt_segment_is_not_made(
    make_deps: Callable[..., AgentDeps], fetched: list[tuple[str, int]]
) -> None:
    deps = make_deps()
    kpis = [k.model_dump() for k in KPIS]
    kpis[1]["segment"]["values"] = ["Батлагдсан"]

    output = await _call(deps, _arguments(kpis=kpis))

    assert output.startswith("Dashboard not created"), output
    assert "Баталгаажсан" in output
    assert deps.dashboards == []


@pytest.mark.anyio
async def test_one_dashboard_per_answer(
    make_deps: Callable[..., AgentDeps], fetched: list[tuple[str, int]]
) -> None:
    deps = make_deps()
    await _call(deps, _arguments())

    output = await _call(deps, _arguments())

    assert "already made" in output
    assert len(fetched) == 1


# --- streaming and storage ----------------------------------------------------------------------


def test_a_dashboard_is_streamed_once_with_its_rows_and_without_its_query() -> None:
    dashboard, data, _ = build(sql="SELECT secret")
    dashboards: list[SavedDashboard] = []
    rows: dict[str, DashboardData] = {}
    t = EventTranslator("run", [], dashboards, rows)
    tool_output: Any = type("E", (), {"type": "run_item_stream_event", "name": "tool_output"})()

    assert t.translate(tool_output) == []
    dashboards.append(dashboard)
    rows[dashboard.id] = data
    [event] = t.translate(tool_output)

    assert event.kind == "dashboard"
    assert event.dashboard is not None and event.dashboard.id == "Dashboard_1"
    assert event.data == data
    assert "secret" not in event.model_dump_json()
    assert t.translate(tool_output) == []


def test_turns_list_charts_and_dashboards_and_hide_the_query() -> None:
    dashboard, _, _ = build(sql="SELECT secret")
    chart = ChartSpec(
        id="Chart_1",
        type="bar",
        title="t",
        labels=["a"],
        datasets=[{"label": "n", "data": [1]}],  # type: ignore[list-item]
        x_title="x",
        y_title="",
        source="s",
    )
    stored = [chart.model_dump(mode="json"), dashboard.model_dump(mode="json")]

    turn = Turn.model_validate(
        {
            "run_id": "r",
            "question": "q",
            "answer": "a",
            "outcome": "completed",
            "created_at": datetime(2026, 12, 27),
            "charts": stored,
        }
    )

    assert [type(c).__name__ for c in turn.charts] == ["ChartSpec", "DashboardSpec"]
    assert "secret" not in turn.model_dump_json()
    assert SavedDashboard.model_validate(stored[1]).sql == "SELECT secret"
