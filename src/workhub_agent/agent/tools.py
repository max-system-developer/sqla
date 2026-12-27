import asyncpg
from agents import RunContextWrapper, Tool, function_tool

from workhub_agent.agent.charts import ChartRejected, build_chart
from workhub_agent.agent.context import AgentDeps
from workhub_agent.agent.dashboards import DashboardRejected, build_dashboard, summarize
from workhub_agent.data.db import fetch, get_table_metadata
from workhub_agent.data.schema import render_table
from workhub_agent.data.sql_guard import QueryRejected, prepare_query
from workhub_agent.models import (
    ChartType,
    ChartUnit,
    DashboardColumn,
    Kpi,
    Panel,
    SavedResult,
)


@function_tool
async def run_query(ctx: RunContextWrapper[AgentDeps], status: str, sql: str, purpose: str) -> str:
    """This tool runs ONE read-only PostgreSQL query and returns
    the resulting rows as JSON. SELECT or WITH ... SELECT queries
    are fine along with other read-only operations such as union,
    join, aggregation.

    Each result is marked with a result_id (r1, r2, ...) that can
    be used by render_chart in the final response for diagrams and
    charts. Consider aggregates over analyzing raw rows because
    results are capped.

    Args:
        status: Shown to the user live while this runs. One short Mongolian sentence on what
            you are finding out and why, in business terms, e.g. "2026 оны төлбөрийн хүсэлтүүдийг
            сар бүрээр нэгтгэж байна".
        sql: A single PostgreSQL SELECT statement.
        purpose: One short phrase saying what this result shows, e.g. "Төлбөрийн хүсэлт, сараар, 2026 он"
    """
    deps = ctx.context
    try:
        sql = prepare_query(sql, deps.db_config.filters_for(deps.access))
    except QueryRejected as error:
        return f"Query rejected: {error} Fix the SQL and try again."

    try:
        result = await fetch(
            deps.pool,
            sql,
            max_rows=deps.settings.max_results_rows,
            timeout_ms=deps.settings.statement_timeout_ms,
        )

    except asyncpg.PostgresError as error:
        return f"PostgreSQL error ({type(error).__name__}): {error}"

    result_id = f"r{len(deps.results) + 1}"
    deps.results[result_id] = SavedResult(purpose=purpose, result=result)
    return result.to_json(result_id=result_id)


@function_tool
async def describe_table(ctx: RunContextWrapper[AgentDeps], status: str, table_name: str) -> str:
    """Look up the live columns of a table that is NOT documented in your instructions.

    Never call this for a documented table: its schema is already in your instructions.

    Args:
        status: Shown to the user live while this runs. One short Mongolian sentence on what
            you are checking, without the table name, e.g. "Нийлүүлэгчийн мэдээллийн бүтцийг
            шалгаж байна".
        table_name: Table name in the public schema.
    """
    deps = ctx.context
    table = table_name.strip().lower()
    live = await get_table_metadata(deps.pool, [table])
    if table not in live:
        return f"No table named '{table}' is visible to this database user."

    return render_table(table, live[table], deps.db_config.semantics_for(table))


def _available(deps: AgentDeps) -> str:
    if not deps.results:
        return "none yet - run a query first"
    return "; ".join(
        f"{rid} ({saved.purpose}, columns {saved.result.columns})"
        for rid, saved in deps.results.items()
    )


@function_tool
async def render_chart(
    ctx: RunContextWrapper[AgentDeps],
    status: str,
    result_id: str,
    chart_type: ChartType,
    x: str,
    y: list[str],
    title: str,
    x_title: str,
    unit: ChartUnit,
    series: str | None = None,
    y_title: str = "",
    y_labels: list[str] | None = None,
) -> str:
    """Shows the user a chart built from a 'run_query' tool response.

    The result must already have the chart's shape: one row per x value
    or x value and group, aggregated and ordered by x. If no result has
    that shape, run a new query for it first.

    Args:
        status: Shown to the user live while this runs. One short Mongolian sentence on what
            the chart will show, e.g. "Сар бүрийн хүсэлтийн тоог шугаман графикаар харуулж байна".
        result_id: The result_id of the 'run_query' result to plot, e.g. "r2".
        chart_type: line for trends over time, bar for comparing categories, pie for shares of one whole
        x: Column for the x axis (or the pie slice labels)
        y: Numeric column(s) to plot. With series (long format), exactly one.
        title: Short Mongolian chart title shown to the user, e.g. "Төлбөрийн хүсэлт, сараар".
        x_title: Mongolian name of the x axis shown to the user, e.g. "Сар" or "Компани". Never a
            column name.
        unit: How values are formatted: count (numbers of requests or items), money (amounts in
            MNT; plot raw amounts, the chart writes «сая ₮» itself), percent (0-100), number.
        series: Optional group column for long-format results; each group becomes its own line or bar set.
        y_title: Optional Mongolian meaning of the y axis, e.g. "Хүсэлтийн тоо" or "Дүн".
        y_labels: Mongolian names for the y columns, one per column in the same order, shown in
            the legend and tooltip, e.g. ["Цэвэр дүн", "Нийт дүн"]. Never column names.
    """
    deps = ctx.context
    saved = deps.results.get(result_id)
    if saved is None:
        return f"Unknown result_id '{result_id}'. Results in this answer run so far: {_available(deps)}"
    if len(deps.charts) >= deps.settings.max_charts_per_answer:
        return f"Chart limit reached ({deps.settings.max_charts_per_answer}) per answer. Use the charts you have."
    try:
        chart = build_chart(
            chart_id=f"Chart_{len(deps.charts) + 1}",
            result_id=result_id,
            saved=saved,
            kind=chart_type,
            x=x,
            y=y,
            series=series,
            title=title,
            y_title=y_title,
            max_points=deps.settings.max_chart_points,
            x_title=x_title,
            y_labels=y_labels,
            unit=unit,
        )
    except ChartRejected as e:
        return f"Chart not created: {e}"

    deps.charts.append(chart)
    plotted = ", ".join(d.label for d in chart.datasets)
    return (
        f"{chart.id} created: {chart.type} chart of {plotted} by {x}, {len(chart.labels)} points, "
        f"from {result_id} ('{saved.purpose}'). If that is not the data you meant, make the right "
        f"chart instead. Put [[chart:{chart.id}]] on its own line where the chart belongs."
    )


def _dashboard_asked(ctx: RunContextWrapper[AgentDeps], agent: object) -> bool:
    return ctx.context.wants_dashboard


@function_tool(is_enabled=_dashboard_asked)
async def render_dashboard(
    ctx: RunContextWrapper[AgentDeps],
    status: str,
    sql: str,
    title: str,
    subtitle: str,
    columns: list[DashboardColumn],
    filters: list[str],
    kpis: list[Kpi],
    panels: list[Panel],
) -> str:
    """Shows the user an interactive dashboard: filters, KPI cards and panels that the browser
    recomputes whenever a filter changes. Offered only because the user asked for a dashboard;
    make exactly one, then answer briefly.

    Design it in one call:
    - sql returns ONE ROW PER RECORD (e.g. one per request), not aggregates, with readable
      Mongolian values: company and department names, status names (request_status.name),
      Тийм/Үгүй, a month column (date_trunc('month', created_at)::date), creator names, counts or
      amounts. Up to 5000 rows reach the browser; order newest first. Your row filters apply as
      in run_query. You see only a summary of the rows, never the rows themselves.
    - The browser adds up number columns across whatever rows the filters leave, so a money
      column must hold one currency: keep only MNT rows in the SQL (or one currency the user
      named), leave out the outlier amounts the notes describe, and say both in the subtitle.
    - columns: every result column the dashboard uses, with a Mongolian label and a kind:
      category (text to group or filter by), month (at most one), number (counts or amounts;
      unit count or money). Use unit "number" for category and month columns.
    - filters: 3-6 columns shown as dropdowns above the dashboard; a month column becomes a
      from/to range. Prefer status, company, department, month and yes/no columns.
    - kpis: 3-6 cards. Each counts (value null) or sums (value = a number column) the rows of a
      segment: {label, column, values} picks rows whose column is one of values; column null and
      values [] means every row. tone: neutral for totals, good for finished, bad for cancelled,
      warning for urgent or late, accent otherwise. show_share adds the share of all rows.
    - panels, in reading order, width 4, 6, 8 or 12 of a 12-column grid. Each panel fills every
      field; set the ones its type does not use to null, [] or false:
      timeline: line over the month column, one line per segment (e.g. Нийт, Баталгаажсан,
        Цуцалсан); cumulative true for running totals. Width 12.
      donut / pie: shares of a category column (column), largest `top` groups. Width 4.
      bar: horizontal bars, largest `top` groups of column (departments, creators).
      stacked_bar: largest `top` groups of column, each split by stack_by (e.g. company by status).
      month_bars: vertical bars per month, optionally split by stack_by.
      radar: one axis per segment (3-8 segments).
      funnel: stages as segments, widest first (e.g. Үүсгэсэн = all rows, Илгээсэн = statuses past
        draft, Баталгаажсан).
      table: the rows, with the columns listed in `columns` (first 200 shown).
    Segment values must be values that occur in the data, exactly as the query writes them; run
    a GROUP BY query first when unsure. When the user describes a dashboard, build exactly the
    panels they asked for.

    After it is created put [[chart:<id>]] on its own line, followed by two or three sentences on
    what stands out. Do not restate every number; the dashboard shows them.

    Args:
        status: Shown to the user live while this runs. One short Mongolian sentence, e.g.
            "Захиалгын хүсэлтийн самбарыг бэлдэж байна".
        sql: One PostgreSQL SELECT returning one row per record.
        title: Mongolian dashboard title, e.g. "Захиалгын хүсэлтийн самбар".
        subtitle: One short Mongolian line on what the rows are, e.g. "2026 оны захиалгын
            хүсэлтүүд, хүсэлт бүр нэг мөр".
        columns: The result columns used, with Mongolian labels and kinds.
        filters: Column names shown as filters.
        kpis: KPI cards.
        panels: Panels in reading order.
    """
    deps = ctx.context
    if deps.dashboards:
        return "A dashboard was already made for this answer. Refer to it instead."
    try:
        prepared = prepare_query(sql, deps.db_config.filters_for(deps.access))
    except QueryRejected as error:
        return f"Query rejected: {error} Fix the SQL and try again."
    try:
        result = await fetch(
            deps.pool,
            prepared,
            max_rows=deps.settings.max_dashboard_rows,
            timeout_ms=deps.settings.statement_timeout_ms,
        )
    except asyncpg.PostgresError as error:
        return f"PostgreSQL error ({type(error).__name__}): {error}"

    try:
        dashboard, data, warnings = build_dashboard(
            dashboard_id=f"Dashboard_{len(deps.dashboards) + 1}",
            title=title,
            subtitle=subtitle,
            sql=sql,
            result=result,
            columns=columns,
            filters=filters,
            kpis=kpis,
            panels=panels,
        )
    except DashboardRejected as error:
        return f"Dashboard not created: {error}. Fix it and call render_dashboard again."

    if warnings:
        # Not created: a segment that matches nothing would show the user an empty card.
        return (
            "Dashboard not created, these segments match no row:\n- "
            + "\n- ".join(warnings)
            + "\nUse values that occur in the data and call render_dashboard again."
        )

    deps.dashboards.append(dashboard)
    deps.dashboard_rows[dashboard.id] = data
    return (
        f"{dashboard.id} created with {len(dashboard.kpis)} KPIs and {len(dashboard.panels)} "
        f"panels.\n{summarize(dashboard, data)}\nPut [[chart:{dashboard.id}]] on its own line "
        f"where the dashboard belongs."
    )


ALL_TOOLS: list[Tool] = [run_query, describe_table, render_chart, render_dashboard]
