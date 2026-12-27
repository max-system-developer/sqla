from collections.abc import Callable
from pathlib import Path

import pytest
import sqlglot
from pydantic import ValidationError
from sqlglot import exp

from workhub_agent.data.access import AccessScope
from workhub_agent.data.config import (
    DatabaseConfig,
    TableSemantics,
    list_grants_predicate,
    load_database_config,
)
from workhub_agent.data.sql_guard import prepare_query

REPO_CONFIG = Path(__file__).resolve().parent.parent / "config" / "database.yaml"

CONFIG = DatabaseConfig.model_validate(
    {
        "tables": {"request": {"description": "Requests", "columns": {"id": "Primary key"}}},
        "access": {
            "list_permissions": {
                "payment_request": "payment_requests.list",
                "purchase_request": "purchase_requests.list",
            },
            "request_scope": "created_user_id = {user_id} OR {list_grants}",
        },
        "row_filters": {
            "Request": "{request_scope}",
            "purchase_order": "request_id IN (SELECT id FROM request WHERE {request_scope})",
        },
    }
)


def _condition(sql: str) -> exp.Expr:
    return sqlglot.parse_one(sql, into=exp.Condition)


def test_user_without_grants_sees_own_records_only(
    make_access: Callable[..., AccessScope],
) -> None:
    filters = CONFIG.filters_for(make_access(user_id=15))

    assert _condition(filters["request"]) == _condition("(created_user_id = 15 OR (FALSE))")


def test_grants_open_only_their_kind_and_companies(
    make_access: Callable[..., AccessScope],
) -> None:
    access = make_access(user_id=15, grants={"payment_request": [20, 22], "order_request": [9]})

    filters = CONFIG.filters_for(access)

    # order_request is not a configured kind, so its grant opens nothing.
    expected = (
        "(created_user_id = 15 OR ((related_table = 'payment_request' AND company_id IN (20, 22))))"
    )
    assert _condition(filters["request"]) == _condition(expected)
    assert _condition(filters["purchase_order"]) == _condition(
        f"request_id IN (SELECT id FROM request WHERE {expected})"
    )


def test_several_kinds_are_alternatives(make_access: Callable[..., AccessScope]) -> None:
    access = make_access(grants={"payment_request": [20], "purchase_request": [20, 21]})

    assert list_grants_predicate(access, ["payment_request", "purchase_request"]) == (
        "(related_table = 'payment_request' AND company_id IN (20))"
        " OR (related_table = 'purchase_request' AND company_id IN (20, 21))"
    )


def test_admin_is_not_filtered(make_access: Callable[..., AccessScope]) -> None:
    assert CONFIG.filters_for(make_access(is_admin=True)) == {}
    repo = load_database_config(REPO_CONFIG)
    assert repo.filters_for(make_access(is_admin=True)) == {}


def test_filter_table_names_are_lower_cased(make_access: Callable[..., AccessScope]) -> None:
    assert list(CONFIG.filters_for(make_access())) == ["request", "purchase_order"]


def test_list_permission_keys_must_be_plain_kinds() -> None:
    with pytest.raises(ValidationError, match="related_table"):
        DatabaseConfig.model_validate(
            {
                "access": {
                    "list_permissions": {"x') OR TRUE --": "payment_requests.list"},
                    "request_scope": "{list_grants}",
                },
                "row_filters": {},
            }
        )


def test_semantics_for_unknown_table_is_empty() -> None:
    assert CONFIG.semantics_for("request").columns == {"id": "Primary key"}
    assert CONFIG.semantics_for("not_documented") == TableSemantics()


def test_repository_config_loads(make_access: Callable[..., AccessScope]) -> None:
    config = load_database_config(REPO_CONFIG)
    assert config.tables
    assert config.access.list_permissions
    # Nobody is unfiltered: even a user with every grant gets a filter on every table.
    everything = make_access(grants={k: [1] for k in config.access.list_permissions})
    assert set(config.filters_for(everything)) == set(config.row_filters)


# --- the repository's database.yaml ----------------------------------------------------------

NOTES_BUDGET_CHARS = 15_000  # roughly 5k tokens of the prompt; raise it deliberately


def _notes_size(config: DatabaseConfig) -> int:
    return len(config.global_notes) + sum(
        len(t.description) + sum(len(note) for note in t.columns.values())
        for t in config.tables.values()
    )


def test_repository_notes_stay_within_the_prompt_budget() -> None:
    assert _notes_size(load_database_config(REPO_CONFIG)) <= NOTES_BUDGET_CHARS


def test_every_filtered_table_is_documented() -> None:
    config = load_database_config(REPO_CONFIG)

    assert set(config.row_filters) <= set(config.tables)


def test_repository_request_scope_includes_own_and_approver_records(
    make_access: Callable[..., AccessScope],
) -> None:
    config = load_database_config(REPO_CONFIG)
    scope = config.request_scope(make_access(user_id=7))

    assert "created_user_id = 7" in scope
    assert "s.approver_user_id = 7" in scope
    assert "a.user_id = 7" in scope


def test_repository_record_grants_open_every_unlisted_kind(
    make_access: Callable[..., AccessScope],
) -> None:
    config = load_database_config(REPO_CONFIG)
    scope = config.request_scope(make_access(grants={"payment_request": [20]}, record=[20, 31]))

    # The permission_record branch is guarded by `related_table NOT IN (<listed kinds>)`.
    [guard] = [
        n.this
        for n in _condition(scope).find_all(exp.Not)
        if isinstance(n.this, exp.In) and n.this.this.name == "related_table"
    ]
    assert {e.name for e in guard.expressions} == set(config.access.list_permissions)
    assert "company_id IN (20, 31)" in scope
    # Calls carry their company in department_id or in the call location.
    assert "department_id IN (20, 31)" in scope
    assert "request_call_location" in scope


def test_repository_without_record_grants_opens_no_unlisted_kind(
    make_access: Callable[..., AccessScope],
) -> None:
    config = load_database_config(REPO_CONFIG)
    scope = config.request_scope(make_access())

    assert "company_id IN (NULL)" in scope
    assert "department_id IN (NULL)" in scope


@pytest.mark.parametrize(
    ("grants", "record"),
    [(None, []), ({"payment_request": [20], "purchase_request": [20, 22]}, [20, 31])],
    ids=["none", "granted"],
)
def test_every_repository_filter_parses_and_is_applied_once(
    make_access: Callable[..., AccessScope],
    grants: dict[str, list[int]] | None,
    record: list[int],
) -> None:
    config = load_database_config(REPO_CONFIG)
    filters = config.filters_for(make_access(grants=grants, record=record))

    for table, predicate in filters.items():
        tree = sqlglot.parse_one(prepare_query(f"SELECT count(*) AS n FROM {table} t", filters))
        subquery = tree.find(exp.Subquery)  # breadth first: the user's own reference
        assert subquery is not None
        # The user's own table reference is wrapped once. Tables referenced inside the
        # predicate are not wrapped again.
        assert subquery.alias == "t", table
        assert subquery.this.args["where"].this == _condition(predicate)


def test_documented_columns_exist_once_in_the_notes() -> None:
    config = load_database_config(REPO_CONFIG)

    for table, semantics in config.tables.items():
        hidden = {name.lower() for name in semantics.hidden_columns}
        assert not hidden & {name.lower() for name in semantics.columns}, table


# --- verified query examples -------------------------------------------------------------------

EXAMPLES_BUDGET_CHARS = 12_000  # the examples are part of the cached prompt too


def test_repository_examples_stay_within_the_prompt_budget() -> None:
    config = load_database_config(REPO_CONFIG)
    size = sum(len(e.question) + len(e.note) + len(e.sql) for e in config.examples)
    assert size <= EXAMPLES_BUDGET_CHARS


def test_repository_examples_are_read_queries_over_documented_tables() -> None:
    config = load_database_config(REPO_CONFIG)

    for example in config.examples:
        tree = sqlglot.parse_one(prepare_query(example.sql, {}), read="postgres")
        ctes = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
        tables = {t.name.lower() for t in tree.find_all(exp.Table)} - ctes
        assert tables <= set(config.tables), (example.question, tables - set(config.tables))


def test_repository_examples_still_run_under_row_filters(
    make_access: Callable[..., AccessScope],
) -> None:
    config = load_database_config(REPO_CONFIG)
    filters = config.filters_for(make_access(grants={"payment_request": [20]}))

    for example in config.examples:
        prepare_query(example.sql, filters)
