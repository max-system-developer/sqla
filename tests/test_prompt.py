"""The prompt template, its placeholders, and the per-run instruction built from it."""

import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from agents import RunContextWrapper

from workhub_agent.agent import builder, prompt
from workhub_agent.agent.context import AgentDeps
from workhub_agent.agent.prompt import PromptError
from workhub_agent.data.access import AccessScope
from workhub_agent.settings import Settings

REPO_PROMPT = Path(__file__).resolve().parent.parent / "config" / "prompt.md"
ALL_KEYS = {*prompt.STATIC_KEYS, *prompt.RUN_KEYS}


def _template(*, drop: frozenset[str] = frozenset(), extra: str = "") -> str:
    return " ".join("{{" + key + "}}" for key in sorted(ALL_KEYS - drop)) + extra


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "prompt.md"
    path.write_text(text, encoding="utf-8")
    return path


# --- template loading -------------------------------------------------------------------------


def test_repository_prompt_uses_every_placeholder_and_no_other() -> None:
    template = prompt.load_template(REPO_PROMPT)

    assert prompt.placeholders(template) == ALL_KEYS


def test_unknown_placeholder_is_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path, _template(extra=" {{typo}}"))

    with pytest.raises(PromptError, match="typo"):
        prompt.load_template(path)


def test_unused_placeholder_is_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path, _template(drop=frozenset({"max_turns"})))

    with pytest.raises(PromptError, match="max_turns"):
        prompt.load_template(path)


def test_single_braces_stay_literal() -> None:
    assert prompt.fill('{"a": 1} {{x}}', {"x": "2"}) == '{"a": 1} 2'


def test_values_that_look_like_placeholders_are_rejected(settings: Settings) -> None:
    with pytest.raises(PromptError, match="schema"):
        prompt.static_values(settings, "notes", "table {{max_turns}}")


# --- values -----------------------------------------------------------------------------------


def test_limits_come_from_settings(settings: Settings) -> None:
    custom = settings.model_copy(
        update={
            "max_charts_per_answer": 7,
            "max_chart_points": 77,
            "max_results_rows": 177,
            "max_turns": 27,
        }
    )

    values = prompt.static_values(custom, "  notes  ", "schema")

    assert values == {
        "max_charts": "7",
        "max_chart_points": "77",
        "max_rows": "177",
        "max_turns": "27",
        "global_notes": "notes",
        "schema": "schema",
        "examples": "None.",
    }


def test_today_follows_the_configured_timezone_not_the_server(
    settings: Settings, make_access: Callable[..., AccessScope]
) -> None:
    access = make_access(user_id=1, company_id=2)
    late_utc = datetime(2026, 11, 30, 20, 0, tzinfo=UTC)  # already 1 December in UTC+8

    ulaanbaatar = prompt.run_values(settings, access, {}, now=late_utc)
    utc = prompt.run_values(
        settings.model_copy(update={"timezone": "UTC"}), access, {}, now=late_utc
    )

    assert ulaanbaatar["current_date"] == "2026-12-01"
    assert utc["current_date"] == "2026-11-30"


def test_run_values_describe_user_scope_and_filtered_tables(
    settings: Settings, make_access: Callable[..., AccessScope]
) -> None:
    access = make_access(grants={"payment_request": [20, 22]}, record=[20])
    filters = {"request": "long predicate", "customer": "another predicate"}

    values = prompt.run_values(settings, access, filters, ["purchase_request", "payment_request"])

    none = f"none, so only {prompt.OWN_AND_APPROVER}"
    assert set(values) == set(prompt.RUN_KEYS)
    assert values["user"] == "user_id=7, company_id=20"
    assert values["row_filters"] == "customer, request"
    assert values["scope"].splitlines() == [
        f"{prompt.OWN_AND_APPROVER}, plus all requests in these companies:",
        "- payment_request: Компани 20 (company_id 20), Компани 22 (company_id 22)",
        f"- purchase_request: {none}",
        "- every other kind (purchase_order, request_for_quotation, request_calls and the rest):"
        " Компани 20 (company_id 20)",
    ]


def test_invalid_timezone_is_rejected(settings: Settings) -> None:
    with pytest.raises(ValueError, match="TIMEZONE"):
        Settings(  # pyright: ignore[reportCallIssue]
            _env_file=None,  # pyright: ignore[reportCallIssue]
            **settings.model_dump(mode="json") | {"timezone": "Mars/Olympus"},
        )


# --- the instruction the model receives ---------------------------------------------------------


def _instructions(settings: Settings, deps: AgentDeps) -> str:
    agent = builder.build_agent(settings, deps.db_config, "SCHEMA-TEXT")
    ctx: Any = RunContextWrapper(context=deps)
    result = agent.instructions(ctx, agent)  # type: ignore[operator]
    assert isinstance(result, str)
    return result


@pytest.fixture
def repo_settings(settings: Settings) -> Settings:
    return settings.model_copy(update={"prompt_path": REPO_PROMPT})


@pytest.mark.parametrize(
    "grants", [None, {"payment_request": [20, 22]}], ids=["no-grants", "granted"]
)
def test_final_instruction_has_no_unresolved_placeholder(
    repo_settings: Settings,
    make_deps: Callable[..., AgentDeps],
    grants: dict[str, list[int]] | None,
) -> None:
    text = _instructions(repo_settings, make_deps(grants))

    assert prompt.placeholders(text) == set()
    assert "SCHEMA-TEXT" in text


def test_limits_in_the_instruction_follow_settings(
    repo_settings: Settings, make_deps: Callable[..., AgentDeps]
) -> None:
    custom = repo_settings.model_copy(
        update={
            "max_charts_per_answer": 7,
            "max_chart_points": 77,
            "max_results_rows": 177,
            "max_turns": 27,
        }
    )
    deps = make_deps()
    deps = AgentDeps(
        pool=deps.pool,
        db_config=deps.db_config,
        settings=custom,
        user=deps.user,
        access=deps.access,
    )

    text = _instructions(custom, deps)

    for number in ("7", "77", "177", "27"):
        assert re.search(rf"(?<![\w.]){number}(?![\w.])", text), number


def test_user_without_grants_is_told_own_and_approver_only(
    repo_settings: Settings, make_deps: Callable[..., AgentDeps]
) -> None:
    text = _instructions(repo_settings, make_deps())

    none = f"none, so only {prompt.OWN_AND_APPROVER}"
    assert f"- payment_request: {none}" in text
    assert f"and the rest): {none}" in text
    assert "limit to those records automatically: request" in text
    assert "user_id=7, company_id=20" in text
    # The long predicates are applied by the tools, not shown to the model.
    assert "created_user_id = 7" not in text


def test_granted_kinds_are_listed_with_company_names(
    repo_settings: Settings, make_deps: Callable[..., AgentDeps]
) -> None:
    text = _instructions(repo_settings, make_deps({"payment_request": [20, 22]}))

    assert "- payment_request: Компани 20 (company_id 20), Компани 22 (company_id 22)" in text


def test_admin_is_told_everything_is_visible(
    repo_settings: Settings,
    make_deps: Callable[..., AgentDeps],
    make_access: Callable[..., AccessScope],
) -> None:
    deps = make_deps()
    deps.access = make_access(is_admin=True)

    text = _instructions(repo_settings, deps)

    assert "every request of every kind and company (Workhub admin role)" in text
    assert "limit to those records automatically: none" in text


# --- wording ----------------------------------------------------------------------------------

BANNED = [
    pytest.param(r"\bHR\b", id="hr-threat"),
    pytest.param(r"\bconsequences\b", id="consequences"),
    pytest.param(r"\bboldly\b", id="boldly"),
    pytest.param(r"\bI (want|think|would like)\b", id="authors-voice"),
    pytest.param(r"\b(Worhub|striclty|requet)\b", id="known-typos"),
]


@pytest.mark.parametrize("pattern", BANNED)
def test_prompt_wording_avoids_threats_and_authors_voice(pattern: str) -> None:
    assert not re.search(pattern, REPO_PROMPT.read_text(encoding="utf-8"))
