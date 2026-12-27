from collections.abc import Callable, Mapping, Sequence
from typing import cast

import asyncpg
import pytest

from workhub_agent.agent.context import AgentDeps
from workhub_agent.auth import UserClaims
from workhub_agent.data.access import AccessScope, Company
from workhub_agent.data.config import DatabaseConfig
from workhub_agent.settings import Settings

ACCESS = {
    "list_permissions": {"payment_request": "payment_requests.list"},
    "request_scope": "created_user_id = {user_id} OR {list_grants}",
}
ROW_FILTERS = {"request": "{request_scope}"}


def _companies(ids: Sequence[int]) -> tuple[Company, ...]:
    return tuple(Company(id=i, name=f"Компани {i}") for i in ids)


def access_for(
    user_id: int = 7,
    company_id: int = 20,
    grants: Mapping[str, Sequence[int]] | None = None,
    record: Sequence[int] = (),
    is_admin: bool = False,
) -> AccessScope:
    """A resolved scope: `grants` maps a related_table to list-granted company ids, `record`
    lists the permission_record companies."""
    return AccessScope(
        user_id=user_id,
        company_id=company_id,
        grants={kind: _companies(ids) for kind, ids in (grants or {}).items()},
        record_companies=_companies(record),
        is_admin=is_admin,
    )


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        openai_api_key="sk-test",
        database_url="postgresql://u:p@h/db",
        jwt_secret="x" * 32,
    )


@pytest.fixture
def make_access() -> Callable[..., AccessScope]:
    return access_for


@pytest.fixture
def make_deps(settings: Settings) -> Callable[..., AgentDeps]:
    """AgentDeps for user 7 of company 20 with the given list grants. The pool is a
    placeholder: tests that reach the database must patch the function that uses it."""

    def make(grants: Mapping[str, Sequence[int]] | None = None) -> AgentDeps:
        return AgentDeps(
            pool=cast(asyncpg.Pool, object()),
            db_config=DatabaseConfig.model_validate({"access": ACCESS, "row_filters": ROW_FILTERS}),
            settings=settings,
            user=UserClaims(user_id=7, company_id=20),
            access=access_for(grants=grants),
        )

    return make
