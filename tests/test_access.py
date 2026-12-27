"""Resolving a user's record-access grants, with the database replaced by canned rows."""

from typing import Any, cast

import asyncpg
import pytest

from workhub_agent.auth import UserClaims
from workhub_agent.data.access import (
    ADMIN_ROLE_NAME,
    GRANTS_SQL,
    IS_ADMIN_SQL,
    KNOWN_CODES_SQL,
    RECORD_COMPANIES_SQL,
    Company,
    resolve_access,
    verify_access_tables,
)

LIST_PERMISSIONS = {
    "payment_request": "payment_requests.list",
    "purchase_request": "purchase_requests.list",
    "shipment_request": "shipment_requests.list",
}


class FakePool:
    def __init__(
        self,
        grants: list[dict[str, Any]],
        known_codes: list[str] | None = None,
        record: list[dict[str, Any]] | None = None,
        is_admin: bool = False,
    ):
        self.is_admin = is_admin
        self.grants = grants
        self.known_codes = known_codes or []
        self.record = record or []
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.executed: list[str] = []

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.calls.append((sql, args))
        if sql == GRANTS_SQL:
            return self.grants
        if sql == RECORD_COMPANIES_SQL:
            return self.record
        if sql == KNOWN_CODES_SQL:
            return [{"code": code} for code in self.known_codes]
        raise AssertionError(f"unexpected SQL: {sql}")

    async def fetchval(self, sql: str, *args: Any) -> bool:
        assert sql == IS_ADMIN_SQL, sql
        self.calls.append((sql, args))
        return self.is_admin

    async def execute(self, sql: str) -> str:
        self.executed.append(sql)
        return "EXPLAIN"


def _pool(fake: FakePool) -> asyncpg.Pool:
    return cast(asyncpg.Pool, fake)


@pytest.mark.anyio
async def test_grants_are_grouped_by_kind_with_company_names() -> None:
    fake = FakePool(
        [
            {"code": "payment_requests.list", "company_id": 20, "department_name": "Макс Импекс"},
            {"code": "payment_requests.list", "company_id": 22, "department_name": None},
            {"code": "purchase_requests.list", "company_id": 20, "department_name": "Макс Импекс"},
        ]
    )

    access = await resolve_access(
        _pool(fake), UserClaims(user_id=7, company_id=20), LIST_PERMISSIONS
    )

    assert (access.user_id, access.company_id) == (7, 20)
    assert access.grants == {
        "payment_request": (Company(20, "Макс Импекс"), Company(22, "компани 22")),
        "purchase_request": (Company(20, "Макс Импекс"),),
    }
    assert access.company_ids("shipment_request") == []
    assert access.record_companies == ()
    [admin_call, (_, args), record_call] = fake.calls
    assert admin_call == (IS_ADMIN_SQL, (7, ADMIN_ROLE_NAME))
    assert record_call == (RECORD_COMPANIES_SQL, (7,))
    assert not access.is_admin
    assert args[0] == 7
    assert sorted(args[1]) == sorted(LIST_PERMISSIONS.values())
    assert args[2] == ADMIN_ROLE_NAME


@pytest.mark.anyio
async def test_one_list_code_can_open_several_kinds() -> None:
    fake = FakePool([{"code": "requests.list", "company_id": 5, "department_name": "A"}])
    shared = {"request_form": "requests.list", "order_request": "requests.list"}

    access = await resolve_access(_pool(fake), UserClaims(user_id=1, company_id=0), shared)

    assert access.company_ids("request_form") == [5]
    assert access.company_ids("order_request") == [5]


@pytest.mark.anyio
async def test_record_companies_cover_kinds_without_a_list() -> None:
    fake = FakePool(
        [],
        record=[
            {"company_id": 20, "department_name": "Макс Импекс"},
            {"company_id": 31, "department_name": None},
        ],
    )

    access = await resolve_access(_pool(fake), UserClaims(user_id=1, company_id=0), {})

    assert access.grants == {}
    assert access.record_companies == (Company(20, "Макс Импекс"), Company(31, "компани 31"))
    # No list kinds configured: only the admin check and the permission_record query run.
    assert [sql for sql, _ in fake.calls] == [IS_ADMIN_SQL, RECORD_COMPANIES_SQL]


@pytest.mark.anyio
async def test_admin_role_sees_everything_without_reading_grants() -> None:
    fake = FakePool([{"code": "payment_requests.list", "company_id": 20, "department_name": "A"}])
    fake.is_admin = True

    access = await resolve_access(
        _pool(fake), UserClaims(user_id=7, company_id=20), LIST_PERMISSIONS
    )

    assert access.is_admin
    assert (access.grants, access.record_companies) == ({}, ())
    assert [sql for sql, _ in fake.calls] == [IS_ADMIN_SQL]


@pytest.mark.anyio
async def test_startup_check_reports_codes_workhub_does_not_have() -> None:
    fake = FakePool([], known_codes=["payment_requests.list", "purchase_requests.list"])

    unknown = await verify_access_tables(_pool(fake), LIST_PERMISSIONS, "created_user_id = -1")

    assert unknown == ["shipment_requests.list"]
    assert fake.executed == ["EXPLAIN SELECT 1 FROM request WHERE created_user_id = -1"]
