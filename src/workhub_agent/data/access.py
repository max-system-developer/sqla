"""Which requests a user may see, resolved from Workhub's own record-access grants.

A user holding a role named 'admin' (RecordAccessService::ADMIN_ROLE_NAME) sees every record,
with no filter. Everyone else is limited by two kinds of grant, as in backend-rm:

- List grants. Workhub opens each aggregate list ("Нийт төлбөрийн хүсэлт" and so on) per role and
  company in `role_company_permission`. A grant counts only when the same role also holds the list
  permission (`permission_role`), or the role is named 'admin'. This mirrors
  `RecordAccessService::companyIdsForList`; it applies to the kinds that have a list permission.
- Record grants. Kinds without a list permission (purchase orders, quotations, calls and so on)
  follow the role's `permission_record` companies, like the PO and call dashboards: a record's
  company_id directly, a record's department_id through its top-level company
  (`PurchaseOrderService` and `RequestCallController::allowedCompanyIds`).

The resolved scope is turned into SQL predicates by `DatabaseConfig.filters_for`. The company ids
come from the database as integers and the kinds from config/database.yaml, never from the model.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import asyncpg

from workhub_agent.auth import UserClaims

ADMIN_ROLE_NAME = "admin"  # RecordAccessService::ADMIN_ROLE_NAME

GRANTS_SQL = """
SELECT DISTINCT p.code, rcp.company_id::bigint AS company_id, d.department_name
FROM role_company_permission rcp
JOIN permissions p ON p.id = rcp.permission_id
JOIN roles r ON r.id = rcp.role_id
JOIN role_user ru ON ru.role_id = rcp.role_id
LEFT JOIN department d ON d.department_id = rcp.company_id
WHERE ru.user_id = $1
  AND p.code = ANY($2::text[])
  AND (
    r.name = $3
    OR EXISTS (
      SELECT 1 FROM permission_role pr
      WHERE pr.role_id = rcp.role_id AND pr.permission_id = rcp.permission_id
    )
  )
ORDER BY p.code, company_id
"""

# permission_record companies: company_id as is, department_id raised to its top-level unit
# (Department::getTopLevelDepartment stops at a falsy parent_id or a parent that does not exist).
RECORD_COMPANIES_SQL = """
WITH RECURSIVE records AS (
  SELECT nullif(pr.company_id, 0) AS company_id, nullif(pr.department_id, 0) AS department_id
  FROM permission_record pr
  JOIN role_user ru ON ru.role_id = pr.role_id
  WHERE ru.user_id = $1
), up AS (
  SELECT d.department_id, d.parent_id
  FROM department d JOIN records r ON r.department_id = d.department_id
  UNION
  SELECT p.department_id, p.parent_id
  FROM department p JOIN up ON p.department_id = up.parent_id
), companies AS (
  SELECT company_id AS id FROM records WHERE company_id IS NOT NULL
  UNION
  SELECT u.department_id FROM up u
  WHERE coalesce(u.parent_id, 0) = 0
     OR NOT EXISTS (SELECT 1 FROM department p WHERE p.department_id = u.parent_id)
)
SELECT c.id::bigint AS company_id, d.department_name
FROM companies c LEFT JOIN department d ON d.department_id = c.id
ORDER BY c.id
"""

IS_ADMIN_SQL = """
SELECT EXISTS (
  SELECT 1 FROM role_user ru JOIN roles r ON r.id = ru.role_id
  WHERE ru.user_id = $1 AND r.name = $2
)
"""

KNOWN_CODES_SQL = "SELECT code FROM permissions WHERE code = ANY($1::text[])"


@dataclass(frozen=True)
class Company:
    id: int
    name: str


@dataclass(frozen=True)
class AccessScope:
    """What one user may see: their own and approver records, plus the granted companies."""

    user_id: int
    company_id: int  # the user's own company (users.company_id), for «манай компани»
    # List grants: request.related_table -> companies whose requests of that kind the user sees.
    grants: Mapping[str, tuple[Company, ...]] = field(default_factory=dict)
    # Record grants: companies whose requests of every kind without a list permission they see.
    record_companies: tuple[Company, ...] = ()
    # Holds a role named 'admin': sees everything, and the grants above are not read.
    is_admin: bool = False

    def company_ids(self, kind: str) -> list[int]:
        return [company.id for company in self.grants.get(kind, ())]


async def resolve_access(
    pool: asyncpg.Pool, user: UserClaims, list_permissions: Mapping[str, str]
) -> AccessScope:
    """Reads the user's list and record grants, or only that they are an admin.

    `list_permissions` maps related_table to permission code (config/database.yaml).
    """
    if await pool.fetchval(IS_ADMIN_SQL, user.user_id, ADMIN_ROLE_NAME):
        return AccessScope(user_id=user.user_id, company_id=user.company_id, is_admin=True)

    kinds_by_code: dict[str, list[str]] = {}
    for kind, code in list_permissions.items():
        kinds_by_code.setdefault(code, []).append(kind)

    grants: dict[str, list[Company]] = {}
    if kinds_by_code:
        rows = await pool.fetch(GRANTS_SQL, user.user_id, list(kinds_by_code), ADMIN_ROLE_NAME)
        for row in rows:
            for kind in kinds_by_code[row["code"]]:
                grants.setdefault(kind, []).append(_company(row))

    records = await pool.fetch(RECORD_COMPANIES_SQL, user.user_id)

    return AccessScope(
        user_id=user.user_id,
        company_id=user.company_id,
        grants={kind: tuple(companies) for kind, companies in grants.items()},
        record_companies=tuple(_company(row) for row in records),
    )


def _company(row: Mapping[str, Any]) -> Company:
    return Company(
        id=int(row["company_id"]),
        name=row["department_name"] or f"компани {row['company_id']}",
    )


async def verify_access_tables(
    pool: asyncpg.Pool, list_permissions: Mapping[str, str], probe_filter: str
) -> list[str]:
    """Fails if the grant tables or the filter cannot be used; returns unknown list codes.

    Called at startup so a missing table or privilege shows up as a failed start, not as
    users who silently see nothing or every query failing. `probe_filter` is the request
    predicate built for a nobody user; EXPLAIN checks its tables and privileges without
    running it.
    """
    probe = UserClaims(user_id=-1, company_id=0)
    await resolve_access(pool, probe, list_permissions)
    await pool.execute(f"EXPLAIN SELECT 1 FROM request WHERE {probe_filter}")
    codes = sorted(set(list_permissions.values()))
    known = {row["code"] for row in await pool.fetch(KNOWN_CODES_SQL, codes)}
    return [code for code in codes if code not in known]
