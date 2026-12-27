import re
from collections.abc import Iterable
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

from workhub_agent.data.access import AccessScope


class TableSemantics(BaseModel):
    description: str = ""
    columns: dict[str, str] = Field(default_factory=dict)
    # Left out of the schema text the model sees (personal data, credentials). This only
    # keeps the names out of the prompt; it does not stop a query from selecting them.
    hidden_columns: list[str] = Field(default_factory=list)


class QueryExample(BaseModel):
    """A question with the query that answers it the way the Workhub app computes it."""

    question: str
    sql: str
    # Where the logic comes from (e.g. the backend method it mirrors) and what to keep.
    note: str = ""


KIND = re.compile(r"^[a-z_]+$")


class AccessConfig(BaseModel):
    """How a user's visible requests are built (see `workhub_agent.data.access`)."""

    # request.related_table -> permissions.code of the Workhub list that grants it per company.
    list_permissions: dict[str, str] = Field(default_factory=dict)
    # Predicate on `request` for one user. {user_id} is the user; {list_grants} the per-kind
    # company grants (`list_grants_predicate`); {unlisted_kinds} is true for kinds without a
    # list permission and {record_companies} lists the user's permission_record companies.
    request_scope: str

    @field_validator("list_permissions")
    @classmethod
    def _plain_kinds(cls, value: dict[str, str]) -> dict[str, str]:
        bad = [kind for kind in value if not KIND.match(kind)]
        if bad:
            raise ValueError(f"list_permissions keys must be related_table values: {bad}")
        return value


def list_grants_predicate(scope: AccessScope, kinds: Iterable[str]) -> str:
    """`(related_table = 'k' AND company_id IN (...)) OR ...`, or FALSE when nothing is granted."""
    parts = []
    for kind in kinds:
        ids = scope.company_ids(kind)
        if ids:
            listed = ", ".join(str(int(i)) for i in ids)
            parts.append(f"(related_table = '{kind}' AND company_id IN ({listed}))")
    return " OR ".join(parts) if parts else "FALSE"


class DatabaseConfig(BaseModel):
    global_notes: str = ""
    tables: dict[str, TableSemantics] = Field(default_factory=dict)
    examples: list[QueryExample] = Field(default_factory=list)
    access: AccessConfig
    # Table -> predicate. {request_scope} is the user's predicate on `request`, {user_id} the user.
    row_filters: dict[str, str]

    def semantics_for(self, table: str) -> TableSemantics:
        return self.tables.get(table, TableSemantics())

    def request_scope(self, scope: AccessScope) -> str:
        listed = list(self.access.list_permissions)
        grants = list_grants_predicate(scope, listed)
        unlisted = (
            "related_table NOT IN (" + ", ".join(f"'{kind}'" for kind in listed) + ")"
            if listed
            else "TRUE"
        )
        # `x IN (NULL)` is never true, so no record grants open nothing.
        companies = ", ".join(str(int(c.id)) for c in scope.record_companies) or "NULL"
        return self.access.request_scope.format(
            user_id=int(scope.user_id),
            list_grants=f"({grants})",
            unlisted_kinds=f"({unlisted})",
            record_companies=companies,
        ).strip()

    def filters_for(self, scope: AccessScope) -> dict[str, str]:
        """Table -> predicate for this user; empty for an admin, who sees everything."""
        if scope.is_admin:
            return {}
        request_scope = self.request_scope(scope)
        return {
            table.lower(): template.format(
                user_id=int(scope.user_id), request_scope=f"({request_scope})"
            )
            for table, template in self.row_filters.items()
        }


def load_database_config(path: Path) -> DatabaseConfig:
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return DatabaseConfig.model_validate(raw)
