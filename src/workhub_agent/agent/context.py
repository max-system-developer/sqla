from dataclasses import dataclass, field

import asyncpg

from workhub_agent.auth import UserClaims
from workhub_agent.data.access import AccessScope
from workhub_agent.data.config import DatabaseConfig
from workhub_agent.models import ChartSpec, DashboardData, SavedDashboard, SavedResult
from workhub_agent.settings import Settings


@dataclass
class AgentDeps:
    """Everything a tool needs at runtime. Passed to the SDK as `context` and is never shown to the LLM."""

    pool: asyncpg.Pool
    db_config: DatabaseConfig
    settings: Settings
    user: UserClaims
    # What this user may see, resolved from Workhub's grants when the question arrives.
    access: AccessScope
    # Per answer dashboard data.
    # Empty at the start of a question.
    results: dict[str, SavedResult] = field(default_factory=dict)
    charts: list[ChartSpec] = field(default_factory=list)
    dashboards: list[SavedDashboard] = field(default_factory=list)
    # Rows of each dashboard by id, sent once with its event and never stored.
    dashboard_rows: dict[str, DashboardData] = field(default_factory=dict)
    # Whether the question asks for a dashboard; render_dashboard is offered only then.
    wants_dashboard: bool = False
