### Runtime and AgentDeps mirror each other
# Runtime is the kitchen, built once per app.
# AgentDeps is the order ticket, built per request
# by function `deps_for`.

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import asyncpg
from agents import Agent

from workhub_agent.agent.builder import build_agent, configure_openai
from workhub_agent.agent.context import AgentDeps
from workhub_agent.auth import UserClaims
from workhub_agent.data.access import AccessScope, resolve_access, verify_access_tables
from workhub_agent.data.config import DatabaseConfig, load_database_config
from workhub_agent.data.db import open_pool
from workhub_agent.data.schema import load_schema_text
from workhub_agent.settings import Settings
from workhub_agent.store.conversations import ConversationStore

logger = logging.getLogger("workhub.runtime")


@dataclass(frozen=True)
class Runtime:
    """
    Long-living objects shared by every request.
    Returns custom AgentDeps across users.
    """

    settings: Settings
    db_config: DatabaseConfig
    pool: asyncpg.Pool
    store: ConversationStore
    agent: Agent[AgentDeps]

    async def deps_for(self, user: UserClaims) -> AgentDeps:
        # Resolved per question, so a grant changed in Workhub applies to the next question.
        access = await resolve_access(self.pool, user, self.db_config.access.list_permissions)
        return AgentDeps(
            pool=self.pool,
            db_config=self.db_config,
            settings=self.settings,
            user=user,
            access=access,
        )


@asynccontextmanager
async def open_runtime(settings: Settings) -> AsyncGenerator[Runtime]:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [pid %(process)d] %(name)s: %(message)s",
    )

    logger.info("✔️ Application runtime is being set up.")

    configure_openai(settings)
    db_config = load_database_config(settings.schema_config_path)

    logger.info("✔️ Database configuration read successfully.")

    async with open_pool(settings) as pool:
        logger.info("✔️ Database pool has been prepared.")
        store = ConversationStore(pool)

        await store.verify_schema()
        logger.info("✔️ Conversation tables are present and writable.")

        nobody = AccessScope(user_id=-1, company_id=0)
        unknown = await verify_access_tables(
            pool, db_config.access.list_permissions, db_config.request_scope(nobody)
        )
        if unknown:
            logger.warning(
                "Workhub has no list permission %s; nobody gets company grants for those kinds.",
                ", ".join(unknown),
            )
        logger.info("✔️ Record-access grant tables are readable.")

        schema_text = await load_schema_text(pool, db_config)  # once per process
        agent = build_agent(settings, db_config, schema_text)
        logger.info("✔️ Agent has been built with no problem!")
        logger.info("Yielding runtime...")
        yield Runtime(settings=settings, db_config=db_config, agent=agent, pool=pool, store=store)
