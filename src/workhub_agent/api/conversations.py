from collections.abc import AsyncIterable

import asyncpg
from fastapi import APIRouter, HTTPException, status
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from workhub_agent.agent.dashboards import DashboardRejected, shape_rows
from workhub_agent.agent.streaming import stream_agent_events
from workhub_agent.api.dependencies import AgentDepsDep, OwnedConversationId, RuntimeDep, UserDep
from workhub_agent.data.db import fetch
from workhub_agent.data.sql_guard import QueryRejected, prepare_query
from workhub_agent.models import DashboardData
from workhub_agent.store.conversations import Conversation, Turn

router = APIRouter(prefix="/conversations", tags=["conversations"])


class NewConversation(BaseModel):
    title: str | None = Field(default=None, max_length=200)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


@router.post("")
async def create_conversation(
    user: UserDep, runtime: RuntimeDep, body: NewConversation | None = None
) -> Conversation:
    return await runtime.store.create(user, body.title if body else None)


@router.get("")
async def list_conversations(user: UserDep, runtime: RuntimeDep) -> list[Conversation]:
    return await runtime.store.list_for(
        user.user_id, limit=runtime.settings.conversation_list_limit
    )


@router.get("/{conversation_id}/turns")
async def list_turns(runtime: RuntimeDep, conversation_id: OwnedConversationId) -> list[Turn]:
    return await runtime.store.turns(conversation_id, limit=runtime.settings.turn_list_limit)


@router.post("/{conversation_id}/ask", response_class=EventSourceResponse)
async def ask(
    conversation_id: OwnedConversationId,
    body: AskRequest,
    runtime: RuntimeDep,
    deps: AgentDepsDep,
) -> AsyncIterable[ServerSentEvent]:
    events = stream_agent_events(runtime.agent, runtime.store, body.question, deps, conversation_id)
    async for event in events:
        yield ServerSentEvent(data=event, event=event.kind)


@router.get("/{conversation_id}/dashboards/{run_id}/{dashboard_id}")
async def dashboard_rows(
    conversation_id: OwnedConversationId,
    run_id: str,
    dashboard_id: str,
    runtime: RuntimeDep,
    deps: AgentDepsDep,
) -> DashboardData:
    """The rows of a saved dashboard, queried again now and with the reader's current access, so
    a dashboard opened later is up to date and never shows more than its reader may see."""
    saved = await runtime.store.dashboard(conversation_id, run_id, dashboard_id)
    if saved is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dashboard not found.")
    try:
        sql = prepare_query(saved.sql, deps.db_config.filters_for(deps.access))
        result = await fetch(
            deps.pool,
            sql,
            max_rows=runtime.settings.max_dashboard_rows,
            timeout_ms=runtime.settings.statement_timeout_ms,
        )
        return shape_rows(saved.columns, result)
    except (QueryRejected, DashboardRejected, asyncpg.PostgresError) as error:
        # The schema or the access rules changed since the dashboard was made.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Самбарын өгөгдлийг дахин уншиж чадсангүй. Асуултаа дахин асууна уу.",
        ) from error


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(conversation_id: OwnedConversationId, runtime: RuntimeDep) -> None:
    await runtime.store.soft_delete(conversation_id)
