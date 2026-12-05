"""Estado compartilhado do fluxo LangGraph."""

from __future__ import annotations

from typing import Any, TypedDict


class AssistantState(TypedDict, total=False):
    # execução
    run_id: str
    question: str
    patient_id: str
    approved_by: str | None
    # contexto
    anonymized_question: str
    patient: dict[str, Any] | None
    pending_exams: list[dict[str, Any]]
    critical_exams: list[dict[str, Any]]
    alerts: list[str]
    retrieved: list[Any]
    context: str
    sources: list[str]
    # geração e validação
    draft_answer: str
    answer: str
    safety: dict[str, Any]
    requires_human_review: bool
    status: str
    # observabilidade
    events: list[dict[str, Any]]
