"""Nós do fluxo de decisão do assistente médico.

Cada nó recebe e devolve ``AssistantState`` (padrão LangGraph) e registra o
evento correspondente na trilha de auditoria.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from medassist.agent.state import AssistantState
from medassist.audit import AuditLogger
from medassist.config import Settings
from medassist.llm import SYSTEM_PROMPT, BaseLLM
from medassist.logging_config import get_logger
from medassist.rag import KnowledgeBase, compact_context
from medassist.security.anonymizer import Anonymizer
from medassist.security.guardrails import Guardrails

logger = get_logger(__name__)


class WorkflowContext:
    """Dependências injetadas nos nós (permite testar e trocar implementações)."""

    def __init__(
        self,
        settings: Settings,
        kb: KnowledgeBase,
        patients: dict[str, dict[str, Any]],
        llm: BaseLLM,
        audit: AuditLogger,
        guardrails: Guardrails | None = None,
        anonymizer: Anonymizer | None = None,
    ) -> None:
        self.settings = settings
        self.kb = kb
        self.patients = patients
        self.llm = llm
        self.audit = audit
        self.guardrails = guardrails or Guardrails()
        self.anonymizer = anonymizer or Anonymizer()


def _log(state: dict[str, Any], ctx: WorkflowContext, event: str, **payload: Any) -> dict[str, Any]:
    entry = ctx.audit.log(state["run_id"], event, **payload)
    state.setdefault("events", []).append(entry)
    return state


def intake(state: AssistantState, ctx: WorkflowContext) -> AssistantState:
    """Anonimiza a pergunta e valida o paciente informado."""
    result = ctx.anonymizer.anonymize(state["question"])
    state["anonymized_question"] = result.text
    if result.entities:
        _log(state, ctx, "anonymization", entities=result.entities)
    if not state.get("patient_id") or state["patient_id"] not in ctx.patients:
        raise ValueError(f"Paciente não encontrado: {state.get('patient_id')!r}")
    return _log(state, ctx, "intake", patient_id=state["patient_id"])


def fetch_patient(state: AssistantState, ctx: WorkflowContext) -> AssistantState:
    patient = ctx.patients[state["patient_id"]]
    state["patient"] = patient
    return _log(
        state,
        ctx,
        "patient_loaded",
        patient_id=patient["id"],
        age=patient.get("age"),
        sex=patient.get("sex"),
    )


def check_pending_exams(state: AssistantState, ctx: WorkflowContext) -> AssistantState:
    patient = state.get("patient") or {}
    pending = [exam for exam in patient.get("exams", []) if exam.get("status") == "pendente"]
    critical = [exam for exam in pending if exam.get("critical")]
    state["pending_exams"] = pending
    state["critical_exams"] = critical
    _log(state, ctx, "pending_exams", count=len(pending), exams=[e.get("name") for e in pending])
    return state


def alert_team(state: AssistantState, ctx: WorkflowContext) -> AssistantState:
    """Notifica a equipe quando há exames críticos pendentes (ramo condicional)."""
    names = [exam.get("name", "?") for exam in state.get("critical_exams", [])]
    message = (
        "Alerta à equipe assistencial: exames críticos pendentes — "
        + ", ".join(names)
        + ". Revisar imediatamente."
    )
    state["alerts"] = [message]
    return _log(state, ctx, "alert_team", level="critical", exams=names)


def retrieve_context(state: AssistantState, ctx: WorkflowContext) -> AssistantState:
    query = state["anonymized_question"]
    results = ctx.kb.search(
        query,
        top_k=ctx.settings.top_k,
        min_score=ctx.settings.min_retrieval_score,
    )
    state["retrieved"] = results
    state["context"] = compact_context(results)
    state["sources"] = [r.citation() for r in results]
    _log(
        state,
        ctx,
        "retrieval",
        query=query,
        sources=state["sources"],
        scores=[r.score for r in results],
    )
    return state


def draft_answer(state: AssistantState, ctx: WorkflowContext) -> AssistantState:
    patient = state.get("patient") or {}
    pending = state.get("pending_exams", [])
    exams_text = (
        "; ".join(f"{e.get('name')} (coletado em {e.get('collected_at', '?')})" for e in pending)
        or "nenhum exame pendente"
    )
    user_prompt = (
        f"Pergunta do médico: {state['anonymized_question']}\n"
        f"Resumo do paciente: {patient.get('summary', 'não informado')}\n"
        f"Condições: {', '.join(patient.get('conditions', [])) or 'não informadas'}\n"
        f"Exames pendentes: {exams_text}"
    )
    state["draft_answer"] = ctx.llm.complete(
        system=SYSTEM_PROMPT, user=user_prompt, context=state.get("context", "")
    )
    _log(state, ctx, "draft_answer", model=ctx.llm.name, chars=len(state["draft_answer"]))
    return state


def safety_review(state: AssistantState, ctx: WorkflowContext) -> AssistantState:
    verdict = ctx.guardrails.review(state.get("draft_answer", ""), state.get("sources"))
    state["safety"] = {
        "allowed": verdict.allowed,
        "requires_human_review": verdict.requires_human_review,
        "reasons": verdict.reasons,
    }
    state["requires_human_review"] = (
        verdict.requires_human_review or ctx.settings.require_human_approval
    )
    state["answer"] = verdict.sanitized_text
    _log(
        state,
        ctx,
        "safety_review",
        allowed=verdict.allowed,
        requires_human_review=verdict.requires_human_review,
        reasons=verdict.reasons,
    )
    return state


def human_approval(state: AssistantState, ctx: WorkflowContext) -> AssistantState:
    """Ponto de validação humana. Em produção, aqui entra um ``interrupt`` do LangGraph."""
    approved_by = state.get("approved_by")
    if approved_by:
        state["status"] = "validado"
        state["answer"] += f"\n\n✅ Validado por: {approved_by}."
    else:
        state["status"] = "pendente_validacao_humana"
        state["answer"] += "\n\n⏳ Pendente de validação por profissional habilitado."
    return _log(state, ctx, "human_approval", status=state["status"], approved_by=approved_by)


def finalize(state: AssistantState, ctx: WorkflowContext) -> AssistantState:
    _log(
        state,
        ctx,
        "finalized",
        status=state["status"],
        requires_human_review=state.get("requires_human_review", False),
        sources=state.get("sources", []),
        answer=state.get("answer", ""),
    )
    return state


Node = Callable[[AssistantState, WorkflowContext], AssistantState]
