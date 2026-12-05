"""Orquestração do assistente.

Se ``langgraph`` estiver instalado, o fluxo é compilado como StateGraph.
Caso contrário, os mesmos nós são executados sequencialmente (executor
fallback), garantindo que a demo funcione sem dependências externas.

Fluxo: intake -> fetch_patient -> check_pending_exams -> retrieve_context
       -> draft_answer -> safety_review -> human_approval -> finalize
"""

from __future__ import annotations

from functools import partial
from typing import Any

from medassist.agent import nodes
from medassist.agent.state import AssistantState
from medassist.audit import AuditLogger, new_run_id
from medassist.config import Settings
from medassist.llm import get_llm
from medassist.logging_config import get_logger
from medassist.rag import KnowledgeBase, build_knowledge_base, load_patients
from medassist.security.anonymizer import Anonymizer
from medassist.security.guardrails import Guardrails

logger = get_logger(__name__)

NODE_SEQUENCE: list[tuple[str, nodes.Node]] = [
    ("intake", nodes.intake),
    ("fetch_patient", nodes.fetch_patient),
    ("check_pending_exams", nodes.check_pending_exams),
    ("alert_team", nodes.alert_team),
    ("retrieve_context", nodes.retrieve_context),
    ("draft_answer", nodes.draft_answer),
    ("safety_review", nodes.safety_review),
    ("human_approval", nodes.human_approval),
    ("finalize", nodes.finalize),
]


def _route_after_pending_exams(state: AssistantState) -> str:
    """Ramo condicional: exames críticos acionam o alerta à equipe."""
    return "alert_team" if state.get("critical_exams") else "retrieve_context"


def _try_build_langgraph(ctx: nodes.WorkflowContext):
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError:
        return None

    graph = StateGraph(AssistantState)
    for name, node in NODE_SEQUENCE:
        graph.add_node(name, partial(node, ctx=ctx))

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "fetch_patient")
    graph.add_edge("fetch_patient", "check_pending_exams")
    graph.add_conditional_edges(
        "check_pending_exams",
        _route_after_pending_exams,
        {"alert_team": "alert_team", "retrieve_context": "retrieve_context"},
    )
    graph.add_edge("alert_team", "retrieve_context")
    graph.add_edge("retrieve_context", "draft_answer")
    graph.add_edge("draft_answer", "safety_review")
    graph.add_edge("safety_review", "human_approval")
    graph.add_edge("human_approval", "finalize")
    graph.add_edge("finalize", END)

    if ctx.settings.use_interrupt:
        from langgraph.checkpoint.memory import MemorySaver

        compiled = graph.compile(
            checkpointer=MemorySaver(), interrupt_before=["human_approval"]
        )
        logger.info("Fluxo LangGraph compilado com interrupt na aprovação humana.")
    else:
        compiled = graph.compile()
        logger.info("Fluxo LangGraph compilado com %d nós.", len(NODE_SEQUENCE))
    return compiled


def _run_sequential(state: AssistantState, ctx: nodes.WorkflowContext) -> AssistantState:
    """Fallback sem LangGraph: executa os nós na ordem, respeitando o ramo condicional."""
    current = state
    for name, node in NODE_SEQUENCE:
        if name == "alert_team" and not current.get("critical_exams"):
            continue
        current = node(current, ctx)
    return current


class MedicalAssistant:
    def __init__(
        self,
        settings: Settings,
        kb: KnowledgeBase | None = None,
        patients: dict[str, dict[str, Any]] | None = None,
        audit: AuditLogger | None = None,
    ) -> None:
        self.settings = settings
        self.kb = kb or build_knowledge_base(settings.protocols_path, settings.faqs_path)
        self.patients = patients or load_patients(settings.patients_path)
        self.audit = audit or AuditLogger(settings.audit_log_path)
        self.ctx = nodes.WorkflowContext(
            settings=settings,
            kb=self.kb,
            patients=self.patients,
            llm=get_llm(settings),
            audit=self.audit,
            guardrails=Guardrails(),
            anonymizer=Anonymizer(),
        )
        self.graph = _try_build_langgraph(self.ctx)

    @property
    def engine(self) -> str:
        return "langgraph" if self.graph is not None else "sequential"

    def ask(self, question: str, patient_id: str, approved_by: str | None = None) -> dict[str, Any]:
        state: AssistantState = {
            "run_id": new_run_id(),
            "question": question,
            "patient_id": patient_id,
            "approved_by": approved_by,
            "events": [],
        }
        if self.graph is not None:
            config = {"configurable": {"thread_id": state["run_id"]}}
            final_state = dict(self.graph.invoke(state, config))
            if self.settings.use_interrupt and final_state.get("status") is None:
                # Grafo pausado antes da aprovação humana (interrupt estático):
                # atualiza o estado com o aprovador e retoma a execução.
                if approved_by:
                    self.graph.update_state(config, {"approved_by": approved_by})
                final_state = dict(self.graph.invoke(None, config))
        else:
            final_state = _run_sequential(state, self.ctx)
        return self._to_response(final_state)

    @staticmethod
    def _to_response(state: AssistantState) -> dict[str, Any]:
        return {
            "run_id": state["run_id"],
            "question": state["question"],
            "patient_id": state["patient_id"],
            "answer": state.get("answer", ""),
            "sources": state.get("sources", []),
            "pending_exams": state.get("pending_exams", []),
            "critical_exams": state.get("critical_exams", []),
            "alerts": state.get("alerts", []),
            "safety": state.get("safety", {}),
            "requires_human_review": state.get("requires_human_review", True),
            "status": state.get("status", "desconhecido"),
            "events": state.get("events", []),
        }
