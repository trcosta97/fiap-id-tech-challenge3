"""Testes de integração com LangGraph (skipped se a dependência não existir)."""

from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

from medassist.agent import MedicalAssistant
from medassist.config import get_settings


def _assistant(tmp_path: Path, *, use_interrupt: bool) -> MedicalAssistant:
    settings = replace(
        get_settings(),
        audit_log_path=tmp_path / "audit.jsonl",
        llm_provider="stub",
        require_human_approval=True,
        use_interrupt=use_interrupt,
    )
    return MedicalAssistant(settings)


def test_langgraph_conditional_alert(tmp_path):
    assistant = _assistant(tmp_path, use_interrupt=False)
    assert assistant.engine == "langgraph"

    response = assistant.ask("Dor torácica aguda", "P0002")

    assert "alert_team" in [e["event"] for e in response["events"]]
    assert any("Eletrocardiograma" in msg for msg in response["alerts"])
    assert response["status"] == "pendente_validacao_humana"


def test_langgraph_interrupt_resumes_with_approval(tmp_path):
    assistant = _assistant(tmp_path, use_interrupt=True)
    assert assistant.engine == "langgraph"

    response = assistant.ask("Protocolo de sepse", "P0001", approved_by="Dra. Teste")

    assert response["status"] == "validado"
    assert "Dra. Teste" in response["answer"]
    assert "finalized" in [e["event"] for e in response["events"]]
