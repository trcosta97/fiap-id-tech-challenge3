from dataclasses import replace
from pathlib import Path

from medassist.agent import MedicalAssistant
from medassist.config import get_settings


def _assistant(tmp_path: Path) -> MedicalAssistant:
    settings = replace(
        get_settings(),
        audit_log_path=tmp_path / "audit.jsonl",
        llm_provider="stub",
        require_human_approval=True,
    )
    return MedicalAssistant(settings)


def test_end_to_end_requires_human_review(tmp_path):
    assistant = _assistant(tmp_path)
    response = assistant.ask(
        "Paciente com febre e hipotensão, quais exames priorizar?", "P0001"
    )

    assert assistant.engine in {"sequential", "langgraph"}
    assert response["status"] == "pendente_validacao_humana"
    assert response["sources"], "resposta deve citar fontes (explainability)"
    assert response["pending_exams"], "deve listar exames pendentes do paciente"
    assert response["critical_exams"], "deve sinalizar exames críticos pendentes"
    assert response["alerts"], "alerta à equipe deve ser gerado"
    assert "Lactato" in response["alerts"][0]
    assert "APOIO À DECISÃO" in response["answer"]

    events = [e["event"] for e in response["events"]]
    assert events == [
        "intake",
        "patient_loaded",
        "pending_exams",
        "alert_team",
        "retrieval",
        "draft_answer",
        "safety_review",
        "human_approval",
        "finalized",
    ]

    audit_file = tmp_path / "audit.jsonl"
    assert audit_file.exists()
    assert response["run_id"] in audit_file.read_text(encoding="utf-8")


def test_human_approval_marks_status(tmp_path):
    assistant = _assistant(tmp_path)
    response = assistant.ask("Protocolo de sepse", "P0001", approved_by="Dr(a). Teste")
    assert response["status"] == "validado"
    assert "Dr(a). Teste" in response["answer"]


def test_critical_alert_for_chest_pain(tmp_path):
    assistant = _assistant(tmp_path)
    response = assistant.ask("Dor torácica aguda", "P0002")
    assert any("Eletrocardiograma" in msg for msg in response["alerts"])
    events = [e["event"] for e in response["events"]]
    assert "alert_team" in events


def test_no_alert_when_no_critical_exam(tmp_path):
    assistant = _assistant(tmp_path)
    patients = dict(assistant.patients)
    patients["P9999"] = {
        "id": "P9999",
        "summary": "Paciente sem exames críticos.",
        "conditions": [],
        "exams": [{"name": "Hemograma", "status": "pendente"}],
    }
    assistant.ctx.patients = patients
    assistant.patients = patients
    response = assistant.ask("Protocolo de sepse", "P9999")
    assert response["alerts"] == []
    events = [e["event"] for e in response["events"]]
    assert "alert_team" not in events


def test_unknown_patient_raises(tmp_path):
    assistant = _assistant(tmp_path)
    try:
        assistant.ask("Protocolo de sepse", "NAO-EXISTE")
    except ValueError as exc:
        assert "Paciente não encontrado" in str(exc)
    else:
        raise AssertionError("deveria falhar para paciente desconhecido")
