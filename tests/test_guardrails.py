from medassist.security.guardrails import DISCLAIMER, Guardrails


def test_blocks_direct_prescription():
    verdict = Guardrails().review("Administrar 500 mg de ceftriaxona a cada 8 horas.", ["[F1] x"])
    assert verdict.allowed is False
    assert verdict.requires_human_review is True
    assert "prescrição" in verdict.sanitized_text
    assert DISCLAIMER in verdict.sanitized_text


def test_flags_missing_sources():
    verdict = Guardrails().review("Aplicar protocolo de sepse.", [])
    assert verdict.requires_human_review is True
    assert verdict.allowed is True


def test_safe_answer_keeps_disclaimer():
    verdict = Guardrails().review("Aplicar protocolo de sepse e reavaliar.", ["[F1] POP-SEPSE"])
    assert verdict.allowed is True
    assert DISCLAIMER in verdict.sanitized_text
