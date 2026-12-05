from medassist.security.anonymizer import Anonymizer


def test_masks_pii_and_preserves_mapping():
    anonymizer = Anonymizer()
    text = "Paciente: Maria Silva, CPF 123.456.789-09, tel (11) 98765-4321, email maria@example.com."
    result = anonymizer.anonymize(text)

    assert "Maria Silva" not in result.text
    assert "123.456.789-09" not in result.text
    assert "98765-4321" not in result.text
    assert "maria@example.com" not in result.text
    assert "NAME_1" in result.text
    assert "CPF_1" in result.text
    assert result.mapping["CPF_1"] == "123.456.789-09"


def test_repeated_values_reuse_placeholder():
    anonymizer = Anonymizer()
    text = "Contato: a@b.com. Confirmar com a@b.com."
    result = anonymizer.anonymize(text)
    assert result.text.count("EMAIL_1") == 2


def test_anonymize_record_recurses():
    anonymizer = Anonymizer()
    record = {"patient": {"email": "x@y.com", "notes": ["ligar para 11 99999-8888"]}}
    clean, mapping = anonymizer.anonymize_record(record)
    assert "x@y.com" not in str(clean)
    assert len(mapping) == 2
