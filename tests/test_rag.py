from medassist.config import get_settings
from medassist.rag import build_knowledge_base


def test_sepsis_query_retrieves_protocol():
    settings = get_settings()
    kb = build_knowledge_base(settings.protocols_path, settings.faqs_path)
    results = kb.search("sepse hipotensão lactato", top_k=3)
    ids = [r.document.id for r in results]
    assert "PROT-SEPSE-01" in ids
    assert results[0].score > 0


def test_faq_is_searchable():
    settings = get_settings()
    kb = build_knowledge_base(settings.protocols_path, settings.faqs_path)
    results = kb.search("assistente pode prescrever antibiótico", top_k=3)
    ids = [r.document.id for r in results]
    assert "FAQ-004" in ids
