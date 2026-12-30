from sourceline.domain.prompt import SYSTEM_TEMPLATE


def test_system_prompt_requires_complete_natural_language_sentences():
    assert "complete, natural-language sentences" in SYSTEM_TEMPLATE
    assert "Do not return fragments" in SYSTEM_TEMPLATE
    assert "standalone values" in SYSTEM_TEMPLATE
