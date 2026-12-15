"""Offline tests for the shared sentence splitter."""

from sourceline.domain.citations import split_sentences


def test_split_sentences_keeps_initials_and_abbreviations_inside_a_sentence() -> None:
    text = (
        "Authors: Sri Venkata Prabhas Guda, M. Shamila, Ramajoshi Kolaparthi. "
        "Published by IEEE in Dec. 2024."
    )
    sentences = split_sentences(text)

    assert len(sentences) == 2
    assert sentences[0].startswith("Authors:")
    assert "M. Shamila" in sentences[0]
    assert sentences[1].startswith("Published by IEEE")


def test_split_sentences_still_splits_normal_prose() -> None:
    sentences = split_sentences("First claim. Second claim! Third question?")
    assert sentences == ["First claim.", "Second claim!", "Third question?"]
