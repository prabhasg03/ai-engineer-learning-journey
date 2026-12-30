"""Offline tests for the deterministic local demo providers."""

from __future__ import annotations

import math

from sourceline.config import Settings
from sourceline.providers.local import (
    LocalChatProvider,
    LocalEmbeddingProvider,
    content_terms,
    embed_text,
    expand_query_for_embedding,
    synthesise_extractive_answer,
)


def _settings(**overrides) -> Settings:
    values = {
        "_env_file": None,
        "ENV": "local",
        "PROVIDER_MODE": "local",
        "DATABASE_URL": "postgresql://sourceline:sourceline@127.0.0.1:55432/sourceline",
        "ADMIN_TOKEN": "token",
        "EMBEDDING_DIMENSIONS": 1536,
    }
    values.update(overrides)
    return Settings(**values)


def test_embedding_is_deterministic_and_normalised():
    first = embed_text("pgvector stores vectors and searches them", 256)
    second = embed_text("pgvector stores vectors and searches them", 256)
    assert first == second
    assert len(first) == 256
    norm = math.sqrt(sum(value * value for value in first))
    assert abs(norm - 1.0) < 1e-9


def test_embedding_changes_with_text_but_keeps_dimensions():
    a = embed_text("HNSW layers and ef_search", 256)
    b = embed_text("citations and abstention", 256)
    assert len(a) == len(b) == 256
    assert a != b


def test_empty_text_does_not_return_a_zero_vector():
    vector = embed_text("", 64)
    assert len(vector) == 64
    assert any(value != 0.0 for value in vector)


def test_embedding_provider_counts_calls_and_uses_configured_dimensions():
    provider = LocalEmbeddingProvider(_settings(EMBEDDING_DIMENSIONS=32))
    vectors = provider.embed(["one", "two"])
    assert provider.call_count == 1
    assert provider.model == "local-hash-v1"
    assert provider.dimensions == 32
    assert [len(vector) for vector in vectors] == [32, 32]


def test_content_terms_drop_stopwords_and_stem_plurals():
    terms = content_terms("The chunks are chunked and the retrievers retrieve")
    assert "the" not in terms
    assert "are" not in terms
    assert "chunk" in terms
    assert "retriever" in terms


def _user_message() -> str:
    return (
        "<context>\n\n"
        "[1] Topic 25 — pgvector — phase-03/topic-25/notes.md (lines 10-20) > HNSW\n"
        "<evidence>\n"
        "HNSW builds a multi-layer graph with sparse upper links. "
        "A search enters at the top layer and descends. "
        "Larger ef_search improves recall at the cost of latency.\n"
        "</evidence>\n\n"
        "[2] Topic 26 — RAG — phase-03/topic-26/notes.md (lines 5-9) > Citations\n"
        "<evidence>\n"
        "Every factual sentence carries a citation marker. "
        "Answers without full citation coverage are rejected.\n"
        "</evidence>\n"
        "</context>\n\n"
        "<question>\n"
        "How does HNSW use ef_search?\n"
        "</question>"
    )


def test_extractive_answer_is_cited_and_grounded_shape():
    result = synthesise_extractive_answer(_user_message())
    assert result["abstained"] is False
    assert result["used_markers"] == [1]
    assert "[1]" in result["answer"]
    assert "ef_search" in result["answer"]


def test_extractive_answer_abstains_without_evidence():
    result = synthesise_extractive_answer(
        "<context>\n</context>\n\n<question>\nWhat is the airspeed of a swallow?\n</question>"
    )
    assert result["abstained"] is True
    assert result["abstention_reason"] == "insufficient_evidence"
    assert result["used_markers"] == []


def _resume_message() -> str:
    return (
        "<context>\n\n"
        "[1] Sri Venkata Prabhas Guda - Resume — uploads/r.pdf (lines 1-8) "
        "> Sri Venkata Prabhas Guda - Resume > Page 1\n"
        "<evidence>\n"
        "SRI VENKATA PRABHAS GUDA\n"
        "Software Consultant | Hyderabad, Telangana, India\n"
        "prabhasg03@gmail.com | linkedin.com/in/prabhasguda | github.com/prabhasg03\n"
        "Professional Summary\n"
        "Software Consultant with experience in backend and full-stack development using "
        "Java, Spring Boot, and REST APIs.\n"
        "</evidence>\n\n"
        "[2] Sri Venkata Prabhas Guda - Resume — uploads/r.pdf (lines 20-28) "
        "> Sri Venkata Prabhas Guda - Resume > Page 2 — Certifications\n"
        "<evidence>\n"
        "AWS Certified Developer – Associate Amazon Web Services | Jul 2026 – Jul 2029\n"
        "Google Cloud Computing Foundations Certificate Google | Oct 2024\n"
        "</evidence>\n\n"
        "[3] Sri Venkata Prabhas Guda - Resume — uploads/r.pdf (lines 40-48) "
        "> Sri Venkata Prabhas Guda - Resume > Page 2 — Projects\n"
        "<evidence>\n"
        "Developed a full-stack Internet Banking Portal with secure authentication, account "
        "management, transaction processing, and administrative functionality.\n"
        "Implemented JWT authentication, Spring Security, and role-based authorization.\n"
        "</evidence>\n"
        "</context>\n\n"
        "<question>\n{question}\n</question>"
    )


def test_extractive_answer_expands_role_and_location_terms():
    result = synthesise_extractive_answer(
        _resume_message().format(
            question="What is his current role and where is he based?"
        )
    )
    assert result["abstained"] is False
    assert "Software Consultant" in result["answer"]
    assert "Hyderabad" in result["answer"]


def test_extractive_answer_uses_section_heading_for_certifications():
    result = synthesise_extractive_answer(
        _resume_message().format(question="Which certifications does he hold?")
    )
    assert result["abstained"] is False
    assert result["used_markers"] == [2]
    assert "AWS Certified" in result["answer"]


def test_expand_query_for_embedding_adds_thesaurus_terms():
    expanded = expand_query_for_embedding("Which companies has he worked for?")
    assert "experience" in expanded
    assert expanded.startswith("Which companies has he worked for?")
    assert expand_query_for_embedding("What is the airspeed of a swallow?") == (
        "What is the airspeed of a swallow?"
    )


def test_summary_expansion_points_at_overview_sections():
    expanded = expand_query_for_embedding(
        "Summarize the resume in three bullet points."
    )
    assert "summary" in expanded
    assert "profile" in expanded
    assert "overview" in expanded


def test_summary_question_uses_breadth_not_keyword_overlap():
    message = (
        "<context>\n\n"
        "[1] Resume — uploads/r.pdf (lines 1-6) > Resume > Page 1 — Professional Summary\n"
        "<evidence>\n"
        "Software Consultant with experience in backend and full-stack development.\n"
        "</evidence>\n\n"
        "[2] Resume — uploads/r.pdf (lines 7-12) > Resume > Page 1 — Technical Skills\n"
        "<evidence>\n"
        "Backend: Java, Spring Boot, REST APIs, JWT, and Microservices.\n"
        "</evidence>\n\n"
        "[3] Resume — uploads/r.pdf (lines 20-24) > Resume > Page 1 — Education\n"
        "<evidence>\n"
        "B.Tech in Artificial Intelligence and Machine Learning with a CGPA of 8.4/10.\n"
        "</evidence>\n"
        "</context>\n\n"
        "<question>\nSummarize the resume in three bullet points.\n</question>"
    )
    result = synthesise_extractive_answer(message)

    assert result["abstained"] is False
    assert "Software Consultant" in result["answer"]
    assert len(result["used_markers"]) >= 2


def test_company_and_date_question_answers_from_experience_heading():
    message = (
        "<context>\n\n"
        "[1] Resume — uploads/r.pdf (lines 1-8) > Resume > Page 1 — Professional Experience\n"
        "<evidence>\n"
        "Coforge Aug 2025 – Present\n"
        "Associate - Cloud & Infrastructure Hyderabad, Telangana, India\n"
        "Cantilever Labs Jun 2024 – Aug 2024\n"
        "Technical Content Developer – Intern Hyderabad, Telangana, India\n"
        "</evidence>\n"
        "</context>\n\n"
        "<question>\nWhich companies has he worked for and when?\n</question>"
    )
    result = synthesise_extractive_answer(message)

    assert result["abstained"] is False
    assert "Coforge" in result["answer"]
    assert "Cantilever" in result["answer"]


def test_extractive_answer_selects_multiple_lines_from_one_marker():
    message = (
        "<context>\n\n"
        "[1] Resume — uploads/r.pdf (lines 1-6) > Resume > Page 1 — Professional Experience\n"
        "<evidence>\n"
        "Coforge Aug 2025 – Present\n"
        "Associate - Cloud & Infrastructure Hyderabad, Telangana, India\n"
        "- Support cloud and infrastructure operations, contributing to application "
        "reliability and issue resolution.\n"
        "- Collaborate with cross-functional teams to troubleshoot technical issues and "
        "support timely resolution of production and application problems.\n"
        "</evidence>\n"
        "</context>\n\n"
        "<question>\nDescribe his cloud infrastructure and application support work.\n</question>"
    )
    result = synthesise_extractive_answer(message)

    assert result["abstained"] is False
    assert result["used_markers"] == [1]
    assert "[1]." in result["answer"]
    assert result["answer"].count("[1]") >= 2
    assert "He supports cloud and infrastructure operations" in result["answer"]


def test_current_role_question_ignores_closed_date_ranges():
    message = (
        "<context>\n\n"
        "[1] Resume — uploads/r.pdf (lines 1-8) > Resume > Page 1 — Professional Experience\n"
        "<evidence>\n"
        "Coforge Aug 2025 – Present\n"
        "Associate - Cloud & Infrastructure Hyderabad, Telangana, India\n"
        "- Support cloud and infrastructure operations and application reliability.\n"
        "Cantilever Labs Jun 2024 – Aug 2024\n"
        "Technical Content Developer – Intern Hyderabad, Telangana, India\n"
        "- Created and tested coding challenges covering data structures and algorithms.\n"
        "</evidence>\n"
        "</context>\n\n"
        "<question>\nWhat is his current role?\n</question>"
    )
    result = synthesise_extractive_answer(message)

    assert result["abstained"] is False
    assert "Coforge" in result["answer"]
    assert "Cantilever" not in result["answer"]


def test_cross_marker_evidence_must_be_nearly_as_strong_as_the_best_chunk():
    message = (
        "<context>\n\n"
        "[1] Resume — uploads/r.pdf (lines 1-4) > Resume > Page 1 — Professional Experience\n"
        "<evidence>\n"
        "Coforge Aug 2025 – Present\n"
        "Associate - Cloud & Infrastructure Hyderabad, Telangana, India\n"
        "</evidence>\n\n"
        "[2] Resume — uploads/r.pdf (lines 5-7) > Resume > Page 1\n"
        "<evidence>\n"
        "Software Consultant | Hyderabad, Telangana, India\n"
        "AWS Certified Developer – Associate with experience across software development, "
        "cloud technologies, AI/ML, and application engineering.\n"
        "</evidence>\n"
        "</context>\n\n"
        "<question>\nWhat is his current role and where is he based?\n</question>"
    )
    result = synthesise_extractive_answer(message)

    # The header line is a strong second source for role and location, but the
    # certification summary is not: it must not pad the answer.
    assert "Software Consultant" in result["answer"]
    assert "AWS Certified" not in result["answer"]


def test_role_answer_is_a_complete_sentence():
    result = synthesise_extractive_answer(
        _resume_message().format(
            question="What is his current role and where is he based?"
        )
    )
    assert result["abstained"] is False
    assert (
        "He describes himself as a Software Consultant based in "
        "Hyderabad, Telangana, India [1]." in result["answer"]
    )


def test_skill_answer_uses_singular_verb_agreement():
    message = (
        "<context>\n\n"
        "[1] Resume — uploads/r.pdf (lines 7-12) > Resume > Page 1 — Technical Skills\n"
        "<evidence>\n"
        "Backend: Java, Spring Boot, REST APIs, JWT, and Microservices.\n"
        "Languages: Java, Python, and SQL.\n"
        "</evidence>\n"
        "</context>\n\n"
        "<question>\nWhich backend technologies and frameworks does he use?\n</question>"
    )
    result = synthesise_extractive_answer(message)
    assert result["abstained"] is False
    assert "His backend stack includes Java, Spring Boot" in result["answer"]
    assert "His language skills include Java, Python, and SQL" in result["answer"]


def test_education_answer_is_a_complete_sentence():
    message = (
        "<context>\n\n"
        "[1] Resume — uploads/r.pdf (lines 20-24) > Resume > Page 1 — Education\n"
        "<evidence>\n"
        "Sri Indu Institute of Engineering and Technology 2021 – 2025\n"
        "B.Tech in Artificial Intelligence and Machine Learning with a "
        "CGPA of 8.4/10\n"
        "</evidence>\n"
        "</context>\n\n"
        "<question>\nWhat is his educational background?\n</question>"
    )
    result = synthesise_extractive_answer(message)
    assert result["abstained"] is False
    assert (
        "He holds a B.Tech in Artificial Intelligence and Machine Learning"
        in (result["answer"])
    )
    assert "with a CGPA of 8.4/10" in result["answer"]


def test_certification_answer_is_a_complete_sentence():
    result = synthesise_extractive_answer(
        _resume_message().format(question="Which certifications does he hold?")
    )
    assert result["abstained"] is False
    assert "His certifications include" in result["answer"]
    assert "(Jul 2026 – Jul 2029)" in result["answer"]
    assert "(Oct 2024)" in result["answer"]


def test_contact_answer_is_a_complete_sentence():
    result = synthesise_extractive_answer(
        _resume_message().format(question="How can I contact him?")
    )
    assert result["abstained"] is False
    assert "You can email him at prabhasg03@gmail.com" in result["answer"]
    assert "LinkedIn" in result["answer"]
    assert "GitHub" in result["answer"]


def test_contact_answer_lowercases_possessive_mid_sentence():
    message = (
        _resume_message()
        .replace(
            "github.com/prabhasg03\n",
            "github.com/prabhasg03 | prabhasg03.github.io/Portfolio_Website\n",
        )
        .replace("{question}", "How can I contact him?")
    )
    result = synthesise_extractive_answer(message)
    assert result["abstained"] is False
    assert (
        "view his portfolio at prabhasg03.github.io/Portfolio_Website"
        in result["answer"]
    )
    assert "His portfolio" not in result["answer"]


def test_education_answer_prefers_education_section_over_summary():
    message = (
        "<context>\n\n"
        "[1] Resume — uploads/r.pdf (lines 1-8) > Resume > Page 1\n"
        "<evidence>\n"
        "Software Consultant with experience in backend development.\n"
        "B.Tech graduate in Artificial Intelligence and Machine Learning with an "
        "IEEE-published research project.\n"
        "</evidence>\n\n"
        "[2] Resume — uploads/r.pdf (lines 20-24) > Resume > Page 1 — Education\n"
        "<evidence>\n"
        "Gokaraju Rangaraju Institute of Engineering and Technology "
        "Dec 2021 – May 2025\n"
        "B.Tech in Artificial Intelligence and Machine Learning CGPA: 8.73/10\n"
        "</evidence>\n"
        "</context>\n\n"
        "<question>\nWhat is his educational background?\n</question>"
    )
    result = synthesise_extractive_answer(message)
    assert result["abstained"] is False
    assert "Gokaraju Rangaraju Institute" in result["answer"]
    assert "B.Tech graduate" not in result["answer"]
    assert result["used_markers"] == [2]


def test_project_stack_sentence_formats_url_in_generic_fallback():
    message = (
        "<context>\n\n"
        "[1] Resume — uploads/r.pdf (lines 66-86) > Resume > Page 2 — Projects (continued)\n"
        "<evidence>\n"
        "E-Telemedicine Platform Nov 2025 – Jan 2026\n"
        "Java 17, Spring Boot, React.js, Microservices, JWT, MySQL, Maven "
        "github.com/prabhasg03/Capstone_Project\n"
        "</evidence>\n"
        "</context>\n\n"
        "<question>\nDoes the E-Telemedicine Platform use microservices and JWT?\n"
        "</question>"
    )
    result = synthesise_extractive_answer(message)
    assert result["abstained"] is False
    assert "available at github.com/prabhasg03/Capstone_Project" in result["answer"]
    assert "Maven github.com" not in result["answer"]


def test_broad_project_question_covers_distinct_projects():
    message = (
        "<context>\n\n"
        "[1] Resume — uploads/r.pdf (lines 84-91) > Resume > Page 2 — Projects (continued)\n"
        "<evidence>\n"
        "IoT-based Air Pollution Monitoring and Prediction System Jan 2024 – Jun 2024\n"
        "Python, Arduino, MQ135, MQ2, DHT11, PySerial, Machine Learning "
        "github.com/prabhasg03/academic_work/tree/Mini-Project\n"
        "- Developed an IoT-based system for real-time environmental monitoring and "
        "machine-learning-based air-quality prediction.\n"
        "- Integrated MQ135, MQ2, and DHT11 sensors with Arduino for air-quality "
        "monitoring.\n"
        "</evidence>\n\n"
        "[2] Resume — uploads/r.pdf (lines 66-86) > Resume > Page 2 — Projects (continued)\n"
        "<evidence>\n"
        "E-Telemedicine Platform Nov 2025 – Jan 2026\n"
        "Java 17, Spring Boot, React.js, Microservices, JWT, MySQL, Maven "
        "github.com/prabhasg03/Capstone_Project\n"
        "- Developed a cloud-native E-Telemedicine Platform as a Java Full Stack "
        "capstone project using a modular microservices architecture.\n"
        "</evidence>\n\n"
        "[3] Resume — uploads/r.pdf (lines 55-62) > Resume > Page 1 — Projects\n"
        "<evidence>\n"
        "Internet Banking Portal Sep 2025 – Nov 2025\n"
        "Java 21, Spring Boot, Spring Security, JWT, React.js, MySQL "
        "github.com/prabhasg03/Internet_Banking_Portal\n"
        "- Developed a full-stack Internet Banking Portal with secure authentication "
        "and administrative functionality.\n"
        "</evidence>\n"
        "</context>\n\n"
        "<question>\nWhat are his key projects?\n</question>"
    )
    result = synthesise_extractive_answer(message)
    assert result["abstained"] is False
    for project in ("IoT", "E-Telemedicine", "Internet Banking Portal"):
        assert project in result["answer"]
    assert result["used_markers"] == [1, 2, 3]


def test_publication_answer_has_no_double_punctuation():
    message = (
        "<context>\n\n"
        "[1] Resume — uploads/r.pdf (lines 30-38) > Resume > Page 2 — Publications\n"
        "<evidence>\n"
        "A Hybrid Retrieval Approach for Grounded Question Answering\n"
        "Research paper on grounded retrieval and citation validation.\n"
        "Publication: IEEE International Conference on AI, Dec 2025.\n"
        "Authors: A. Kumar, B. Rao.\n"
        "</evidence>\n"
        "</context>\n\n"
        "<question>\nTell me about his publication.\n</question>"
    )
    result = synthesise_extractive_answer(message)
    assert result["abstained"] is False
    assert "His IEEE publication" in result["answer"]
    assert ".," not in result["answer"]
    assert "with authors A. Kumar, B. Rao [1]." in result["answer"]


def test_summary_answer_starts_with_a_sentence():
    result = synthesise_extractive_answer(
        _resume_message().format(
            question="Summarize the resume in three bullet points."
        )
    )
    assert result["abstained"] is False
    assert "He is a Software Consultant with experience" in result["answer"]


def test_generic_document_uses_neutral_framing():
    message = (
        "<context>\n\n"
        "[1] Topic 25 — pgvector — phase-03/topic-25/notes.md (lines 1-6) > HNSW\n"
        "<evidence>\n"
        "Backend: HNSW, FAISS, and pgvector.\n"
        "</evidence>\n"
        "</context>\n\n"
        "<question>\nWhich backend technologies does the note mention?\n</question>"
    )
    result = synthesise_extractive_answer(message)
    assert result["abstained"] is False
    assert "The document's backend stack includes" in result["answer"]
    assert "His " not in result["answer"]
    assert "He " not in result["answer"]
    assert "candidate" not in result["answer"]


def test_local_chat_provider_returns_extractive_json():
    provider = LocalChatProvider(_settings(), max_words=50)
    payload = provider.complete_json(
        system="You are Sourceline.",
        user=_user_message(),
        temperature=0.0,
        max_output_tokens=100,
    )
    assert provider.call_count == 1
    assert provider.model == "local-extractive-v1"
    assert payload["abstained"] is False
    assert "[1]" in payload["answer"]
