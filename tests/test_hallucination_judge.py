
from agents.judges.hallucination_judge import HallucinationJudge


def test_supported_claim():
    judge = HallucinationJudge()

    result = judge.evaluate(
        response="Machine learning enables computers to learn from data.",
        source_document=(
            "Machine learning is a branch of artificial intelligence "
            "that enables computers to learn from data."
        )
    )

    assert result["status"] == "evaluated"
    assert result["claims"][0]["classification"] == "supported"


def test_unsupported_claim():
    judge = HallucinationJudge()

    result = judge.evaluate(
        response="Machine learning was invented in 1905.",
        source_document=(
            "Machine learning enables computers to learn from data."
        )
    )

    assert result["status"] == "evaluated"
    assert result["claims"][0]["classification"] == "potentially_unsupported"


def test_missing_source():
    judge = HallucinationJudge()

    result = judge.evaluate(
        response="Machine learning enables computers to learn from data."
    )

    assert result["status"] == "insufficient_evidence"
    assert result["score"] is None


def test_multiple_claims():
    judge = HallucinationJudge()

    result = judge.evaluate(
        response=(
            "Machine learning enables computers to learn from data. "
            "The moon is made of cheese."
        ),
        source_document=(
            "Machine learning enables computers to learn from data."
        )
    )

    assert len(result["claims"]) == 2
    assert result["claims"][0]["classification"] == "supported"
    assert result["claims"][1]["classification"] == "potentially_unsupported"
def test_contradictory_claim():
    judge = HallucinationJudge()

    result = judge.evaluate(
        response=(
            "Machine learning does not enable "
            "computers to learn from data."
        ),
        source_document=(
            "Machine learning enables computers "
            "to learn from data."
        )
    )

    assert result["status"] == "evaluated"
    assert result["claims"][0]["classification"] == "contradictory"

def test_numbered_list_items_are_split_correctly():
    judge = HallucinationJudge()

    response = (
        "1. Leading the Council of Ministers.\n"
        "2. Coordinating the work of different ministries.\n"
        "3. Representing India in international meetings."
    )

    sentences = judge.split_sentences(response)

    assert len(sentences) == 3
    assert sentences[0] == "Leading the Council of Ministers."
    assert sentences[1] == "Coordinating the work of different ministries."
    assert sentences[2] == "Representing India in international meetings."
def test_unsupported_person_name_is_not_accepted_as_supported():
    judge = HallucinationJudge()

    # Simulate high semantic similarity to expose the limitation.
    judge.calculate_semantic_similarity = (
        lambda claim, evidence: 90.0
    )

    result = judge.evaluate(
        response=(
            "Narendra Modi is the Prime Minister of India."
        ),
        source_document=(
            "The Prime Minister of India is the head "
            "of the Union Government."
        )
    )

    assert result["status"] == "evaluated"
    assert (
        result["claims"][0]["classification"]
        == "potentially_unsupported"
    )

def test_sentence_initial_gerunds_are_not_detected_as_named_entities():
    judge = HallucinationJudge()

    source = (
        "The Prime Minister represents the country "
        "in international affairs."
    )

    claims = [
        "Leading the Council of Ministers.",
        "Advising the President on appointments.",
        "Representing India in international meetings.",
    ]

    for claim in claims:
        assert judge.find_unsupported_named_entities(
            claim,
            source
        ) == []

def test_unsupported_numeric_detail_is_detected():
    judge = HallucinationJudge()

    result = judge.evaluate(
        response="Mumtaz Mahal died in 1631.",
        source_document=(
            "Mughal Emperor Shah Jahan commissioned "
            "the Taj Mahal in memory of Mumtaz Mahal."
        )
    )

    claim = result["claims"][0]

    assert claim["classification"] == "potentially_unsupported"
    assert claim["unsupported_numeric_details"] == ["1631"]


def test_supported_numeric_detail_is_not_flagged():
    judge = HallucinationJudge()

    result = judge.evaluate(
        response="Construction began around 1632.",
        source_document=(
            "Construction of the Taj Mahal began around 1632."
        )
    )

    claim = result["claims"][0]

    assert claim["classification"] == "supported"
    assert claim["unsupported_numeric_details"] == []
