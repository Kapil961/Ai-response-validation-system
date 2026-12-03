
import re

from typing import Optional


class CompletenessJudge:

    def __init__(
        self,
        completeness_threshold: float = 70.0,
        embedding_model=None,
        semantic_threshold: float = 0.60,
    ):

        if not 0 <= semantic_threshold <= 1:
            raise ValueError(
                "semantic_threshold must be between 0 and 1."
            )

        self.completeness_threshold = completeness_threshold
        self.embedding_model = embedding_model
        self.semantic_threshold = semantic_threshold

        self.stop_words = {
            "what", "is", "are", "the", "a", "an",
            "of", "in", "on", "to", "for", "and",
            "how", "why", "when", "where", "does",
            "do", "can", "could", "would", "should",
            "explain", "describe", "discuss", "define",
            "tell", "me", "about", "give", "provide",
            "it", "its", "this", "that", "these", "those",
            "he", "she", "they", "we", "you", "i",
            "be", "been", "being", "was", "were",
            "has", "have", "had", "your", "my",
            "who", "whom", "whose",
        }

        self.purpose_patterns = [
            r"\bin memory of\b",
            r"\bin honour of\b",
            r"\bin honor of\b",
            r"\bto honour\b",
            r"\bto honor\b",
            r"\bto commemorate\b",
            r"\bas a tribute to\b",
            r"\bto pay tribute to\b",
            r"\bto remember\b",
            r"\bto memorialize\b",
            r"\bdedicated to\b",
            r"\bin remembrance of\b",
        ]

    def tokenize(self, text: str) -> set:

        words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

        return {
            word for word in words
            if word not in self.stop_words
        }

    def calculate_semantic_similarity(
        self,
        concept: str,
        response_sentences: list,
    ) -> Optional[float]:

        if self.embedding_model is None or not response_sentences:
            return None

        try:

            embeddings = self.embedding_model.encode(
                [concept] + response_sentences
            )

            similarities = [
                sum(
                    float(a) * float(b)
                    for a, b in zip(
                        embeddings[0],
                        sentence_embedding
                    )
                )
                for sentence_embedding in embeddings[1:]
            ]

            return max(
                max(-1.0, min(1.0, score))
                for score in similarities
            )

        except Exception:
            return None

    def generate_missing_concept_reasons(
        self,
        missing_concepts: set,
    ) -> dict:

        """Generate an explanation for each missing concept."""

        reasons = {}

        for concept in sorted(missing_concepts):

            reasons[concept] = (
                f"The response does not sufficiently address "
                f"the expected concept '{concept}'. "
                f"No adequate lexical or semantic match "
                f"was identified."
            )

        return reasons

    def extract_question_aspects(self, question: str) -> list:

        """
        Split questions containing multiple interrogative clauses
        into separate expected aspects.
        """

        aspects = re.split(
            r"\band\s+(?=(?:who|what|why|how|when|where|which)\b)",
            question,
            flags=re.IGNORECASE,
        )

        return [
            aspect.strip(" ,?.")
            for aspect in aspects
            if aspect.strip(" ,?.")
        ]

    def matches_purpose_aspect(
        self,
        aspect: str,
        response: str,
    ) -> bool:

        """
        Recognize common expressions that explain the purpose
        or reason behind an action or construction.
        """

        aspect_lower = aspect.lower()

        asks_about_purpose = bool(
            re.search(
                r"\bwhy\b|\bpurpose\b|\breason\b",
                aspect_lower,
            )
        )

        if not asks_about_purpose:
            return False

        response_lower = response.lower()

        return any(
            re.search(pattern, response_lower)
            for pattern in self.purpose_patterns
        )

    def evaluate_aspect(
        self,
        aspect: str,
        response: str,
        response_sentences: list,
    ) -> bool:

        """Check whether an expected question aspect is addressed."""

        aspect_concepts = self.tokenize(aspect)
        response_concepts = self.tokenize(response)

        if not aspect_concepts:
            return False

        matched_concepts = aspect_concepts & response_concepts

        lexical_match = (
            len(matched_concepts) / len(aspect_concepts) >= 0.5
        )

        semantic_score = self.calculate_semantic_similarity(
            aspect,
            response_sentences,
        )

        semantic_match = (
            semantic_score is not None
            and semantic_score >= self.semantic_threshold
        )

        purpose_match = self.matches_purpose_aspect(
            aspect,
            response,
        )

        return lexical_match or semantic_match or purpose_match

    def evaluate(self, question: str, response: str) -> dict:

        expected_concepts = self.tokenize(question)
        response_concepts = self.tokenize(response)

        if not expected_concepts:

            return {
                "judge_name": "Completeness Judge",
                "score": None,
                "passed": None,
                "status": "insufficient_evidence",
                "explanation": (
                    "No meaningful concepts could be extracted "
                    "from the question."
                ),
                "missing_concepts": [],
                "covered_concepts": [],
                "missing_concept_reasons": {},
                "expected_aspects": [],
                "covered_aspects": [],
                "missing_aspects": [],
                "aspect_reasons": {},
                "aspect_score": None,
                "score_basis": None,
            }

        response_sentences = [
            sentence.strip()
            for sentence in re.split(
                r"(?<=[.!?])\s+",
                response
            )
            if sentence.strip()
        ]

        # Concept-level evaluation

        covered_concepts = set()
        missing_concepts = set()

        for concept in expected_concepts:

            lexical_match = concept in response_concepts

            semantic_score = self.calculate_semantic_similarity(
                concept,
                response_sentences,
            )

            semantic_match = (
                semantic_score is not None
                and semantic_score >= self.semantic_threshold
            )

            if lexical_match or semantic_match:
                covered_concepts.add(concept)
            else:
                missing_concepts.add(concept)

        concept_score = round(
            len(covered_concepts) / len(expected_concepts) * 100,
            2
        )

        missing_concept_reasons = (
            self.generate_missing_concept_reasons(
                missing_concepts
            )
        )

        # Question-aspect evaluation

        expected_aspects = self.extract_question_aspects(question)

        covered_aspects = []
        missing_aspects = []

        for aspect in expected_aspects:

            if self.evaluate_aspect(
                aspect,
                response,
                response_sentences,
            ):
                covered_aspects.append(aspect)

            else:
                missing_aspects.append(aspect)

        aspect_reasons = {
            aspect: (
                f"The response does not adequately address "
                f"the question aspect: '{aspect}'."
            )
            for aspect in missing_aspects
        }

        aspect_score = (
            round(
                len(covered_aspects) / len(expected_aspects) * 100,
                2
            )
            if expected_aspects
            else None
        )

        # Use aspect score when multiple question aspects are detected.
        # Otherwise, preserve the original concept-level scoring.

        if len(expected_aspects) > 1:
            score = aspect_score
            score_basis = "question_aspect_matching"

        else:
            score = concept_score
            score_basis = "concept_matching"

        if self.embedding_model is not None:
            scoring_method = (
                "lexical and concept-level semantic matching"
            )

        else:
            scoring_method = "lexical matching only"

        concept_word = (
            "concept" if len(missing_concepts) == 1 else "concepts"
        )

        missing_verb = (
            "was" if len(missing_concepts) == 1 else "were"
        )

        return {
            "judge_name": "Completeness Judge",
            "score": score,
            "passed": score >= self.completeness_threshold,
            "status": "evaluated",
            "explanation": (
                f"Completeness was estimated using {scoring_method}. "
                f"{len(covered_concepts)} of "
                f"{len(expected_concepts)} expected concepts "
                f"were identified as covered. "
                f"{len(missing_concepts)} {concept_word} "
                f"{missing_verb} identified as missing. "
                f"{len(covered_aspects)} of "
                f"{len(expected_aspects)} question aspects "
                f"were identified as covered. "
                f"The final score uses {score_basis}. "
                "Concept and aspect matching do not prove that "
                "every part was adequately explained."
            ),
            "missing_concepts": sorted(missing_concepts),
            "covered_concepts": sorted(covered_concepts),
            "missing_concept_reasons": missing_concept_reasons,
            "expected_aspects": expected_aspects,
            "covered_aspects": covered_aspects,
            "missing_aspects": missing_aspects,
            "aspect_reasons": aspect_reasons,
            "aspect_score": aspect_score,
            "score_basis": score_basis,
        }
