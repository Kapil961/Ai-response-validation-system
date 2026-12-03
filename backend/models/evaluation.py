from typing import Optional

from pydantic import BaseModel, Field


class ClaimEvaluation(BaseModel):
    claim: str
    support_score: float = Field(ge=0, le=100)
    classification: str
    matched_evidence: Optional[str] = None
    lexical_score: float = Field(default=0.0, ge=0, le=100)
    semantic_score: Optional[float] = None
    unsupported_named_entities: list[str] = Field(default_factory=list)
    unsupported_numeric_details: list[str] = Field(default_factory=list)
    matched_evidence_terms: list[str] = Field(default_factory=list)


class JudgeResult(BaseModel):
    judge_name: str

    score: Optional[float] = Field(default=None, ge=0, le=100)
    passed: Optional[bool] = None
    classification: Optional[str] = None

    explanation: str
    evidence: Optional[str] = None

    matched_concepts: list[str] = Field(default_factory=list)
    missing_concepts: list[str] = Field(default_factory=list)
    covered_concepts: list[str] = Field(default_factory=list)

    missing_concept_reasons: dict[str, str] = Field(default_factory=dict)

    expected_aspects: list[str] = Field(default_factory=list)
    covered_aspects: list[str] = Field(default_factory=list)
    missing_aspects: list[str] = Field(default_factory=list)
    aspect_reasons: dict[str, str] = Field(default_factory=dict)
    aspect_score: Optional[float] = Field(default=None, ge=0, le=100)
    score_basis: Optional[str] = None

    claims: list[ClaimEvaluation] = Field(default_factory=list)

    status: str = "evaluated"


class EvaluationResult(BaseModel):
    submission_id: str
    overall_score: float = Field(ge=0, le=100)

    relevance: JudgeResult
    accuracy: JudgeResult
    faithfulness: JudgeResult
    completeness: JudgeResult

    verdict: str
    summary: str
