
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Optional

from backend.models.submission import SubmissionRequest
from backend.services.evaluation_orchestrator import EvaluationOrchestrator
from backend.services.evaluation_history import EvaluationHistory
from backend.services.report_generator import EvaluationReportGenerator
from rag.retrieval.retrieval_engine import RetrievalEngine


app = FastAPI(
    title="AI Response Validation System",
    description=(
        "An AI-powered system for evaluating response quality "
        "and detecting hallucinations."
    ),
    version="1.0.0",
)


# Initialize RAG retrieval engine once at startup.

retrieval_engine = RetrievalEngine(
    storage_path="rag/vector_store/squad_train",
    top_k=5,
)

orchestrator = EvaluationOrchestrator(
    retrieval_engine=retrieval_engine
)

history_store = EvaluationHistory()
report_generator = EvaluationReportGenerator()


class BatchEvaluationRecord(BaseModel):
    csv_row: int
    question: Optional[str] = None
    ai_response: Optional[str] = None
    reference_answer: Optional[str] = None
    source_document: Optional[str] = None
    verdict: Optional[str] = None
    overall_score: Optional[float] = Field(
        default=None, ge=0, le=100
    )
    relevance_score: Optional[float] = Field(
        default=None, ge=0, le=100
    )
    accuracy_score: Optional[float] = Field(
        default=None, ge=0, le=100
    )
    faithfulness_score: Optional[float] = Field(
        default=None, ge=0, le=100
    )
    completeness_score: Optional[float] = Field(
        default=None, ge=0, le=100
    )
    status: str
    error: Optional[str] = None
    evaluation_json: Optional[dict] = None


class BatchHistoryRequest(BaseModel):
    filename: str = Field(min_length=1)
    results: list[BatchEvaluationRecord]


@app.get("/")
def root():
    return {
        "message": "AI Response Validation System API is running!",
        "status": "success",
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/api/v1/submissions")
def create_submission(submission: SubmissionRequest):
    try:
        evaluation_result = orchestrator.evaluate(submission)

        return {
            "message": "Evaluation completed successfully!",
            "result": evaluation_result.model_dump(),
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Evaluation failed: {str(error)}",
        )


@app.post("/api/v1/batches")
def save_batch(batch: BatchHistoryRequest):
    try:
        results = [
            record.model_dump()
            for record in batch.results
        ]

        batch_id = history_store.save_batch(
            filename=batch.filename,
            results=results,
        )

        return {
            "message": "Batch history saved successfully.",
            "batch_id": batch_id,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not save batch history: {str(error)}",
        )


@app.get("/api/v1/batches")
def get_batch_history():
    try:
        return {
            "batches": history_store.get_batches()
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve batch history: {str(error)}",
        )


@app.get("/api/v1/batches/{batch_id}")
def get_batch_details(batch_id: int):
    try:
        batch = history_store.get_batch(batch_id)

        if batch is None:
            raise HTTPException(
                status_code=404,
                detail="Batch not found.",
            )

        return batch

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve batch: {str(error)}",
        )


@app.get("/api/v1/batches/{batch_id}/report")
def download_batch_report(batch_id: int):
    try:
        batch = history_store.get_batch(batch_id)

        if batch is None:
            raise HTTPException(
                status_code=404,
                detail="Batch not found.",
            )

        report_path = report_generator.generate_report(batch)

        return FileResponse(
            path=report_path,
            media_type="application/pdf",
            filename=f"batch_{batch_id}_report.pdf",
        )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not generate PDF report: {str(error)}",
        )
