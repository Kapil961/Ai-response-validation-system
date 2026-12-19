
import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "evaluation_history.db"


class EvaluationHistory:

    def __init__(self, db_path=None):
        self.db_path = Path(db_path or DEFAULT_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_database()

    def get_connection(self):
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize_database(self):
        with self.get_connection() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS evaluation_batches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    total_rows INTEGER NOT NULL,
                    successful_count INTEGER NOT NULL,
                    failed_count INTEGER NOT NULL,
                    average_score REAL,
                    pass_count INTEGER NOT NULL,
                    needs_improvement_count INTEGER NOT NULL,
                    fail_count INTEGER NOT NULL,
                    insufficient_evidence_count INTEGER NOT NULL
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS batch_evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id INTEGER NOT NULL,
                    csv_row INTEGER NOT NULL,
                    question TEXT,
                    ai_response TEXT,
                    reference_answer TEXT,
                    source_document TEXT,
                    verdict TEXT,
                    overall_score REAL,
                    relevance_score REAL,
                    accuracy_score REAL,
                    faithfulness_score REAL,
                    completeness_score REAL,
                    status TEXT NOT NULL,
                    error TEXT,
                    evaluation_json TEXT,
                    FOREIGN KEY (batch_id)
                        REFERENCES evaluation_batches(id)
                        ON DELETE CASCADE
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_batch_evaluations_batch_id
                ON batch_evaluations(batch_id)
            """)

    @staticmethod
    def _count_verdict(results, verdict):
        return sum(
            1 for result in results
            if result.get("status") == "SUCCESS"
            and result.get("verdict") == verdict
        )

    def save_batch(self, filename, results):
        successful = [
            result for result in results
            if result.get("status") == "SUCCESS"
        ]

        scores = [
            result["overall_score"]
            for result in successful
            if result.get("overall_score") is not None
        ]

        average_score = (
            sum(scores) / len(scores) if scores else None
        )

        with self.get_connection() as connection:
            cursor = connection.execute("""
                INSERT INTO evaluation_batches (
                    filename, created_at, total_rows,
                    successful_count, failed_count, average_score,
                    pass_count, needs_improvement_count,
                    fail_count, insufficient_evidence_count
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                filename,
                datetime.now(timezone.utc).isoformat(),
                len(results),
                len(successful),
                len(results) - len(successful),
                average_score,
                self._count_verdict(results, "PASS"),
                self._count_verdict(results, "NEEDS_IMPROVEMENT"),
                self._count_verdict(results, "FAIL"),
                self._count_verdict(
                    results, "INSUFFICIENT_EVIDENCE"
                ),
            ))

            batch_id = cursor.lastrowid

            for result in results:
                connection.execute("""
                    INSERT INTO batch_evaluations (
                        batch_id, csv_row, question, ai_response,
                        reference_answer, source_document, verdict,
                        overall_score, relevance_score, accuracy_score,
                        faithfulness_score, completeness_score,
                        status, error, evaluation_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    batch_id,
                    result.get("csv_row", 0),
                    result.get("question"),
                    result.get("ai_response"),
                    result.get("reference_answer"),
                    result.get("source_document"),
                    result.get("verdict"),
                    result.get("overall_score"),
                    result.get("relevance_score"),
                    result.get("accuracy_score"),
                    result.get("faithfulness_score"),
                    result.get("completeness_score"),
                    result.get("status", "FAILED"),
                    result.get("error"),
                    json.dumps(
                        result.get("evaluation_json"),
                        ensure_ascii=False
                    ),
                ))

        return batch_id

    def get_batches(self):
        with self.get_connection() as connection:
            rows = connection.execute("""
                SELECT *
                FROM evaluation_batches
                ORDER BY created_at DESC
            """).fetchall()

        return [dict(row) for row in rows]

    def get_batch(self, batch_id):
        with self.get_connection() as connection:
            batch = connection.execute("""
                SELECT *
                FROM evaluation_batches
                WHERE id = ?
            """, (batch_id,)).fetchone()

            if batch is None:
                return None

            evaluations = connection.execute("""
                SELECT *
                FROM batch_evaluations
                WHERE batch_id = ?
                ORDER BY csv_row
            """, (batch_id,)).fetchall()

        result = dict(batch)
        result["evaluations"] = []

        for evaluation in evaluations:
            item = dict(evaluation)

            raw_json = item.get("evaluation_json")
            item["evaluation_json"] = (
                json.loads(raw_json) if raw_json else None
            )

            result["evaluations"].append(item)

        return result
