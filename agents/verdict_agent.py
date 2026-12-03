from backend.models.evaluation import JudgeResult


class VerdictAgent:

    WEIGHTS = {
        "relevance": 0.20,
        "accuracy": 0.30,
        "faithfulness": 0.30,
        "completeness": 0.20,
    }

    PASS_THRESHOLD = 80.0
    NEEDS_IMPROVEMENT_THRESHOLD = 60.0

    def evaluate(self, results: dict[str, JudgeResult]) -> dict:

        available_results = {
            name: result
            for name, result in results.items()
            if name in self.WEIGHTS and result.score is not None
        }

        unavailable = [
            name for name in self.WEIGHTS
            if name not in available_results
        ]

        if not available_results:
            summary = (
                "Evaluation could not produce an overall quality "
                "score because no dimension had sufficient evidence."
            )

            for name in self.WEIGHTS:
                result = results.get(name)
                if result is not None:
                    summary += (
                        f" {name.capitalize()}: {result.explanation}"
                    )

            return {
                "overall_score": 0.0,
                "verdict": "INSUFFICIENT_EVIDENCE",
                "summary": summary,
            }

        available_weight = sum(
            self.WEIGHTS[name]
            for name in available_results
        )

        overall_score = sum(
            result.score * self.WEIGHTS[name]
            for name, result in available_results.items()
        ) / available_weight

        overall_score = round(overall_score, 2)

        if overall_score >= self.PASS_THRESHOLD:
            verdict = "PASS"
        elif overall_score >= self.NEEDS_IMPROVEMENT_THRESHOLD:
            verdict = "NEEDS_IMPROVEMENT"
        else:
            verdict = "FAIL"

        summary_parts = [
            (
                f"Evaluation completed using "
                f"{len(available_results)} of 4 dimensions. "
                f"Overall weighted score: {overall_score}/100. "
                f"Verdict: {verdict}."
            )
        ]

        for name in self.WEIGHTS:
            result = results.get(name)

            if result is None or result.score is None:
                explanation = (
                    result.explanation
                    if result is not None
                    else "No evaluation result was provided."
                )

                summary_parts.append(
                    f"{name.capitalize()}: Insufficient evidence. "
                    f"{explanation}"
                )
                continue

            performance = (
                "passed"
                if result.passed is True
                else "needs improvement"
                if result.passed is False
                else "not classified"
            )

            summary_parts.append(
                f"{name.capitalize()}: "
                f"{result.score}/100 ({performance}). "
                f"{result.explanation}"
            )

        if unavailable:
            summary_parts.append(
                "The overall score was normalized using only "
                "dimensions with available scores. "
                "Unavailable dimensions: "
                + ", ".join(unavailable)
                + "."
            )

        return {
            "overall_score": overall_score,
            "verdict": verdict,
            "summary": " ".join(summary_parts),
        }
