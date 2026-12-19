import os
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)


class EvaluationReportGenerator:

    def __init__(self, output_dir="data/reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def safe_text(value):
        if value is None:
            return "N/A"
        return escape(str(value)).replace("\n", "<br/>")

    def generate_report(self, batch):

        batch_id = batch["id"]
        filename = self.output_dir / f"batch_{batch_id}_report.pdf"

        doc = SimpleDocTemplate(
            str(filename),
            pagesize=A4,
            rightMargin=18 * mm,
            leftMargin=18 * mm,
            topMargin=18 * mm,
            bottomMargin=18 * mm,
        )

        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            "ReportTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            fontSize=20,
            spaceAfter=15,
        )

        heading_style = ParagraphStyle(
            "SectionHeading",
            parent=styles["Heading2"],
            fontSize=13,
            spaceBefore=12,
            spaceAfter=8,
        )

        body_style = ParagraphStyle(
            "ReportBody",
            parent=styles["BodyText"],
            fontSize=9,
            leading=13,
            spaceAfter=5,
        )

        small_style = ParagraphStyle(
            "SmallText",
            parent=body_style,
            fontSize=8,
            leading=11,
        )

        story = []

        evaluations = batch.get("evaluations", [])

        successful = [
            item for item in evaluations
            if item.get("status") == "SUCCESS"
        ]

        failed = [
            item for item in evaluations
            if item.get("status") != "SUCCESS"
        ]

        # Title and batch information.

        story.append(
            Paragraph(
                "AI Response Validation System",
                title_style,
            )
        )

        story.append(
            Paragraph(
                "Batch Evaluation Report",
                styles["Heading2"],
            )
        )

        story.append(Spacer(1, 8))

        batch_info = [
            ["Batch ID", self.safe_text(batch_id)],
            ["Source File", self.safe_text(batch.get("filename"))],
            ["Created At", self.safe_text(batch.get("created_at"))],
            ["Total Rows", self.safe_text(batch.get("total_rows"))],
            ["Successful Evaluations", str(len(successful))],
            ["Failed Evaluations", str(len(failed))],
        ]

        info_table = Table(
            batch_info,
            colWidths=[55 * mm, 110 * mm],
        )

        info_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 7),
            ])
        )

        story.append(info_table)
        story.append(Spacer(1, 15))

        # Overall performance.

        story.append(
            Paragraph("1. Overall Performance", heading_style)
        )

        scores = [
            item.get("overall_score")
            for item in successful
            if item.get("overall_score") is not None
        ]

        average_score = (
            sum(scores) / len(scores) if scores else None
        )

        performance_data = [
            ["Metric", "Result"],
            [
                "Average Overall Score",
                (
                    f"{average_score:.2f}/100"
                    if average_score is not None else "N/A"
                ),
            ],
            ["PASS", str(batch.get("pass_count", 0))],
            [
                "NEEDS IMPROVEMENT",
                str(batch.get("needs_improvement_count", 0)),
            ],
            ["FAIL", str(batch.get("fail_count", 0))],
            [
                "INSUFFICIENT EVIDENCE",
                str(batch.get("insufficient_evidence_count", 0)),
            ],
        ]

        performance_table = Table(
            performance_data,
            colWidths=[85 * mm, 80 * mm],
        )

        performance_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263B5A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 7),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ])
        )

        story.append(performance_table)
        story.append(Spacer(1, 15))

        # Dimension score breakdown.

        story.append(
            Paragraph("2. Dimension Score Breakdown", heading_style)
        )

        dimensions = {
            "Relevance": "relevance_score",
            "Accuracy": "accuracy_score",
            "Faithfulness": "faithfulness_score",
            "Completeness": "completeness_score",
        }

        dimension_data = [["Dimension", "Average Score"]]

        for name, key in dimensions.items():

            values = [
                item.get(key)
                for item in successful
                if item.get(key) is not None
            ]

            average = (
                sum(values) / len(values) if values else None
            )

            dimension_data.append([
                name,
                f"{average:.2f}/100" if average is not None else "N/A",
            ])

        dimension_table = Table(
            dimension_data,
            colWidths=[85 * mm, 80 * mm],
        )

        dimension_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263B5A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 7),
            ])
        )

        story.append(dimension_table)
        story.append(Spacer(1, 15))

        # Flagged responses.

        story.append(
            Paragraph("3. Flagged Responses", heading_style)
        )

        flagged_count = 0

        for item in successful:

            evaluation = item.get("evaluation_json") or {}

            faithfulness = evaluation.get("faithfulness") or {}
            claims = faithfulness.get("claims", [])

            flagged_claims = [
                claim for claim in claims
                if claim.get("classification")
                in ["potentially_unsupported", "contradictory"]
            ]

            if not flagged_claims:
                continue

            flagged_count += 1

            story.append(
                Paragraph(
                    f"<b>CSV Row {self.safe_text(item.get('csv_row'))}</b>",
                    body_style,
                )
            )

            for claim in flagged_claims:

                story.append(
                    Paragraph(
                        "<b>Claim:</b> "
                        + self.safe_text(claim.get("claim")),
                        small_style,
                    )
                )

                story.append(
                    Paragraph(
                        "<b>Classification:</b> "
                        + self.safe_text(
                            claim.get("classification")
                        ),
                        small_style,
                    )
                )

                support_score = claim.get("support_score")

                if support_score is not None:
                    story.append(
                        Paragraph(
                            "<b>Support Score:</b> "
                            + self.safe_text(support_score),
                            small_style,
                        )
                    )

                story.append(Spacer(1, 5))

        if flagged_count == 0:
            story.append(
                Paragraph(
                    "No potentially unsupported or contradictory "
                    "claims were flagged in successful evaluations.",
                    body_style,
                )
            )

        story.append(Spacer(1, 12))

        # Improvement recommendations.

        story.append(
            Paragraph("4. Improvement Recommendations", heading_style)
        )

        recommendations = []

        for name, key in dimensions.items():

            values = [
                item.get(key)
                for item in successful
                if item.get(key) is not None
            ]

            if not values:
                continue

            average = sum(values) / len(values)

            if average < 60:
                recommendations.append(
                    f"Improve {name}: the average score is "
                    f"{average:.2f}. Review responses and supporting evidence."
                )

            elif average < 80:
                recommendations.append(
                    f"Strengthen {name}: the average score is "
                    f"{average:.2f}. Focus on improving consistency."
                )

        if flagged_count:
            recommendations.append(
                "Review flagged claims against reliable source documents "
                "before accepting the responses."
            )

        if failed:
            recommendations.append(
                f"Investigate the {len(failed)} failed CSV row(s) "
                "and correct their input or evaluation errors."
            )

        if not recommendations:
            recommendations.append(
                "All available dimension averages are at least 80. "
                "Continue monitoring evaluation quality."
            )

        for recommendation in recommendations:
            story.append(
                Paragraph(
                    "• " + self.safe_text(recommendation),
                    body_style,
                )
            )

        # Disclaimer.

        story.append(Spacer(1, 18))

        story.append(
            Paragraph(
                "<b>Important Note:</b> Evaluation scores are generated "
                "using automated evaluation methods and should be treated "
                "as estimates. A flagged claim is not necessarily a "
                "confirmed hallucination. Human review and reliable "
                "reference sources are recommended.",
                small_style,
            )
        )

        doc.build(story)

        return str(filename)