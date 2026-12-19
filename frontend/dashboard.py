import requests
import streamlit as st
import pandas as pd


BATCH_HISTORY_URL = "http://127.0.0.1:8000/api/v1/batches"


def get_dashboard_data():
    """Retrieve historical batch evaluations from the backend."""

    try:
        response = requests.get(BATCH_HISTORY_URL, timeout=30)
        response.raise_for_status()

        batches = response.json().get("batches", [])

        successful_batches = [
            batch for batch in batches
            if batch.get("successful_count", 0) > 0
        ]

        return batches, successful_batches

    except requests.exceptions.RequestException as error:
        st.error(f"Could not load evaluation history: {error}")
        return [], []


def show_evaluation_dashboard():
    """Display historical batch evaluation metrics and trends."""

    st.header("📊 Evaluation Scoring Dashboard")

    batches, successful_batches = get_dashboard_data()

    if not batches:
        st.info("No historical batch evaluations found.")
        return

    # Retrieve successful evaluation records.

    evaluations = []

    for batch in successful_batches:
        try:
            response = requests.get(
                f"{BATCH_HISTORY_URL}/{batch['id']}",
                timeout=30,
            )

            response.raise_for_status()

            batch_details = response.json()

            for record in batch_details.get("evaluations", []):
                if record.get("status") == "SUCCESS":
                    evaluations.append(record)

        except requests.exceptions.RequestException as error:
            st.warning(
                f"Could not load batch {batch['id']}: {error}"
            )

    total_batches = len(batches)
    total_evaluations = len(evaluations)

    verdict_counts = {
        "PASS": 0,
        "NEEDS_IMPROVEMENT": 0,
        "FAIL": 0,
        "INSUFFICIENT_EVIDENCE": 0,
    }

    dimension_scores = {
        "Relevance": [],
        "Accuracy": [],
        "Faithfulness": [],
        "Completeness": [],
    }

    flagged_responses = 0

    for record in evaluations:

        verdict = record.get("verdict")

        if verdict in verdict_counts:
            verdict_counts[verdict] += 1

        dimension_scores["Relevance"].append(
            record.get("relevance_score")
        )

        dimension_scores["Accuracy"].append(
            record.get("accuracy_score")
        )

        dimension_scores["Faithfulness"].append(
            record.get("faithfulness_score")
        )

        dimension_scores["Completeness"].append(
            record.get("completeness_score")
        )

        evaluation = record.get("evaluation_json") or {}

        faithfulness = evaluation.get("faithfulness") or {}
        claims = faithfulness.get("claims", [])

        if any(
            claim.get("classification")
            in ["potentially_unsupported", "contradictory"]
            for claim in claims
        ):
            flagged_responses += 1

    # Calculate overall metrics safely.

    scored_records = [
        record for record in evaluations
        if record.get("overall_score") is not None
    ]

    average_score = (
        sum(record["overall_score"] for record in scored_records)
        / len(scored_records)
        if scored_records else None
    )

    pass_rate = (
        verdict_counts["PASS"] / total_evaluations * 100
        if total_evaluations else 0
    )

    flagged_frequency = (
        flagged_responses / total_evaluations * 100
        if total_evaluations else 0
    )

    # Overall performance.

    st.subheader("Overall Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Batches", total_batches)
    col2.metric("Successful Evaluations", total_evaluations)

    col3.metric(
        "Average Score",
        f"{average_score:.2f}/100"
        if average_score is not None else "N/A",
    )

    col4.metric("Pass Rate", f"{pass_rate:.2f}%")

    if not evaluations:
        st.info(
            "No successful evaluations are available yet. "
            "Historical batch records and PDF reports remain available."
        )

    else:

        st.divider()

        # Verdict distribution.

        st.subheader("Verdict Distribution")

        verdict_data = pd.DataFrame({
            "Verdict": list(verdict_counts.keys()),
            "Evaluations": list(verdict_counts.values()),
        })

        st.bar_chart(verdict_data.set_index("Verdict"))

        st.divider()

        # Average dimension scores.

        st.subheader("Average Dimension Scores")

        dimension_averages = {}

        for dimension, scores in dimension_scores.items():

            valid_scores = [
                score for score in scores
                if score is not None
            ]

            dimension_averages[dimension] = (
                sum(valid_scores) / len(valid_scores)
                if valid_scores else 0
            )

        dimension_data = pd.DataFrame({
            "Dimension": list(dimension_averages.keys()),
            "Average Score": list(dimension_averages.values()),
        })

        st.bar_chart(dimension_data.set_index("Dimension"))

        st.divider()

        # Hallucination detection analysis.

        st.subheader("Hallucination Detection Analysis")

        col1, col2 = st.columns(2)

        col1.metric("Judge-Flagged Responses", flagged_responses)

        col2.metric(
            "Judge-Flagged Response Frequency",
            f"{flagged_frequency:.2f}%",
        )

        st.caption(
            "A response is counted when at least one claim is "
            "classified as potentially_unsupported or contradictory. "
            "These are automated flags, not confirmed hallucinations."
        )

        st.divider()

    # Historical trends.

    st.subheader("Quality Trends Across Batches")

    trend_records = []

    for batch in sorted(
        successful_batches,
        key=lambda item: item["created_at"],
    ):

        if batch.get("average_score") is not None:

            trend_records.append({
                "Batch": f"Batch {batch['id']}",
                "Average Score": batch["average_score"],
            })

    if trend_records:

        trend_data = pd.DataFrame(trend_records)

        st.line_chart(trend_data.set_index("Batch"))

    else:
        st.info("Not enough historical data for a trend chart.")

    st.divider()

    # Historical batch records.

    st.subheader("Historical Batch Records")

    history_data = pd.DataFrame(batches)

    display_columns = [
        "id",
        "filename",
        "created_at",
        "successful_count",
        "failed_count",
        "average_score",
        "pass_count",
        "needs_improvement_count",
        "fail_count",
    ]

    st.dataframe(
        history_data[display_columns],
        use_container_width=True,
        hide_index=True,
    )

    # PDF report download.

    st.divider()

    st.subheader("📄 Download Batch Evaluation Report")

    selected_batch = st.selectbox(
        "Select a batch",
        options=batches,
        format_func=lambda batch: (
            f"Batch {batch['id']} - {batch['filename']}"
        ),
        key="pdf_report_batch",
    )

    if st.button("Generate PDF Report", type="primary"):

        try:
            response = requests.get(
                f"{BATCH_HISTORY_URL}/{selected_batch['id']}/report",
                timeout=60,
            )

            response.raise_for_status()

            st.download_button(
                label="⬇️ Download PDF Report",
                data=response.content,
                file_name=f"batch_{selected_batch['id']}_report.pdf",
                mime="application/pdf",
                key=f"download_pdf_{selected_batch['id']}",
            )

            st.success("PDF report generated successfully!")

        except requests.exceptions.RequestException as error:
            st.error(f"Could not generate PDF report: {error}")