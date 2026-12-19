import csv
import io

import requests
import streamlit as st
from dashboard import show_evaluation_dashboard
API_URL = "http://127.0.0.1:8000/api/v1/submissions"
BATCH_HISTORY_URL = "http://127.0.0.1:8000/api/v1/batches"
st.set_page_config(

    page_title="AI Response Validation System",

    page_icon="🔍",

    layout="wide",

)

st.title("🔍 AI Response Validation System")

st.markdown(

    """

    Evaluate AI-generated responses for:

    - Relevance

    - Accuracy

    - Faithfulness and hallucination detection

    - Completeness

    """

)

st.info(

    "Enter a question and its AI-generated response. "

    "Reference answers and source documents are optional."

)

# --------------------------------------------------

# Helper: Display hallucination claim details

# --------------------------------------------------

def display_claim_details(judge):

    claims = judge.get("claims", [])

    if not claims:

        st.info("No claim-level evidence is available.")

        return

    st.markdown("#### Claim-Level Hallucination Analysis")

    for index, claim_data in enumerate(claims, start=1):

        classification = claim_data.get(

            "classification",

            "unknown",

        )

        claim_text = claim_data.get("claim", "No claim text")

        with st.expander(

            f"Claim {index}: {classification.replace('_', ' ').title()}"

        ):

            st.write("**Claim:**")

            st.write(claim_text)

            st.write(

                "**Support score:** "

                f"{claim_data.get('support_score', 'N/A')}"

            )

            matched_evidence = claim_data.get("matched_evidence")

            if matched_evidence:

                st.write("**Matched source evidence:**")

                st.write(matched_evidence)

            matched_terms = claim_data.get(

                "matched_evidence_terms",

                [],

            )

            if matched_terms:

                st.write("**Matched evidence terms:**")

                st.write(", ".join(matched_terms))

            unsupported_entities = claim_data.get(

                "unsupported_named_entities",

                [],

            )

            if unsupported_entities:

                st.warning("Unsupported named entities:")

                st.write(unsupported_entities)

            unsupported_numbers = claim_data.get(

                "unsupported_numeric_details",

                [],

            )

            if unsupported_numbers:

                st.warning("Unsupported numeric details:")

                st.write(unsupported_numbers)

            if classification == "contradictory":

                st.error("This claim was classified as contradictory.")

            elif classification == "potentially_unsupported":

                st.warning(

                    "The available source does not sufficiently support "

                    "this claim."

                )

            elif classification == "supported":

                st.success("This claim was classified as supported.")

# --------------------------------------------------

# Helper: Display completeness details

# --------------------------------------------------

def display_completeness_details(judge):

    expected_aspects = judge.get("expected_aspects", [])

    covered_aspects = judge.get("covered_aspects", [])

    missing_aspects = judge.get("missing_aspects", [])

    aspect_reasons = judge.get("aspect_reasons", {})

    aspect_score = judge.get("aspect_score")

    missing_reasons = judge.get("missing_concept_reasons", {})

    if aspect_score is not None:

        st.write(f"**Aspect-level score:** {aspect_score:.2f}/100")

    score_basis = judge.get("score_basis")

    if score_basis:

        st.caption(f"Score basis: {score_basis}")

    if expected_aspects:

        with st.expander("Expected Question Aspects"):

            st.write(expected_aspects)

    if covered_aspects:

        with st.expander("Covered Question Aspects"):

            st.success("The following aspects were addressed:")

            st.write(covered_aspects)

    if missing_aspects:

        with st.expander("Missing Question Aspects"):

            for aspect in missing_aspects:

                st.warning(aspect)

                reason = aspect_reasons.get(aspect)

                if reason:

                    st.write(reason)

    if missing_reasons:

        with st.expander("Missing Concept Explanations"):

            for concept, reason in missing_reasons.items():

                st.write(f"**{concept}:** {reason}")

# --------------------------------------------------

# 1. Submission Form

# --------------------------------------------------

with st.form("evaluation_form"):

    st.subheader("1. Submission Details")

    question = st.text_area(

        "Original Question *",

        placeholder="Enter the question asked by the user...",

        height=100,

    )

    ai_response = st.text_area(

        "AI-Generated Response *",

        placeholder="Paste the AI-generated answer here...",

        height=200,

    )

    reference_answer = st.text_area(

        "Reference Answer (Optional)",

        placeholder="Enter a trusted reference answer...",

        height=120,

    )

    source_document = st.text_area(

        "Source Document / Supporting Context (Optional)",

        placeholder="Paste the document or trusted context...",

        height=150,

    )

    submitted = st.form_submit_button(

        "Evaluate AI Response",

        type="primary",

        use_container_width=True,

    )

# --------------------------------------------------

# 2. Input Validation and API Request

# --------------------------------------------------

if submitted:

    if not question.strip():

        st.error("Please enter the original question.")

    elif len(question.strip()) < 5:

        st.error("The question must contain at least 5 characters.")

    elif not ai_response.strip():

        st.error("Please enter the AI-generated response.")

    elif len(ai_response.strip()) < 10:

        st.error("The AI response must contain at least 10 characters.")

    else:

        payload = {

            "question": question.strip(),

            "ai_response": ai_response.strip(),

            "reference_answer": reference_answer.strip() or None,

            "source_document": source_document.strip() or None,

        }

        try:

            with st.spinner("Evaluating response... Please wait."):

                response = requests.post(

                    API_URL,

                    json=payload,

                    timeout=60,

                )

            response.raise_for_status()

            data = response.json()

            result = data.get("result", {})

            if not isinstance(result, dict) or not result:

                raise ValueError(

                    "The backend returned an empty or invalid result."

                )

            st.success("Evaluation completed successfully!")

            # --------------------------------------------------

            # 3. Overall Evaluation

            # --------------------------------------------------

            st.divider()

            st.header("2. Evaluation Results")

            overall_score = result.get("overall_score", 0)

            verdict = result.get("verdict", "UNKNOWN")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(

                    "Overall Score",

                    f"{overall_score:.2f}/100",

                )

            with col2:

                st.metric(

                    "Final Verdict",

                    verdict.replace("_", " "),

                )

            if verdict == "PASS":

                st.success("The response passed the evaluation.")

            elif verdict == "NEEDS_IMPROVEMENT":

                st.warning(

                    "The response needs improvement before it can be "

                    "considered satisfactory."

                )

            elif verdict == "FAIL":

                st.error("The response failed the evaluation.")

            elif verdict == "INSUFFICIENT_EVIDENCE":

                st.warning(

                    "Insufficient evidence for a reliable verdict."

                )

            else:

                st.warning("The evaluation returned an unknown verdict.")

            st.subheader("Evaluation Summary")

            st.write(

                result.get(

                    "summary",

                    "No summary available.",

                )

            )

            # --------------------------------------------------

            # 4. Individual Judge Results

            # --------------------------------------------------

            st.divider()

            st.subheader("3. Individual Judge Results")

            judge_details = [

                ("Relevance", "relevance"),

                ("Accuracy", "accuracy"),

                ("Faithfulness / Hallucination", "faithfulness"),

                ("Completeness", "completeness"),

            ]

            columns = st.columns(2)

            for index, (label, key) in enumerate(judge_details):

                judge = result.get(key, {})

                if not isinstance(judge, dict):

                    judge = {}

                score = judge.get("score")

                passed = judge.get("passed")

                status = judge.get("status", "unknown")

                with columns[index % 2]:

                    with st.container(border=True):

                        st.markdown(f"### {label}")

                        if score is not None:

                            st.metric(

                                "Score",

                                f"{score:.2f}/100",

                            )

                        else:

                            st.metric(

                                "Score",

                                "Not available",

                            )

                        if passed is True:

                            st.success("Passed")

                        elif passed is False:

                            st.error("Did not pass")

                        else:

                            st.warning("Not evaluated")

                        st.caption(f"Status: {status}")

                        st.write(

                            judge.get(

                                "explanation",

                                "No explanation available.",

                            )

                        )

                        evidence = judge.get("evidence")

                        if evidence:

                            with st.expander("View Evidence"):

                                st.write(evidence)

                        missing = judge.get("missing_concepts", [])

                        if missing:

                            with st.expander("Missing Concepts"):

                                st.write(missing)

                        covered = judge.get(

                            "covered_concepts",

                            judge.get("matched_concepts", []),

                        )

                        if covered:

                            with st.expander("Covered Concepts"):

                                st.write(covered)

            # --------------------------------------------------

            # 5. Detailed Hallucination Analysis

            # --------------------------------------------------

            faithfulness = result.get("faithfulness", {})

            if isinstance(faithfulness, dict):

                st.divider()

                st.subheader("4. Hallucination Detection Details")

                display_claim_details(faithfulness)

            # --------------------------------------------------

            # 6. Detailed Completeness Analysis

            # --------------------------------------------------

            completeness = result.get("completeness", {})

            if isinstance(completeness, dict):

                st.divider()

                st.subheader("5. Completeness Analysis")

                display_completeness_details(completeness)

            # --------------------------------------------------

            # 7. Complete Evaluation JSON

            # --------------------------------------------------

            st.divider()

            with st.expander("View Complete Evaluation JSON"):

                st.json(result)

        # --------------------------------------------------

        # 8. Exception Handling

        # --------------------------------------------------

        except requests.exceptions.ConnectionError:

            st.error(

                "Could not connect to the backend. "

                "Please start the FastAPI server on port 8000."

            )

        except requests.exceptions.Timeout:

            st.error(

                "The evaluation request timed out. "

                "Please try again."

            )

        except requests.exceptions.HTTPError as error:

            st.error(

                f"Backend returned an HTTP error: {error}"

            )

            try:

                st.json(response.json())

            except ValueError:

                st.write(response.text)

        except requests.exceptions.RequestException as error:

            st.error(f"Request failed: {error}")

        except (ValueError, TypeError, KeyError) as error:

            st.error(

                f"Could not process the evaluation result: {error}"

            )

# --------------------------------------------------
# 9. Batch Evaluation Module
# --------------------------------------------------

st.divider()
st.header("6. Batch Evaluation (CSV Upload)")
st.write(
    "Upload a CSV file containing multiple questions and AI-generated "
    "responses. Each valid row will be evaluated through the same backend "
    "pipeline used for single-response evaluation."
)

template_buffer = io.StringIO()
template_writer = csv.writer(template_buffer)
template_writer.writerow(
    ["question", "ai_response", "reference_answer", "source_document"]
)
template_writer.writerow(
    [
        "What is machine learning?",
        "Machine learning enables computers to learn patterns from data.",
        "Machine learning is a field of AI that enables systems to learn from data.",
        "",
    ]
)
template_writer.writerow(
    [
        "Who built the Taj Mahal?",
        "The Taj Mahal was commissioned by Mughal Emperor Shah Jahan.",
        "The Taj Mahal was commissioned by Mughal Emperor Shah Jahan.",
        "",
    ]
)

st.download_button(
    "Download CSV Template",
    data=template_buffer.getvalue(),
    file_name="batch_evaluation_template.csv",
    mime="text/csv",
)

uploaded_csv = st.file_uploader(
    "Upload CSV file",
    type=["csv"],
    help=(
        "Required columns: question and ai_response. "
        "Optional columns: reference_answer and source_document."
    ),
    key="batch_csv_uploader",
)

batch_rows = []
batch_parse_error = None

if uploaded_csv is not None:
    try:
        csv_text = uploaded_csv.getvalue().decode("utf-8-sig")
        csv_reader = csv.DictReader(io.StringIO(csv_text))

        if not csv_reader.fieldnames:
            batch_parse_error = "The uploaded CSV is empty or has no header row."
        else:
            normalized_headers = [
                (header or "").strip().lower()
                for header in csv_reader.fieldnames
            ]

            required_headers = {"question", "ai_response"}
            missing_headers = required_headers - set(normalized_headers)

            if missing_headers:
                batch_parse_error = (
                    "Missing required CSV column(s): "
                    + ", ".join(sorted(missing_headers))
                )
            else:
                for row_number, raw_row in enumerate(csv_reader, start=2):
                    normalized_row = {}
                    for original_header, normalized_header in zip(
                        csv_reader.fieldnames,
                        normalized_headers,
                    ):
                        normalized_row[normalized_header] = (
                            raw_row.get(original_header) or ""
                        ).strip()

                    if not any(normalized_row.values()):
                        continue

                    batch_rows.append(
                        {
                            "row_number": row_number,
                            "question": normalized_row.get("question", ""),
                            "ai_response": normalized_row.get("ai_response", ""),
                            "reference_answer": normalized_row.get(
                                "reference_answer", ""
                            ),
                            "source_document": normalized_row.get(
                                "source_document", ""
                            ),
                        }
                    )

                if not batch_rows and not batch_parse_error:
                    batch_parse_error = "The CSV contains no data rows."

    except UnicodeDecodeError:
        batch_parse_error = (
            "Could not read the CSV file. Please save it using UTF-8 encoding."
        )
    except (csv.Error, ValueError) as error:
        batch_parse_error = f"Could not parse the CSV file: {error}"

if batch_parse_error:
    st.error(batch_parse_error)

if uploaded_csv is not None and batch_rows and not batch_parse_error:
    st.success(f"Loaded {len(batch_rows)} data row(s) from the CSV file.")

    with st.expander("Preview uploaded CSV data"):
        st.dataframe(
            [
                {
                    "CSV row": row["row_number"],
                    "Question": row["question"],
                    "AI response": row["ai_response"],
                }
                for row in batch_rows
            ],
            use_container_width=True,
        )

    if st.button(
        "Start Batch Evaluation",
        type="primary",
        use_container_width=True,
        key="start_batch_evaluation",
    ):
        batch_results = []
        progress_bar = st.progress(0)
        progress_text = st.empty()

        for index, row in enumerate(batch_rows, start=1):
            progress_text.write(
                f"Evaluating row {index} of {len(batch_rows)} "
                f"(CSV row {row['row_number']})..."
            )

            result_record = {
                "csv_row": row["row_number"],
                "question": row["question"],
                "ai_response": row["ai_response"],
                "reference_answer": row["reference_answer"],
                "source_document": row["source_document"],
                "verdict": "NOT_EVALUATED",
                "overall_score": None,
                "relevance_score": None,
                "accuracy_score": None,
                "faithfulness_score": None,
                "completeness_score": None,
                "status": "FAILED",
                "error": "",
                "evaluation_json": None,
            }

            question_text = row["question"]
            response_text = row["ai_response"]

            if not question_text:
                result_record["error"] = "Question is empty."
            elif len(question_text) < 5:
                result_record["error"] = (
                    "Question must contain at least 5 characters."
                )
            elif not response_text:
                result_record["error"] = "AI response is empty."
            elif len(response_text) < 10:
                result_record["error"] = (
                    "AI response must contain at least 10 characters."
                )
            else:
                payload = {
                    "question": question_text,
                    "ai_response": response_text,
                    "reference_answer": row["reference_answer"] or None,
                    "source_document": row["source_document"] or None,
                }

                try:
                    api_response = requests.post(
                        API_URL,
                        json=payload,
                        timeout=60,
                    )
                    api_response.raise_for_status()
                    api_data = api_response.json()
                    evaluation = api_data.get("result", {})
                    result_record["evaluation_json"] = evaluation

                    if not isinstance(evaluation, dict) or not evaluation:
                        raise ValueError(
                            "Backend returned an empty or invalid result."
                        )

                    result_record["overall_score"] = evaluation.get(
                        "overall_score"
                    )
                    result_record["verdict"] = evaluation.get(
                        "verdict", "UNKNOWN"
                    )
                    result_record["status"] = "SUCCESS"

                    for dimension in (
                        "relevance",
                        "accuracy",
                        "faithfulness",
                        "completeness",
                    ):
                        judge_result = evaluation.get(dimension, {})
                        if isinstance(judge_result, dict):
                            result_record[f"{dimension}_score"] = (
                                judge_result.get("score")
                            )

                except requests.exceptions.RequestException as error:
                    result_record["error"] = f"API request failed: {error}"
                except (ValueError, TypeError, KeyError) as error:
                    result_record["error"] = (
                        f"Could not process evaluation result: {error}"
                    )

            batch_results.append(result_record)
            progress_bar.progress(index / len(batch_rows))
        # Save completed batch to persistent SQLite history.
        try:
            history_response = requests.post(
                BATCH_HISTORY_URL,
                json={
                    "filename": uploaded_csv.name,
                    "results": batch_results,
                },
                timeout=60,
            )

            history_response.raise_for_status()

            history_data = history_response.json()

            st.session_state["batch_history_id"] = (
                history_data.get("batch_id")
            )

            st.success(
                "Batch results successfully saved to evaluation history."
            )

        except requests.exceptions.RequestException as error:
            st.warning(
                f"Batch evaluation completed, but history could not "
                f"be saved: {error}"
            )
        st.session_state["batch_evaluation_results"] = batch_results
        st.session_state["batch_evaluation_filename"] = uploaded_csv.name
        progress_text.success("Batch evaluation finished.")

if (
    uploaded_csv is not None
    and st.session_state.get("batch_evaluation_filename") == uploaded_csv.name
    and st.session_state.get("batch_evaluation_results") is not None
):
    batch_results = st.session_state["batch_evaluation_results"]

    st.subheader("Batch Evaluation Results")

    successful_results = [
        item for item in batch_results if item["status"] == "SUCCESS"
    ]
    failed_results = [
        item for item in batch_results if item["status"] != "SUCCESS"
    ]

    total_rows = len(batch_results)
    successful_count = len(successful_results)
    failed_count = len(failed_results)

    score_values = [
        float(item["overall_score"])
        for item in successful_results
        if item["overall_score"] is not None
    ]
    average_score = (
        sum(score_values) / len(score_values) if score_values else None
    )

    metric_columns = st.columns(4)
    metric_columns[0].metric("Total Rows", total_rows)
    metric_columns[1].metric("Evaluated", successful_count)
    metric_columns[2].metric("Failed", failed_count)
    metric_columns[3].metric(
        "Average Score",
        f"{average_score:.2f}/100" if average_score is not None else "N/A",
    )

    verdict_counts = {}
    for item in successful_results:
        verdict = item["verdict"]
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1

    st.markdown("#### Verdict Distribution")
    verdict_columns = st.columns(4)
    verdict_order = [
        "PASS",
        "NEEDS_IMPROVEMENT",
        "FAIL",
        "INSUFFICIENT_EVIDENCE",
    ]
    for index, verdict in enumerate(verdict_order):
        verdict_columns[index].metric(
            verdict.replace("_", " ").title(),
            verdict_counts.get(verdict, 0),
        )

    st.markdown("#### Average Dimension Scores")
    dimension_labels = {
        "relevance_score": "Relevance",
        "accuracy_score": "Accuracy",
        "faithfulness_score": "Faithfulness",
        "completeness_score": "Completeness",
    }
    dimension_averages = {}
    for score_key, label in dimension_labels.items():
        values = [
            float(item[score_key])
            for item in successful_results
            if item[score_key] is not None
        ]
        dimension_averages[label] = (
            round(sum(values) / len(values), 2) if values else None
        )

    st.dataframe(
        [
            {
                "Dimension": label,
                "Average Score": (
                    f"{score:.2f}/100" if score is not None else "N/A"
                ),
            }
            for label, score in dimension_averages.items()
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### Individual Row Results")
    display_rows = []
    for item in batch_results:
        display_rows.append(
            {
                "CSV Row": item["csv_row"],
                "Verdict": item["verdict"].replace("_", " "),
                "Overall Score": item["overall_score"],
                "Relevance": item["relevance_score"],
                "Accuracy": item["accuracy_score"],
                "Faithfulness": item["faithfulness_score"],
                "Completeness": item["completeness_score"],
                "Status": item["status"],
                "Error": item["error"],
            }
        )

    st.dataframe(
        display_rows,
        use_container_width=True,
        hide_index=True,
    )

    if failed_results:
        with st.expander(f"View {failed_count} failed row(s)"):
            for item in failed_results:
                st.warning(
                    f"CSV row {item['csv_row']}: {item['error']}"
                )
                st.write(f"Question: {item['question']}")

    export_buffer = io.StringIO()
    export_columns = [
        "csv_row",
        "question",
        "verdict",
        "overall_score",
        "relevance_score",
        "accuracy_score",
        "faithfulness_score",
        "completeness_score",
        "status",
        "error",
    ]
    export_writer = csv.DictWriter(
        export_buffer,
        fieldnames=export_columns,
        extrasaction="ignore",
    )
    export_writer.writeheader()
    export_writer.writerows(batch_results)

    st.download_button(
        "Download Batch Results as CSV",
        data=export_buffer.getvalue(),
        file_name="batch_evaluation_results.csv",
        mime="text/csv",
        use_container_width=True,
    )

# --------------------------------------------------

# 10. Application Footer

# --------------------------------------------------

st.divider()

st.caption(

    "AI Response Validation System | "

    "Development of AI Response Validation System "

    "with Hallucination Detection Assistance"

)
