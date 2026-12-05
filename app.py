import streamlit as st
import pandas as pd
import torch

from transformers import AutoTokenizer, AutoModelForSequenceClassification


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Darija Sentiment Analysis",
    page_icon="🇲🇦",
    layout="wide"
)

st.title("🇲🇦 Moroccan Darija Sentiment Analysis")

st.write(
    "Analyze Moroccan Darija comments using a fine-tuned MARBERT model."
)

st.divider()


# ==========================================
# 2. MODEL CONFIGURATION
# ==========================================

# For online deployment, replace this with your Hugging Face model repository,
# for example: "your-username/moroccan-marbert-sentiment"
MODEL_PATH = "Abdelaliitt/moroccan-marbert-sentiment"

LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


try:
    tokenizer, model = load_model()
    MODEL_LOADED = True

except Exception as e:
    MODEL_LOADED = False
    st.error(f"Error loading model: {e}")


# ==========================================
# 3. SENTIMENT PREDICTION
# ==========================================

def predict_batch(comments):

    inputs = tokenizer(
        comments,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)

    results = []

    for probs in probabilities:

        predicted_class = torch.argmax(probs).item()

        results.append({
            "sentiment": LABELS[predicted_class],
            "negative": probs[0].item() * 100,
            "neutral": probs[1].item() * 100,
            "positive": probs[2].item() * 100
        })

    return results


def predict_single(message):
    return predict_batch([message])[0]


# ==========================================
# 4. CSV READING WITH ARABIC ENCODING
# ==========================================

def read_csv_file(uploaded_file):

    # "utf-16" covers Excel's "Unicode Text" export (tab separated)
    encodings = [
        ("utf-8-sig", ","),
        ("cp1256", ",")
    ]

    uploaded_file.seek(0)
    start_bytes = uploaded_file.read(2)

    if start_bytes in (b"\xff\xfe", b"\xfe\xff"):
        encodings = [("utf-16", "\t")]

    for encoding, separator in encodings:

        try:
            uploaded_file.seek(0)

            df = pd.read_csv(
                uploaded_file,
                encoding=encoding,
                sep=separator
            )

            return df, encoding

        except UnicodeDecodeError:
            continue

    raise ValueError(
        "Could not read the CSV encoding. "
        "Please save your CSV as UTF-8 and upload it again."
    )


def find_damaged_comments(series):
    """Comments where the letters were replaced by '?' before the upload."""

    text = series.fillna("").astype(str)

    has_question_marks = text.str.contains(r"\?{3,}", regex=True)
    has_letters = text.str.contains(r"[A-Za-z\u0621-\u064A]", regex=True)

    return has_question_marks & ~has_letters


# ==========================================
# 5. APPLICATION TABS
# ==========================================

tab1, tab2 = st.tabs([
    "💬 Single Comment",
    "📂 Bulk CSV Analysis"
])


# ==========================================
# 6. SINGLE COMMENT ANALYSIS
# ==========================================

with tab1:

    st.subheader("Analyze a Darija Comment")

    message = st.text_area(
        "Enter your comment:",
        placeholder="مثلاً: التمن طالع بزاف اصحبي",
        height=120
    )

    if st.button(
        "Analyze Sentiment",
        use_container_width=True
    ):

        if not MODEL_LOADED:
            st.error("The model is not available.")

        elif not message.strip():
            st.warning("Please enter a comment.")

        else:

            with st.spinner("Analyzing your comment..."):

                result = predict_single(message)

            sentiment = result["sentiment"]

            st.subheader("Prediction Result")

            if sentiment == "Positive":
                st.success(f"Sentiment: {sentiment}")

            elif sentiment == "Negative":
                st.error(f"Sentiment: {sentiment}")

            else:
                st.info(f"Sentiment: {sentiment}")

            st.subheader("Confidence Scores")

            col1, col2, col3 = st.columns(3)

            col1.metric("Negative", f'{result["negative"]:.2f}%')
            col2.metric("Neutral", f'{result["neutral"]:.2f}%')
            col3.metric("Positive", f'{result["positive"]:.2f}%')


# ==========================================
# 7. BULK CSV ANALYSIS
# ==========================================

with tab2:

    st.subheader("Analyze Multiple Darija Comments")

    uploaded_file = st.file_uploader(
        "Upload your CSV file",
        type=["csv"],
        key="csv_uploader"
    )

    if uploaded_file is not None:

        try:

            df, detected_encoding = read_csv_file(uploaded_file)

            if df.empty:
                st.warning("Your CSV file is empty.")

            else:

                # Reset previous results if the file content changes
                file_signature = hash(uploaded_file.getvalue())

                if st.session_state.get("file_signature") != file_signature:

                    st.session_state["file_signature"] = file_signature
                    st.session_state.pop("analysis_results", None)
                    st.session_state.pop("analysis_column", None)

                st.success(
                    f"CSV loaded successfully. Encoding: {detected_encoding}"
                )

                st.write("### Dataset Preview")

                st.dataframe(
                    df.head(10),
                    use_container_width=True
                )

                comment_column = st.selectbox(
                    "Select the column containing Darija comments:",
                    df.columns
                )

                damaged_count = int(
                    find_damaged_comments(df[comment_column]).sum()
                )

                if damaged_count > 0:
                    st.error(
                        f"{damaged_count} comments contain '?' instead of text. "
                        "Export your original data again as CSV UTF-8, "
                        "then upload the new file."
                    )

                if st.button(
                    "Analyze All Comments",
                    use_container_width=True,
                    disabled=damaged_count > 0
                ):

                    if not MODEL_LOADED:

                        st.error("The model is not available.")

                    else:

                        comments = (
                            df[comment_column]
                            .fillna("")
                            .astype(str)
                            .tolist()
                        )

                        results = []

                        batch_size = 32
                        total = len(comments)

                        progress_bar = st.progress(0)
                        status_text = st.empty()

                        with st.spinner("Analyzing comments..."):

                            for start in range(0, total, batch_size):

                                batch = comments[start:start + batch_size]

                                valid_indices = [
                                    i for i, comment in enumerate(batch)
                                    if comment.strip()
                                ]

                                batch_results = [
                                    {
                                        "sentiment": "Empty",
                                        "negative": 0.0,
                                        "neutral": 0.0,
                                        "positive": 0.0
                                    }
                                    for _ in batch
                                ]

                                if valid_indices:

                                    predictions = predict_batch(
                                        [batch[i] for i in valid_indices]
                                    )

                                    for j, original_index in enumerate(valid_indices):
                                        batch_results[original_index] = predictions[j]

                                results.extend(batch_results)

                                completed = min(start + batch_size, total)

                                progress_bar.progress(completed / total)

                                status_text.text(
                                    f"Analyzed {completed} / {total} comments"
                                )

                        # Add predictions to original dataset
                        results_df = pd.DataFrame(results, index=df.index)

                        final_df = df.copy()

                        final_df["Predicted Sentiment"] = results_df["sentiment"]
                        final_df["Negative Confidence (%)"] = results_df["negative"]
                        final_df["Neutral Confidence (%)"] = results_df["neutral"]
                        final_df["Positive Confidence (%)"] = results_df["positive"]

                        # Save results in session state
                        st.session_state["analysis_results"] = final_df
                        st.session_state["analysis_column"] = comment_column

                        st.success("Analysis completed successfully!")

                # ==========================================
                # 8. DISPLAY ANALYSIS RESULTS
                # ==========================================

                if (
                    "analysis_results" in st.session_state
                    and st.session_state.get("analysis_column") == comment_column
                ):

                    final_df = st.session_state["analysis_results"]

                    st.divider()

                    st.header("📊 Analysis Results")

                    st.dataframe(
                        final_df,
                        use_container_width=True,
                        height=400
                    )

                    sentiment_counts = (
                        final_df["Predicted Sentiment"]
                        .value_counts()
                    )

                    positive = int(sentiment_counts.get("Positive", 0))
                    negative = int(sentiment_counts.get("Negative", 0))
                    neutral = int(sentiment_counts.get("Neutral", 0))
                    empty = int(sentiment_counts.get("Empty", 0))

                    total_comments = len(final_df)
                    classified = positive + negative + neutral

                    st.subheader("Sentiment Statistics")

                    col1, col2, col3, col4 = st.columns(4)

                    col1.metric("Total Comments", total_comments)
                    col2.metric("Positive", positive)
                    col3.metric("Negative", negative)
                    col4.metric("Neutral", neutral)

                    if empty > 0:
                        st.info(f"{empty} empty comments were skipped.")

                    # Chart data (exclude empty comments)
                    chart_df = pd.DataFrame({
                        "Sentiment": ["Positive", "Negative", "Neutral"],
                        "Count": [positive, negative, neutral]
                    })

                    st.divider()

                    # ==========================================
                    # 9. GRAPHS
                    # ==========================================

                    st.subheader("📈 Sentiment Distribution")

                    col1, col2 = st.columns(2)

                    with col1:

                        st.write("**Bar Chart**")

                        st.bar_chart(
                            chart_df.set_index("Sentiment"),
                            y="Count"
                        )

                    with col2:

                        st.write("**Pie Chart**")

                        st.vega_lite_chart(
                            chart_df,
                            {
                                "mark": {"type": "arc", "innerRadius": 0},
                                "encoding": {
                                    "theta": {
                                        "field": "Count",
                                        "type": "quantitative"
                                    },
                                    "color": {
                                        "field": "Sentiment",
                                        "type": "nominal"
                                    },
                                    "tooltip": [
                                        {"field": "Sentiment", "type": "nominal"},
                                        {"field": "Count", "type": "quantitative"}
                                    ]
                                }
                            },
                            use_container_width=True
                        )

                    if classified > 0:

                        st.subheader("Sentiment Percentages")

                        percentage_df = pd.DataFrame({
                            "Sentiment": ["Positive", "Negative", "Neutral"],
                            "Percentage": [
                                positive / classified * 100,
                                negative / classified * 100,
                                neutral / classified * 100
                            ]
                        })

                        st.bar_chart(
                            percentage_df.set_index("Sentiment"),
                            y="Percentage"
                        )

                    # ==========================================
                    # 10. DOWNLOAD RESULTS
                    # ==========================================

                    st.divider()

                    st.subheader("📥 Download Results")

                    csv_output = final_df.to_csv(
                        index=False
                    ).encode("utf-8-sig")

                    st.download_button(
                        label="Download Results CSV",
                        data=csv_output,
                        file_name="darija_sentiment_results.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

        except Exception as e:

            st.error(f"Error processing CSV: {e}")


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "Powered by MARBERT | Moroccan Darija Sentiment Analysis"
)