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
    layout="centered"
)

COLORS = {"Positive": "#2e8b66", "Neutral": "#8a8f98", "Negative": "#c4524a"}

st.markdown("""
<style>
.block-container {max-width: 880px; padding: 4rem 1.25rem 5rem !important;}
h1 {font-size: 1.75rem !important; font-weight: 600 !important; letter-spacing: -.02em;}
h3 {font-size: 1.2rem !important; font-weight: 600 !important;}
textarea {direction: rtl; text-align: right; font-size: 1.1rem !important; line-height: 1.8 !important;}
.score {margin: .75rem 0;}
.score-head {display: flex; justify-content: space-between; margin-bottom: .35rem; font-size: .9rem; font-variant-numeric: tabular-nums;}
.track {height: 6px; border-radius: 3px; background: #242424;}
.fill {height: 6px; border-radius: 3px;}
</style>
""", unsafe_allow_html=True)

st.title("Darija Sentiment Analysis")
st.caption("Classify Moroccan Darija comments as positive, neutral or negative.")


def show_bars(rows):
    """rows: list of (label, percentage, value shown on the right)"""

    html = "".join(
        f'<div class="score"><div class="score-head"><span>{label}</span>'
        f'<span>{text}</span></div><div class="track"><div class="fill" '
        f'style="width:{percent:.2f}%;background:{COLORS[label]}"></div></div></div>'
        for label, percent, text in rows
    )
    st.markdown(html, unsafe_allow_html=True)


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
    has_letters = text.str.contains("[A-Za-z\u0621-\u064A]", regex=True)

    return has_question_marks & ~has_letters


# ==========================================
# 5. APPLICATION TABS
# ==========================================

tab1, tab2 = st.tabs([
    "Single comment",
    "CSV file"
])


# ==========================================
# 6. SINGLE COMMENT ANALYSIS
# ==========================================

with tab1:

    message = st.text_area(
        "Comment",
        placeholder="مثلاً: التمن طالع بزاف اصحبي",
        height=120
    )

    if st.button("Analyze", type="primary", key="analyze_single"):

        if not MODEL_LOADED:
            st.error("The model is not available.")

        elif not message.strip():
            st.warning("Please enter a comment.")

        else:

            with st.spinner("Analyzing..."):
                result = predict_single(message)

            sentiment = result["sentiment"]

            with st.container(border=True):

                st.caption("Predicted sentiment")
                st.markdown(
                    f'<h3 style="color:{COLORS[sentiment]};padding-top:0">{sentiment}</h3>',
                    unsafe_allow_html=True
                )

                show_bars([
                    (name, result[name.lower()], f'{result[name.lower()]:.1f}%')
                    for name in COLORS
                ])


# ==========================================
# 7. BULK CSV ANALYSIS
# ==========================================

with tab2:

    uploaded_file = st.file_uploader(
        "CSV file with one comment per row",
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

                st.caption(f"{len(df):,} rows loaded ({detected_encoding})")

                with st.expander("Preview first 10 rows"):
                    st.dataframe(df.head(10), use_container_width=True)

                comment_column = st.selectbox(
                    "Comment column",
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
                    "Analyze all comments",
                    type="primary",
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

                        progress_bar.empty()
                        status_text.empty()

                # ==========================================
                # 8. DISPLAY ANALYSIS RESULTS
                # ==========================================

                if (
                    "analysis_results" in st.session_state
                    and st.session_state.get("analysis_column") == comment_column
                ):

                    final_df = st.session_state["analysis_results"]

                    sentiment_counts = (
                        final_df["Predicted Sentiment"]
                        .value_counts()
                    )

                    counts = {
                        name: int(sentiment_counts.get(name, 0))
                        for name in COLORS
                    }
                    empty = int(sentiment_counts.get("Empty", 0))
                    classified = sum(counts.values())

                    st.divider()
                    st.subheader("Results")

                    columns = st.columns(4, border=True)
                    columns[0].metric("Total", len(final_df))

                    for column, (name, count) in zip(columns[1:], counts.items()):
                        column.metric(name, count)

                    if empty > 0:
                        st.caption(f"{empty} empty comments were skipped.")

                    if classified > 0:

                        chart_df = pd.DataFrame({
                            "Sentiment": list(counts.keys()),
                            "Count": list(counts.values())
                        })
                        chart_df["Percentage"] = (
                            chart_df["Count"] / classified * 100
                        ).round(1)

                        color = {
                            "field": "Sentiment",
                            "type": "nominal",
                            "scale": {
                                "domain": list(COLORS.keys()),
                                "range": list(COLORS.values())
                            },
                            "legend": {"orient": "bottom", "title": None}
                        }
                        tooltip = [
                            {"field": "Sentiment", "type": "nominal"},
                            {"field": "Count", "type": "quantitative"},
                            {"field": "Percentage", "type": "quantitative"}
                        ]

                        def bar_spec(field, title):
                            return {
                                "height": 260,
                                "mark": {"type": "bar", "cornerRadiusEnd": 4},
                                "encoding": {
                                    "x": {
                                        "field": "Sentiment",
                                        "type": "nominal",
                                        "sort": list(COLORS.keys()),
                                        "axis": {"labelAngle": 0, "title": None}
                                    },
                                    "y": {
                                        "field": field,
                                        "type": "quantitative",
                                        "title": title,
                                        "axis": {"tickMinStep": 1}
                                    },
                                    "color": {**color, "legend": None},
                                    "tooltip": tooltip
                                }
                            }

                        left, right = st.columns(2)

                        with left:
                            st.markdown("**Comments per sentiment**")
                            st.vega_lite_chart(
                                chart_df,
                                bar_spec("Count", "Comments"),
                                use_container_width=True
                            )

                        with right:
                            st.markdown("**Share of comments**")
                            st.vega_lite_chart(
                                chart_df,
                                {
                                    "height": 260,
                                    "mark": {"type": "arc", "innerRadius": 60},
                                    "encoding": {
                                        "theta": {
                                            "field": "Count",
                                            "type": "quantitative"
                                        },
                                        "color": color,
                                        "tooltip": tooltip
                                    }
                                },
                                use_container_width=True
                            )

                        st.markdown("**Sentiment percentages**")
                        st.vega_lite_chart(
                            chart_df,
                            bar_spec("Percentage", "Percent"),
                            use_container_width=True
                        )

                    st.markdown("**All comments**")

                    percent_format = st.column_config.NumberColumn(format="%.1f")

                    st.dataframe(
                        final_df,
                        use_container_width=True,
                        hide_index=True,
                        height="auto",
                        column_config={
                            f"{name} Confidence (%)": percent_format
                            for name in COLORS
                        }
                    )

                    st.download_button(
                        label="Download results (CSV)",
                        data=final_df.to_csv(index=False).encode("utf-8-sig"),
                        file_name="darija_sentiment_results.csv",
                        mime="text/csv"
                    )

        except Exception as e:

            st.error(f"Error processing CSV: {e}")


# ==========================================
# 11. FOOTER
# ==========================================

st.caption(
    "Fine-tuned MARBERT model. Predictions can be wrong."
)