# app.py
import streamlit as st
import pandas as pd
import os
from io import StringIO, BytesIO
from sentiment_analysis_framework import FeedbackAnalyzer, AnalysisConfig

st.set_page_config(page_title="Enterprise Feedback Analyzer", layout="wide")

st.title("🧠 Enterprise Feedback Analyzer")
st.markdown("""
Upload your feedback form (CSV/XLSX/TXT) and get automated **sentiment, emotion, topic**, and **executive insights** — instantly.
""")

# File upload
uploaded_file = st.file_uploader("📤 Upload your feedback file", type=["csv", "xlsx", "xls", "txt"])

# Initialize session states
if "analyzer" not in st.session_state:
    st.session_state.analyzer = None
if "report" not in st.session_state:
    st.session_state.report = None

if uploaded_file:
    st.success(f"✅ File uploaded: {uploaded_file.name}")
    
    # Let user choose feedback column if file loaded
    df_preview = None
    try:
        if uploaded_file.name.endswith(".csv") or uploaded_file.name.endswith(".txt"):
            df_preview = pd.read_csv(uploaded_file)
        else:
            df_preview = pd.read_excel(uploaded_file)
        st.dataframe(df_preview.head(5))
    except Exception as e:
        st.error(f"Failed to read file: {e}")
    
    string_cols = df_preview.select_dtypes(include="object").columns.tolist() if df_preview is not None else []
    selected_col = st.selectbox("🧩 Select Feedback Column", string_cols, index=0 if string_cols else None)
    
    st.subheader("⚙️ Analysis Options")
    c1, c2, c3, c4 = st.columns(4)
    sentiment = c1.checkbox("Sentiment Analysis", True)
    emotion = c2.checkbox("Emotion Detection", True)
    topic = c3.checkbox("Topic Modeling", True)
    reasoning = c4.checkbox("Fallback Reasoning", True)
    
    if st.button("🚀 Run Full Analysis"):
        with st.spinner("Running analysis... please wait ⏳"):
            try:
                config = AnalysisConfig()
                analyzer = FeedbackAnalyzer(config=config)
                analyzer.df = df_preview.rename(columns={selected_col: "Original_Feedback"})
                
                analyzer.preprocess_data()
                if sentiment: analyzer.analyze_sentiment()
                if emotion: analyzer.analyze_emotion()
                if topic: analyzer.analyze_topics()
                if reasoning: analyzer.apply_fallback_reasoning()
                
                analyzer.aggregate_results()
                st.session_state.analyzer = analyzer
                st.session_state.report = analyzer.aggregation_metrics
                st.success("✅ Analysis Complete!")
            except Exception as e:
                st.error(f"❌ Error: {e}")

# --- Display results if available ---
if st.session_state.report:
    st.divider()
    st.header("📊 Insights Dashboard")
    
    tab1, tab2, tab3 = st.tabs(["📈 Visuals", "📄 Tabular Insights", "📥 Export"])

    with tab1:
        st.markdown("### Feedback Analysis Visualizations")
        st.session_state.analyzer.generate_visual_reports()
        st.pyplot()  # Render plots inside Streamlit

    with tab2:
        st.markdown("### Executive Summary")
        summary_text = st.session_state.analyzer.generate_insights_and_output(
            output_file="reports/streamlit_analysis.json"
        )
        st.text(summary_text)

    with tab3:
        st.markdown("### Download Reports")
        exported_files = st.session_state.analyzer.export_enriched_data(output_format="both")
        
        for file in exported_files:
            with open(file, "rb") as f:
                btn = st.download_button(
                    label=f"⬇️ Download {os.path.basename(file)}",
                    data=f,
                    file_name=os.path.basename(file),
                    mime="application/octet-stream"
                )
