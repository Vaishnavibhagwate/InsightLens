import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import requests
from dotenv import load_dotenv

# ==============================
# LOAD ENVIRONMENT VARIABLES
# ==============================
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# ==============================
# STREAMLIT CONFIG
# ==============================
st.set_page_config(page_title="InsightLens", layout="wide")
st.title("InsightLens – Intelligent Data Insight Platform")

# ==============================
# AI FUNCTION (Single Call)
# ==============================
def generate_executive_summary(context):

    if not OPENROUTER_API_KEY:
        return "OpenRouter API key not found. Please check your .env file."

    try:
        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": "http://localhost:8501",
                "X-Title": "InsightLens"
            },
            json={
                "model": "nvidia/nemotron-3-nano-30b-a3b:free",
                "messages": [
                    {
                        "role": "system",
                        "content": """You are a senior data strategist.
Provide a structured executive summary with:

1. Dataset Understanding
2. Key Patterns
3. Risks or Loss Indicators
4. Opportunities or Gains
5. Data Quality Issues
6. Actionable Recommendations
7. Important Questions to Explore

Keep it concise, structured, and professional.
Maximum 500 words."""
                    },
                    {"role": "user", "content": context}
                ],
                "temperature": 0.3,
                "max_tokens": 2000
            }
        )

        result = response.json()

        if "choices" in result:
            return result["choices"][0]["message"]["content"]
        else:
            return f"OpenRouter Error: {result}"

    except Exception as e:
        return f"System Error: {e}"


# ==============================
# FILE UPLOAD
# ==============================
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:

    df = pd.read_csv(uploaded_file, low_memory=False)
    st.success("Dataset Loaded Successfully")

    # ========================================
    # STEP 1: DATASET OVERVIEW
    # ========================================
    st.header("Step 1: Dataset Overview")

    st.write("Total Rows:", df.shape[0])
    st.write("Total Columns:", df.shape[1])
    st.dataframe(df.head())

    # ========================================
    # STEP 2: COLUMN CLASSIFICATION
    # ========================================
    st.header("Step 2: Column Classification")

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(include="object").columns.tolist()

    st.write("Numeric Columns:", numeric_cols)
    st.write("Categorical Columns:", categorical_cols)

    # ========================================
    # STEP 3: NUMERICAL ANALYSIS
    # ========================================
    if numeric_cols:
        st.header("Step 3: Numerical Summary")

        stats = df[numeric_cols].describe()
        st.dataframe(stats)

        fig, ax = plt.subplots()
        sns.heatmap(df[numeric_cols].corr(), cmap="coolwarm", annot=False, ax=ax)
        st.pyplot(fig)

    # ========================================
    # STEP 4: CATEGORICAL ANALYSIS
    # ========================================
    if categorical_cols:
        st.header("Step 4: Top Categorical Distributions")

        for col in categorical_cols[:3]:
            st.subheader(col)
            st.write(df[col].value_counts().head(5))

    # ========================================
    # STEP 5: MISSING VALUES
    # ========================================
    st.header("Step 5: Missing Data Analysis")

    missing = df.isnull().sum()
    st.dataframe(missing)

    # ========================================
    # OPTIMIZED CONTEXT FOR AI (LIGHTWEIGHT)
    # ========================================

    top_correlations = {}

    if numeric_cols:
        corr_matrix = df[numeric_cols].corr().unstack()
        corr_matrix = corr_matrix[corr_matrix < 0.99]
        top_correlations = corr_matrix.sort_values(ascending=False).head(5).to_dict()

    top_categories = {}
    if categorical_cols:
        for col in categorical_cols[:3]:
            top_categories[col] = df[col].value_counts().head(3).to_dict()

    context = f"""
Dataset Information:
Rows: {df.shape[0]}
Columns: {df.shape[1]}

Numeric Columns:
{numeric_cols}

Categorical Columns:
{categorical_cols}

Numeric Means:
{df[numeric_cols].mean().round(2).to_dict() if numeric_cols else "N/A"}

Top Correlations:
{top_correlations if numeric_cols else "N/A"}

Top Categories:
{top_categories if categorical_cols else "N/A"}

Missing Values:
{missing.to_dict()}
"""

    # ========================================
    # SINGLE AI EXECUTIVE SUMMARY
    # ========================================

    st.header("AI Executive Strategic Summary")

    with st.spinner("Generating structured AI insights..."):
        ai_summary = generate_executive_summary(context)
        st.write(ai_summary)