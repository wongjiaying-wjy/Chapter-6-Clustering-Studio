# app.py
# Streamlit Clustering App (General Text Clustering)
# - Input: URL (CSV) or Upload (CSV/Excel) or Upload PDF (for unlabeled clustering)
# - EDA: text length histogram + wordcloud
# - Features: TF-IDF (+ optional length & punctuation)
# - Clustering: Agglomerative Clustering (or KMeans option)
# - Evaluation: Silhouette score (when valid)
# - Visualization: PCA 2D scatter
# - Output: download clustered dataset

import io
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from wordcloud import WordCloud

from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from scipy.sparse import hstack

# Optional PDF support
try:
    import pdfplumber
    PDFPLUMBER_OK = True
except Exception:
    PDFPLUMBER_OK = False


# -----------------------------
# Helpers
# -----------------------------
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [t for t in text.split() if t not in ENGLISH_STOP_WORDS and len(t) > 1]
    return " ".join(tokens)

def safe_len(text: str) -> int:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return len(text)

def punct_count(text: str) -> int:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return sum(1 for ch in text if ch in "!.,;?")

@st.cache_data(show_spinner=False)
def load_csv_from_url(url: str) -> pd.DataFrame:
    return pd.read_csv(url, encoding="latin-1")

@st.cache_data(show_spinner=False)
def load_csv_upload(file) -> pd.DataFrame:
    return pd.read_csv(file, encoding="latin-1")

@st.cache_data(show_spinner=False)
def load_excel_upload(file) -> pd.DataFrame:
    return pd.read_excel(file)

@st.cache_data(show_spinner=False)
def extract_pdf_text(file_bytes: bytes) -> str:
    if not PDFPLUMBER_OK:
        raise RuntimeError("pdfplumber not installed. Run: pip install pdfplumber")
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        pages = [(p.extract_text() or "") for p in pdf.pages]
    return "\n".join(pages)

def pdf_to_rows(text: str, mode: str = "lines", chunk_chars: int = 600) -> pd.DataFrame:
    if mode == "lines":
        rows = [ln.strip() for ln in text.splitlines() if ln and ln.strip()]
    else:
        t = re.sub(r"\s+", " ", text).strip()
        rows = [t[i:i+chunk_chars] for i in range(0, len(t), chunk_chars)] if t else []
    return pd.DataFrame({"text": rows})

def build_features(df: pd.DataFrame, text_col: str, max_features: int, use_extra: bool):
    df = df.copy()
    df["text_raw"] = df[text_col].astype(str)
    df["clean_text"] = df["text_raw"].apply(clean_text)

    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    X_text = vectorizer.fit_transform(df["clean_text"])

    if use_extra:
        df["text_length"] = df["text_raw"].apply(safe_len)
        df["punctuation_count"] = df["text_raw"].apply(punct_count)
        X_add = df[["text_length", "punctuation_count"]].to_numpy()
        X = hstack((X_text, X_add))
    else:
        X = X_text

    return X, vectorizer, df


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="General Text Clustering Studio", layout="wide")
st.title("General Text Clustering Studio")
st.caption("Cluster any text dataset (unlabeled). Input from URL / CSV / Excel / PDF. Visualize with PCA and evaluate with Silhouette score.")

with st.sidebar:
    st.header("1) Data Input")
    input_mode = st.radio("Choose input type", ["Upload CSV/Excel", "URL (CSV)", "Upload PDF"], index=0)

    df = None

    if input_mode == "Upload CSV/Excel":
        up = st.file_uploader("Upload CSV/XLSX", type=["csv", "xlsx"])
        if up is not None:
            df = load_csv_upload(up) if up.name.lower().endswith(".csv") else load_excel_upload(up)

    elif input_mode == "URL (CSV)":
        default_url = "https://raw.githubusercontent.com/mohitgupta-omg/Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv"
        url = st.text_input("Paste CSV URL", value=default_url)
        if url.strip():
            try:
                df = load_csv_from_url(url.strip())
            except Exception as e:
                st.error(f"Cannot load URL: {e}")

    else:
        if not PDFPLUMBER_OK:
            st.warning("PDF option requires pdfplumber. Install with: pip install pdfplumber")
        pdf = st.file_uploader("Upload PDF", type=["pdf"])
        split_mode = st.selectbox("Split PDF into rows by", ["lines", "chunks"])
        chunk_chars = st.slider("Chunk size (chars) if chunks", 200, 2000, 600, step=100)
        if pdf is not None:
            try:
                text = extract_pdf_text(pdf.read())
                df = pdf_to_rows(text, mode=split_mode, chunk_chars=int(chunk_chars))
            except Exception as e:
                st.error(f"PDF extraction failed: {e}")

    st.divider()
    st.header("2) Column Selection")
    st.write("Pick the column that contains the text.")
    st.caption("If you use the default SMS dataset URL, choose column **v2** (text).")

    st.divider()
    st.header("3) Feature Settings")
    max_features = st.slider("TF-IDF max_features", 500, 30000, 3000, step=500)
    use_extra = st.checkbox("Add extra numeric features (length + punctuation count)", value=True)

    st.divider()
    st.header("4) Clustering Settings")
    algo = st.selectbox("Clustering algorithm", ["Agglomerative", "KMeans"])
    n_clusters = st.slider("Number of clusters (k)", 2, 20, 5, step=1)
    linkage = st.selectbox("Agglomerative linkage (if selected)", ["ward", "average", "complete", "single"])
    st.caption("Note: 'ward' works best with Euclidean and dense vectors; we handle safely below.")

    st.divider()
    st.header("5) Visualization")
    pca_points = st.slider("Max points to plot (speed)", 200, 10000, 2000, step=200)


tabs = st.tabs(["📌 Data Preview", "📊 EDA", "🧠 Cluster", "🔎 Explore Clusters"])


# -----------------------------
# Data Preview
# -----------------------------
with tabs[0]:
    if df is None:
        st.info("Load a dataset using the sidebar to start.")
    else:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(30), use_container_width=True)

        text_col = st.selectbox("Text column", list(df.columns), index=0)
        st.session_state["text_col"] = text_col

        st.write("Rows:", len(df))
        st.write("Missing text:", int(df[text_col].isna().sum()))


# -----------------------------
# EDA
# -----------------------------
with tabs[1]:
    if df is None or "text_col" not in st.session_state:
        st.info("Select a text column in Data Preview tab first.")
    else:
        text_col = st.session_state["text_col"]
        df_eda = df[[text_col]].dropna().copy()
        df_eda["text"] = df_eda[text_col].astype(str)
        df_eda["text_length"] = df_eda["text"].apply(safe_len)

        st.subheader("Text Length Distribution")
        fig, ax = plt.subplots(figsize=(7, 4))
        df_eda["text_length"].hist(bins=40, ax=ax)
        ax.set_xlabel("Text length (chars)")
        ax.set_ylabel("Frequency")
        st.pyplot(fig, clear_figure=True)

        st.subheader("WordCloud (All Text)")
        all_words = " ".join(df_eda["text"].astype(str).tolist())
        wc = WordCloud(width=900, height=350, background_color="white").generate(all_words or "text")
        fig2, ax2 = plt.subplots(figsize=(10, 4))
        ax2.imshow(wc, interpolation="bilinear")
        ax2.axis("off")
        st.pyplot(fig2, clear_figure=True)


# -----------------------------
# Clustering
# -----------------------------
with tabs[2]:
    if df is None or "text_col" not in st.session_state:
        st.info("Load data and choose the text column first.")
    else:
        text_col = st.session_state["text_col"]
        work = df[[text_col]].dropna().copy()
        work["text"] = work[text_col].astype(str)

        st.subheader("Run Clustering")
        st.write("Rows used:", len(work))

        if st.button("🚀 Build features + Cluster", type="primary"):
            with st.spinner("Vectorizing text..."):
                X, vec, work_feat = build_features(work, "text", max_features=max_features, use_extra=use_extra)

            # Fit clustering
            with st.spinner("Clustering..."):
                if algo == "KMeans":
                    model = KMeans(n_clusters=int(n_clusters), random_state=42, n_init="auto")
                    clusters = model.fit_predict(X)
                else:
                    # Agglomerative requires dense array in many cases
                    X_dense = X.toarray()
                    # If ward, metric is implicitly euclidean; other linkages may work too
                    model = AgglomerativeClustering(n_clusters=int(n_clusters), linkage=linkage)
                    clusters = model.fit_predict(X_dense)

            work_feat["cluster"] = clusters

            # Silhouette score (needs >= 2 clusters and not all points in one cluster)
            sil = None
            try:
                if len(np.unique(clusters)) > 1 and len(work_feat) > len(np.unique(clusters)):
                    # For very large datasets, use a sample for speed
                    sample_n = min(3000, len(work_feat))
                    idx = np.random.RandomState(42).choice(len(work_feat), size=sample_n, replace=False)
                    sil = silhouette_score(X[idx], clusters[idx])
            except Exception:
                sil = None

            st.session_state["clustered_df"] = work_feat
            st.session_state["vectorizer"] = vec
            st.session_state["clusters"] = clusters
            st.success("Clustering completed.")

            if sil is not None:
                st.metric("Silhouette Score (sampled)", f"{sil:.4f}")
            else:
                st.info("Silhouette score not computed (not enough cluster variety or constraints).")

            # PCA visualization (sampled)
            st.subheader("PCA 2D Visualization (sampled)")
            plot_df = work_feat.copy()
            if len(plot_df) > int(pca_points):
                plot_df = plot_df.sample(int(pca_points), random_state=42)

            # Need dense for PCA
            X_plot, _vec_tmp, _ = build_features(plot_df, "text", max_features=min(max_features, 5000), use_extra=use_extra)
            X_plot_dense = X_plot.toarray()

            pca = PCA(n_components=2, random_state=42)
            reduced = pca.fit_transform(X_plot_dense)

            fig, ax = plt.subplots(figsize=(8, 6))
            sc = ax.scatter(reduced[:, 0], reduced[:, 1], c=plot_df["cluster"], s=12)
            ax.set_xlabel("PCA 1")
            ax.set_ylabel("PCA 2")
            ax.set_title("Cluster Scatter (PCA)")
            st.pyplot(fig, clear_figure=True)

            st.divider()
            st.subheader("Download Clustered Results")
            out = df.copy()
            out = out.loc[work_feat.index].copy()
            out["cluster"] = work_feat["cluster"].values

            st.download_button(
                "⬇️ Download clustered dataset (CSV)",
                data=out.to_csv(index=False).encode("utf-8"),
                file_name="clustered_output.csv",
                mime="text/csv"
            )


# -----------------------------
# Explore clusters
# -----------------------------
with tabs[3]:
    if "clustered_df" not in st.session_state:
        st.info("Run clustering first (Cluster tab).")
    else:
        cdf = st.session_state["clustered_df"].copy()
        st.subheader("Explore Cluster Contents")

        counts = cdf["cluster"].value_counts().sort_index()
        st.write("Cluster sizes:")
        st.dataframe(counts.rename("count").reset_index().rename(columns={"index": "cluster"}), use_container_width=True)

        pick = st.selectbox("Choose a cluster to inspect", sorted(cdf["cluster"].unique().tolist()))
        sub = cdf[cdf["cluster"] == pick].copy()

        st.write(f"Rows in cluster {pick}: {len(sub)}")
        st.dataframe(sub[["text"]].head(50), use_container_width=True)

        st.subheader("WordCloud for Selected Cluster")
        words = " ".join(sub["text"].astype(str).tolist())
        wc = WordCloud(width=900, height=350, background_color="white").generate(words or "text")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig, clear_figure=True)

        st.subheader("Top Terms (TF-IDF) in this Cluster (quick view)")
        # lightweight top terms based on raw frequency after cleaning
        tokens = " ".join(sub["text"].astype(str).map(clean_text).tolist()).split()
        top = pd.Series(tokens).value_counts().head(25).reset_index()
        top.columns = ["term", "count"]
