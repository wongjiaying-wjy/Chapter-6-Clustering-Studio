"""Shared visual components. Each distributed app contains its own copy."""
from dataclasses import asdict
from html import escape
from pathlib import Path
import re

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from .io_utils import read_table, load_public_csv, pdf_pages, split_text, csv_bytes, excel_bytes
from .text import CleaningConfig, clean_text, prepare_frame, fingerprint, term_frequencies

PALETTE = ["#087f8c", "#5e5ce6", "#ef8f3b", "#dc5574", "#3882d5", "#3d9d78", "#9a65c4"]
CSS = """
<style>
:root {--ink:#172b4d;--muted:#52647d;--accent:#087f8c;}
.stApp {background:#f4f7fb;color:var(--ink);}
.block-container {padding-top:2rem;padding-bottom:3rem;max-width:1500px;}
body, p, label {font-family:Inter, 'Segoe UI', sans-serif;}
h1,h2,h3 {letter-spacing:-.035em;color:#172b4d;}
h1 {font-weight:750!important;}
[data-testid="stSidebar"] {background:#fff;border-right:1px solid #e1e8f1;}
[data-testid="stSidebar"] .block-container {padding-top:1.4rem;}
[data-testid="stMetric"] {background:white;border:1px solid #e1e8f1;border-radius:14px;padding:18px 20px;}
[data-testid="stMetricValue"] {font-size:2rem;font-weight:700;color:#17314d;}
[data-testid="stMetricLabel"] {color:#52647d;}
[data-testid="stVerticalBlockBorderWrapper"]>div {border-radius:14px!important;}
.brand {display:flex;gap:11px;align-items:center;margin-bottom:28px;}
.brand-icon {background:#087f8c;color:white;width:42px;height:42px;border-radius:12px;display:grid;place-items:center;font-size:23px;font-weight:800;}
.brand b {font-size:19px;letter-spacing:-.04em;}
.brand small {display:block;color:#61718b;font-size:13px;}
.eyebrow {font-size:13px;letter-spacing:.13em;font-weight:700;color:#087f8c;margin:12px 0 8px;}
.hero {background:linear-gradient(110deg,#142c4c 0%,#1b4562 65%,#096f7b 100%);border-radius:20px;padding:34px 38px;margin:0 0 25px;color:white;position:relative;overflow:hidden;}
.hero:after {content:'';position:absolute;right:-25px;top:-75px;width:290px;height:290px;border:45px solid #ffffff08;border-radius:50%;pointer-events:none;}
.hero h1 {color:white;font-size:2.6rem;line-height:1.12;margin:6px 0 12px;padding:0;font-weight:750;}
.hero p {color:#d7e6f4;font-size:17px;max-width:800px;line-height:1.6;margin:0;}
.hero .eyebrow {color:#8edcdd;margin:0 0 8px;}
.chip {display:inline-block;padding:5px 11px;border:1px solid #ffffff38;border-radius:30px;font-size:13px;color:#e4f5ff;margin:19px 8px 0 0;}
.mini-card {background:white;border:1px solid #e1e8f1;border-radius:15px;padding:22px;min-height:150px;}
.mini-card h3 {font-size:20px;margin:0 0 9px;}
.mini-card p {font-size:15px;line-height:1.65;color:#52647d;margin:0;}
.hint {background:#e8f5f5;border-left:3px solid #087f8c;border-radius:0 10px 10px 0;padding:14px 18px;color:#254d5f;font-size:15px;margin:14px 0 20px;}
.footer {font-size:13px;color:#61718b;margin-top:32px;border-top:1px solid #dfe6ef;padding-top:16px;}
.stButton>button, .stDownloadButton>button {border-radius:9px;font-weight:600;min-height:40px;}
.stTabs [data-baseweb="tab-list"] {gap:16px;}
.stTabs [data-baseweb="tab"] {font-size:15px;}
[data-testid="stDataFrame"] {border-radius:10px;}
@media(max-width:700px){.hero{padding:25px 22px}.hero h1{font-size:2rem}.block-container{padding-top:1rem}}
</style>
"""


def setup(title):
    st.set_page_config(page_title=title, page_icon="◈", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, subtitle, section="TEXT INTELLIGENCE WORKSPACE", chips=()):
    pills = "".join(f'<span class="chip">{escape(str(c))}</span>' for c in chips)
    st.markdown(f'<div class="hero"><div class="eyebrow">{escape(section)}</div><h1>{escape(title)}</h1><p>{escape(subtitle)}</p>{pills}</div>', unsafe_allow_html=True)


def cards(items):
    for column, (title, body) in zip(st.columns(len(items)), items):
        column.markdown(f'<div class="mini-card"><h3>{escape(title)}</h3><p>{escape(body)}</p></div>', unsafe_allow_html=True)


def navigate(route):
    st.session_state.route = route


def sidebar(name, routes, description):
    with st.sidebar:
        st.markdown(f'<div class="brand"><div class="brand-icon">◈</div><div><b>{escape(name)}</b><small>TEXTLAB · PROFESSIONAL EDITION</small></div></div>', unsafe_allow_html=True)
        st.caption("WORKSPACE")
        route = st.radio("Navigation", routes, key="route", label_visibility="collapsed")
        st.divider()
        st.caption("ACTIVE WORKSPACE")
        st.write(st.session_state.get("data_name", "Demo knowledge base"))
        if "workspace" in st.session_state:
            frame = st.session_state.workspace
            st.caption(f"{len(frame):,} documents · {frame.label.nunique() if 'label' in frame else 'unlabeled'} {'classes' if 'label' in frame else ''}")
        st.caption(description)
        st.divider()
        if st.button("Reset workspace", width="stretch"):
            st.session_state.clear()
            st.rerun()
        st.caption("Runs and uploads stay in this browser session. Export your results to keep them.")
    return route


def metrics(items):
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value)


def plot(fig, key=None, height=360):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=16,r=16,t=35,b=20),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, Segoe UI, sans-serif", size=14, color="#314763"),
                      colorway=PALETTE, legend_title_text="")
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo":False})


def downloads(frame, basename, key):
    a, b = st.columns(2)
    a.download_button("Download CSV", csv_bytes(frame), basename+".csv", "text/csv", key=key+"csv", width="stretch")
    b.download_button("Download Excel", excel_bytes(frame), basename+".xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=key+"xlsx", width="stretch")


def wordcloud(texts, key):
    if st.toggle("Show word cloud", value=False, key=key):
        counts = dict(term_frequencies(texts, 150).values)
        if not counts:
            st.info("No words remain after cleaning.")
            return
        from wordcloud import WordCloud
        wc = WordCloud(width=1200, height=380, background_color="white", colormap="viridis", random_state=42).generate_from_frequencies(counts)
        st.image(wc.to_array(), width="stretch")


def init_workspace(sample, labeled):
    if "workspace" in st.session_state:
        return
    raw = pd.read_csv(sample)
    config = CleaningConfig()
    frame, audit = prepare_frame(raw, "text", "label" if labeled else None, config)
    st.session_state.update(raw=raw, active_raw=raw.copy(), workspace=frame, cleaning=config, audit=audit,
                            signature=fingerprint(frame, config), data_name="Synthetic support tickets · demo",
                            draft_version=0, history=[], run=None)


def load_draft(raw, name):
    st.session_state.raw = raw
    st.session_state.draft_name = name
    st.session_state.draft_version += 1
    st.rerun()


def data_workspace(sample, labeled):
    st.subheader("Build your dataset")
    st.caption("Load a source, map its columns, and apply cleaning. Applying a new workspace clears previous model results.")
    source = st.radio("Data source", ["Demo dataset", "Upload CSV / Excel", "Public CSV URL"] + ([] if labeled else ["PDF / text"]), horizontal=True)
    try:
        if source == "Demo dataset":
            a,b = st.columns([3,1])
            a.info("Synthetic support tickets for exploration and teaching. Demo scores are not production benchmarks.")
            if b.button("Reload demo", width="stretch"):
                load_draft(pd.read_csv(sample), "Synthetic support tickets · demo")
            st.download_button("Download sample CSV", csv_bytes(pd.read_csv(sample)), "sample_tickets.csv", "text/csv")
        elif source == "Upload CSV / Excel":
            upload = st.file_uploader("Dataset (first Excel worksheet)", type=["csv","xlsx"], key="training_upload")
            if upload is not None and st.button("Load uploaded dataset"):
                load_draft(read_table(upload.getvalue(), upload.name), upload.name)
        elif source == "Public CSV URL":
            with st.form("load_url"):
                url = st.text_input("Direct HTTPS CSV link", placeholder="https://example.org/dataset.csv")
                submit = st.form_submit_button("Load CSV")
            if submit:
                with st.spinner("Loading CSV..."):
                    raw = load_public_csv(url.strip())
                load_draft(raw, "Imported CSV")
        else:
            upload = st.file_uploader("PDF, TXT or Markdown", type=["pdf","txt","md"])
            mode = st.selectbox("Create documents from", ["Paragraphs","Lines","Fixed chunks"])
            size = st.slider("Chunk length (characters)", 200, 2000, 800, 100)
            if upload is not None and st.button("Extract documents"):
                if upload.name.lower().endswith(".pdf"):
                    rows = pdf_pages(upload.getvalue(), upload.name)
                    raw = pd.concat([split_text(r["text"], mode, size) for r in rows], ignore_index=True)
                else:
                    raw = split_text(upload.getvalue().decode("utf-8-sig"), mode, size)
                load_draft(raw, upload.name)
    except Exception as exc:
        st.error(f"Could not load source: {exc}")
    raw = st.session_state.raw
    columns = raw.columns.tolist()
    if not columns:
        return
    st.divider()
    st.subheader("Map, edit and prepare")
    st.caption(f"Draft: {st.session_state.get('draft_name', st.session_state.data_name)} · {len(raw):,} rows. Changes below take effect when you apply them.")
    candidates = [c for c in columns if c.lower() in ("text", "message", "content", "v2", "review")]
    text_default = columns.index(candidates[0]) if candidates else min(1 if labeled else 0, len(columns)-1)
    labels = [c for c in columns if c.lower() in ("label", "class", "category", "target", "v1")]
    with st.form("prepare_workspace"):
        left,right = st.columns(2)
        text_col = left.selectbox("Text column", columns, index=text_default)
        label_col = right.selectbox("Target label column", columns, index=columns.index(labels[0]) if labels else 0) if labeled else None
        with st.expander("Text cleaning options", expanded=True):
            a,b,c = st.columns(3)
            lower = a.checkbox("Lowercase", value=st.session_state.cleaning.lowercase)
            urls = b.checkbox("Remove web links", value=st.session_state.cleaning.remove_urls)
            numbers = c.checkbox("Remove numbers", value=st.session_state.cleaning.remove_numbers)
            options = ["English", "Malay", "English + Malay", "None"]
            stop = a.selectbox("Stop words", options, index=options.index(st.session_state.cleaning.stopwords))
            minimum = b.selectbox("Minimum token length", [1,2,3], index=st.session_state.cleaning.min_token_length-1)
            custom = c.text_input("Custom stop words", value=", ".join(st.session_state.cleaning.custom_stopwords), placeholder="word1, word2")
        edited = st.data_editor(raw, num_rows="dynamic", width="stretch", height=300,
                                key=f"editor_{st.session_state.draft_version}")
        apply = st.form_submit_button("Apply workspace", type="primary", width="stretch")
    if apply:
        try:
            config = CleaningConfig(lower, urls, numbers, stop, tuple(w.strip().lower() for w in re.split(r"[,\s]+",custom) if w.strip()), minimum)
            frame,audit = prepare_frame(edited, text_col, label_col, config)
            new_signature = fingerprint(frame, config)
            if new_signature != st.session_state.signature:
                st.session_state.run = None
                st.session_state.history = []
                for key in ["single_prediction", "batch_prediction", "assignment", "k_sweep"]:
                    st.session_state.pop(key, None)
            st.session_state.update(raw=edited.copy(), active_raw=edited.copy(), workspace=frame, cleaning=config, audit=audit,
                                    signature=new_signature, data_name=st.session_state.get("draft_name", st.session_state.data_name))
            st.success("Workspace prepared. Open Experiments to run a model.")
        except ValueError as exc:
            st.error(str(exc))
    audit = st.session_state.audit
    st.subheader("Preparation report")
    metrics([("Input rows",audit["input_rows"]),("Usable documents",audit["usable_rows"]),
             ("Missing / empty",audit["missing_rows"]+audit["empty_rows"]),("Duplicates removed",audit["duplicate_rows"])])
    st.caption("Duplicate cleaned texts are consolidated. Missing values are removed before conversion to strings.")
    with st.expander("Preview original and cleaned text"):
        st.dataframe(st.session_state.workspace.head(100), width="stretch", hide_index=True)


def explore(frame, labeled=False):
    selection = frame
    if labeled:
        choices = sorted(frame.label.unique())
        chosen = st.multiselect("Filter classes", choices, default=choices)
        selection = frame[frame.label.isin(chosen)]
    if selection.empty:
        st.info("Choose at least one class.")
        return
    a,b = st.columns(2)
    with a:
        st.subheader("Class distribution" if labeled else "Document lengths")
        if labeled:
            counts=selection.label.value_counts().rename_axis("label").reset_index(name="documents")
            plot(px.bar(counts,x="label",y="documents",color="label",color_discrete_sequence=PALETTE),"distribution")
        else:
            plot(px.histogram(x=selection.text.str.len(),nbins=25,labels={"x":"Characters per document","y":"Documents"},color_discrete_sequence=PALETTE),"lengths")
    with b:
        st.subheader("Most frequent words")
        top = term_frequencies(selection.clean_text, 15)
        plot(px.bar(top.iloc[::-1],x="count",y="term",orientation="h",color_discrete_sequence=PALETTE),"top_terms")
    wordcloud(selection.clean_text,"overview_cloud")
    query=st.text_input("Search documents",placeholder="Filter by a word or phrase")
    if query:
        selection=selection[selection.text.str.contains(query,case=False,regex=False)]
    st.dataframe(selection.drop(columns="clean_text").head(300),width="stretch",hide_index=True)
    st.caption(f"Showing up to 300 of {len(selection):,} matching documents.")


def feature_controls():
    with st.expander("TF-IDF and text features", expanded=False):
        a,b,c=st.columns(3)
        maximum=a.select_slider("Vocabulary limit",options=[1000,3000,5000,10000,20000],value=5000)
        ngram=b.selectbox("Word n-grams",[1,2,3],index=1,format_func=lambda n:{1:"Unigrams",2:"Unigrams + bigrams",3:"Up to trigrams"}[n])
        min_df=c.number_input("Minimum document frequency",1,20,1)
        extra=st.checkbox("Add scaled length and punctuation features",value=False)
        st.caption("Numeric features are log transformed, scaled on training data, and weighted at 0.15 so text remains dominant.")
    return dict(max_features=maximum,ngram_max=ngram,min_df=int(min_df),extra_features=extra)


def footer():
    st.markdown('<div class="footer">TEXTLAB PROFESSIONAL · Python + Streamlit · Reproducible text analytics</div>',unsafe_allow_html=True)
