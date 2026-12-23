from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from . import engine
from .io_utils import read_table
from .text import json_bytes
from .ui import (PALETTE, setup, hero, cards, sidebar, metrics, plot, downloads,
                 init_workspace, data_workspace, explore, feature_controls, footer, navigate, wordcloud)

ROOT=Path(__file__).resolve().parents[1]


def overview():
    frame=st.session_state.workspace
    run=st.session_state.run
    metrics([("Documents",f"{len(frame):,}"),("Unique words",len(set(" ".join(frame.clean_text).split()))),
             ("Average words",f"{frame.clean_text.str.split().str.len().mean():.0f}"),
             ("Discovered clusters",len(set(run["labels"])-{-1}) if run else "—")])
    st.write("")
    cards([("Discover natural groups","Explore unlabeled text with four clustering methods and configurable TF-IDF features."),
           ("Find meaningful topics","Inspect weighted terms, representative documents, and a selectable two-dimensional map."),
           ("Turn insight into output","Rename topics, find related text, assign new K-Means documents, and export the results.")])
    st.write("")
    st.button("Open clustering experiments",type="primary",on_click=navigate,args=("Experiments",))
    st.caption("The demo contains synthetic support tickets. Clusters are discovered groups; topic names are editable suggestions.")
    explore(frame)


def experiments():
    st.subheader("Discover your document groups")
    with st.form("cluster_form"):
        a,b,c=st.columns(3)
        algorithm=a.selectbox("Clustering method",engine.ALGORITHMS)
        k=b.slider("Clusters (except DBSCAN)",2,15,4)
        seed=c.number_input("Random seed",0,999999,42)
        features=feature_controls()
        with st.expander("Advanced clustering controls"):
            a,b,c=st.columns(3)
            reduce=a.checkbox("Reduce features with latent semantic analysis",value=True)
            dimensions=b.slider("Maximum latent dimensions",2,150,50)
            linkage=c.selectbox("Agglomerative linkage",["average","complete","ward","single"])
            a,b=st.columns(2)
            eps=a.slider("DBSCAN cosine radius",.05,1.0,.45,.05)
            minimum=b.slider("DBSCAN minimum neighbors",2,20,4)
            st.caption("Agglomerative always uses bounded latent features. K-Means can retain sparse TF-IDF. DBSCAN finds a variable number of groups and labels outliers as -1.")
        submitted=st.form_submit_button("Run clustering",type="primary",width="stretch")
    if submitted:
        try:
            with st.spinner("Building features, discovering groups, and preparing the map..."):
                run=engine.cluster_documents(st.session_state.workspace,st.session_state.cleaning,features,
                                             algorithm,k,int(seed),reduce,dimensions,linkage,eps,minimum)
            st.session_state.run=run
            st.session_state.topic_names={}
            st.session_state.history.append({"time":run["created_at"],"algorithm":algorithm,
                                             "clusters":len(set(run["labels"])-{-1}),"silhouette":run["silhouette"],"seconds":run["seconds"]})
            st.session_state.history=st.session_state.history[-15:]
            for key in ["assignment","k_sweep"]: st.session_state.pop(key,None)
            st.success("Clustering completed. Open Cluster explorer to inspect the groups.")
        except Exception as exc:
            st.error(f"Clustering could not complete: {exc}")
    run=st.session_state.run
    if run is None:
        st.info("Run your first experiment, or try K-Means with four clusters on the demo.")
        return
    st.divider()
    st.subheader("Current experiment")
    metrics([("Clusters",len(set(run["labels"])-{-1})),("Noise documents",int((run["labels"]==-1).sum())),
             ("Cosine silhouette",f"{run['silhouette']:.3f}" if run["silhouette"] is not None else "N/A"),
             ("Run time",f"{run['seconds']:.2f} s")])
    st.caption(f"{run['algorithm']} · {run['settings']['dimensions']} model dimensions · {run['silhouette_note']}")
    st.dataframe(run["summaries"].style.format({"share":"{:.1%}"}),width="stretch",hide_index=True)
    st.caption("Suggested topics use the highest average TF-IDF terms. They are not verified semantic labels.")
    with st.expander("Compare K-Means cluster counts",expanded=False):
        upper=st.slider("Largest k to compare",3,12,8)
        st.caption("Uses the active experiment's exact fitted features and latent representation. This comparison does not replace the current run.")
        if st.button("Compare k values"):
            with st.spinner("Comparing cluster counts..."):
                st.session_state.k_sweep=engine.sweep_k(run,upper)
        sweep=st.session_state.get("k_sweep")
        if sweep is not None:
            a,b=st.columns(2)
            with a: plot(px.line(sweep,x="k",y="silhouette",markers=True,color_discrete_sequence=PALETTE),"sil_sweep",280)
            with b: plot(px.line(sweep,x="k",y="inertia",markers=True,color_discrete_sequence=PALETTE[1:]),"inertia_sweep",280)
            st.dataframe(sweep,width="stretch",hide_index=True)
            st.caption("Higher silhouette suggests separation. The elbow of inertia suggests diminishing returns. Neither chooses k automatically.")
    with st.expander("Compare with a reference label column"):
        raw=st.session_state.active_raw
        ref=st.selectbox("Reference column (never used for clustering)",raw.columns.tolist())
        if st.button("Measure label agreement"):
            try:
                aligned=raw.iloc[run["output"].row_id.to_numpy()-1][ref].to_numpy()
                values=engine.agreement_with_reference(run,aligned)
                metrics([("Adjusted Rand index",f"{values['adjusted_rand']:.3f}"),("Normalized mutual information",f"{values['normalized_mutual_information']:.3f}")])
            except Exception as exc:
                st.error(f"Cannot align this reference: {exc}")
    with st.expander("Recent session experiments"):
        st.dataframe(pd.DataFrame(st.session_state.history),width="stretch",hide_index=True)


def exported(run):
    annotations=run["output"].drop(columns="clean_text").reset_index(drop=True).copy()
    names=st.session_state.get("topic_names",{})
    annotations["topic_name"]=annotations.cluster.map(lambda c:names.get(int(c),"Noise / outliers" if c==-1 else f"Cluster {c}"))
    out=st.session_state.active_raw.iloc[annotations.row_id.to_numpy()-1].reset_index(drop=True).copy()
    # Keep every original input column and avoid overwriting user metadata.
    for field in ["row_id","cluster","topic_name","map_x","map_y"]:
        column="studio_"+field
        while column in out:
            column="_"+column
        out[column]=annotations[field]
    return out


def explorer():
    run=st.session_state.run
    if run is None:
        st.info("Run clustering in Experiments to open the explorer.")
        st.button("Open Experiments",on_click=navigate,args=("Experiments",))
        return
    tabs=st.tabs(["Document map","Topic profiles","Find related text","Assign new documents","Export"])
    output=run["output"]
    with tabs[0]:
        st.subheader("Explore the document landscape")
        options=sorted(output.cluster.unique().tolist())
        chosen=st.multiselect("Visible clusters",options,default=options,format_func=lambda c:"Noise / outliers" if c==-1 else f"Cluster {c}")
        limit=st.slider("Maximum map points",100,5000,2000,100)
        view=output[output.cluster.isin(chosen)].copy()
        if len(view)>limit: view=view.sample(limit,random_state=run["settings"]["seed"])
        view["group"]=view.cluster.map(lambda c:"Noise" if c==-1 else f"Cluster {c}")
        view["preview"]=view.text.str[:160].map(escape)
        if view.empty:
            st.info("Choose at least one cluster.")
        else:
            fig=px.scatter(view,x="map_x",y="map_y",color="group",hover_data={"preview":True,"row_id":True,"map_x":False,"map_y":False},
                           custom_data=["row_id"],color_discrete_sequence=PALETTE,
                           labels={"map_x":"LSA component 1","map_y":"LSA component 2"})
            fig.update_traces(marker=dict(size=9,opacity=.8,line=dict(width=.6,color="white")))
            fig.update_layout(template="plotly_white",height=510,dragmode="lasso",margin=dict(l=15,r=15,t=20,b=20),legend_title_text="")
            selection=st.plotly_chart(fig,width="stretch",key="document_map",on_select="rerun",config={"displaylogo":False})
            points=selection.selection.points if selection else []
            if points:
                ids=[int(p["customdata"][0]) for p in points]
                st.dataframe(output[output.row_id.isin(ids)][["row_id","text","cluster"]],width="stretch",hide_index=True)
            st.caption(f"Use lasso or box selection to inspect points. The projection uses the original fitted feature matrix; its two axes explain {run['map_variance']:.1%} of feature variance. Visual overlap does not prove cluster overlap.")
        counts=run["summaries"].copy()
        counts["cluster"]=counts.cluster.astype(str)
        plot(px.bar(counts,x="cluster",y="documents",color="cluster",color_discrete_sequence=PALETTE),"cluster_sizes",270)
    with tabs[1]:
        label=st.selectbox("Choose a cluster",sorted(output.cluster.unique().tolist()),format_func=lambda c:"Noise / outliers" if c==-1 else f"Cluster {c}")
        names=st.session_state.setdefault("topic_names",{})
        with st.form("rename_topic"):
            title=st.text_input("Topic name for exports",value=names.get(int(label),"Noise / outliers" if label==-1 else f"Cluster {label}"),max_chars=100)
            if st.form_submit_button("Save topic name"):
                names[int(label)]=title.strip() or f"Cluster {label}"
                st.success("Topic name saved.")
        subset=output[output.cluster==label]
        a,b=st.columns([1,1.5])
        with a:
            st.subheader("Defining terms")
            terms=engine.top_terms(run,label)
            plot(px.bar(terms,x="mean_tfidf",y="term",orientation="h",color_discrete_sequence=PALETTE),"cluster_terms",420)
        with b:
            st.subheader("Representative documents")
            rep=output.iloc[run["representatives"][int(label)]][["row_id","text"]]
            st.dataframe(rep,width="stretch",hide_index=True)
            st.caption("Documents closest to the cluster centroid in the fitted model representation.")
        wordcloud(subset.clean_text,"cluster_cloud")
        query=st.text_input("Search this cluster")
        if query: subset=subset[subset.text.str.contains(query,case=False,regex=False)]
        st.dataframe(subset[["row_id","text","cluster"]],width="stretch",hide_index=True)
    with tabs[2]:
        with st.form("similarity_search"):
            query=st.text_area("Describe a document or topic",value="I need help with a duplicate payment and a refund.")
            submit=st.form_submit_button("Find similar documents",type="primary")
        if submit:
            found=engine.similar_documents(run,query)
            if found.empty: st.warning("No query words match the fitted vocabulary.")
            else:
                st.dataframe(found,width="stretch",hide_index=True)
                st.caption("Cosine similarity is a text overlap score, not a probability.")
    with tabs[3]:
        if run["algorithm"] not in ("K-Means","Mini-batch K-Means"):
            st.info("New document assignment is available after fitting K-Means or Mini-batch K-Means. Other methods do not provide an out-of-sample predictor.")
        else:
            mode=st.radio("New document input",["Paste text","CSV / Excel"],horizontal=True)
            texts=None
            if mode=="Paste text":
                text=st.text_area("One document per line",value="The network connection drops every few minutes.\nPlease refund the duplicate invoice.")
                texts=[line.strip() for line in text.splitlines() if line.strip()]
            else:
                upload=st.file_uploader("New documents",type=["csv","xlsx"],key="cluster_batch")
                if upload:
                    try:
                        raw=read_table(upload.getvalue(),upload.name)
                        col=st.selectbox("Text column for assignment",raw.columns.tolist())
                        texts=raw[col].fillna("").astype(str).tolist()
                    except Exception as exc: st.error(str(exc))
            if st.button("Assign to fitted clusters",type="primary"):
                if texts:
                    st.session_state.assignment=engine.assign_documents(run,texts)
                else: st.warning("Enter at least one document.")
            result=st.session_state.get("assignment")
            if result is not None:
                st.dataframe(result,width="stretch",hide_index=True)
                st.caption("Centroid distance measures proximity in the fitted representation; it is not a probability.")
                downloads(result,"assigned_documents","assigned")
    with tabs[4]:
        out=exported(run)
        st.dataframe(out.head(100),width="stretch",hide_index=True)
        downloads(out,"clustered_documents","clustered")
        downloads(run["summaries"],"cluster_profiles","profiles")
        metadata={"created_at":run["created_at"],"settings":run["settings"],"silhouette":run["silhouette"],
                  "silhouette_note":run["silhouette_note"],"topic_names":st.session_state.get("topic_names",{}),
                  "map_variance":run["map_variance"]}
        st.download_button("Download experiment settings (JSON)",json_bytes(metadata),"clustering_experiment.json","application/json")


def guide():
    st.subheader("A practical clustering workflow")
    st.markdown("""
1. **Prepare unlabeled text.** Load CSV, Excel, a public CSV URL, PDF or TXT. Choose the text column and apply cleaning.
2. **Select a method.** K-Means is a useful starting point. Mini-batch K-Means suits larger inputs. Agglomerative builds groups from similarity. DBSCAN discovers dense groups and can mark noise.
3. **Review feature settings.** TF-IDF remains sparse. Latent semantic analysis creates a bounded representation; Agglomerative always uses it. Optional numeric features are scaled and down-weighted.
4. **Assess the grouping.** Cosine silhouette ranges from -1 to 1; higher generally indicates more separation in the fitted representation. Noise is excluded. Scores from different representations are not directly comparable.
5. **Inspect and export.** Use the map, representative texts and topic terms together. Rename groups, search related documents, or assign new documents with K-Means.

The two-dimensional map uses the same fitted TF-IDF features rather than learning a new vocabulary from a plotting sample. It is a projection, so it can hide distances that exist in higher dimensions. Topic suggestions are average TF-IDF terms, not manually verified labels. Clustering itself never uses a reference label column.

Interactive limits: 20,000 input rows, 2,500 for Agglomerative, 4,000 for DBSCAN, and at most 1,000 documents in the silhouette sample. Runs persist within the session; applying a different workspace resets them.
""")
    with st.expander("Technical references"):
        st.markdown("[Scikit-learn text clustering](https://scikit-learn.org/stable/auto_examples/text/plot_document_clustering.html) · [TruncatedSVD](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html)")


def main():
    setup("Clustering Studio | TextLab")
    init_workspace(ROOT/"samples"/"support_tickets.csv",False)
    route=sidebar("Clustering Studio",["Overview","Data workspace","Experiments","Cluster explorer","Guide"],"Unsupervised document discovery with transparent, interactive topic exploration.")
    descriptions={"Overview":"Find structure in unstructured text. Discover document groups, explore their themes, and turn patterns into insight.",
                  "Data workspace":"Create a clean document collection from tables, PDFs, text files, or a public data source.",
                  "Experiments":"Configure the representation, compare cluster counts, and evaluate group separation.",
                  "Cluster explorer":"Explore the map, name your topics, inspect representative text, and find related documents.",
                  "Guide":"Choose a method, interpret its results, and understand the limits of unsupervised discovery."}
    hero("Clustering Studio" if route=="Overview" else route,descriptions[route],chips=["Unsupervised learning","4 clustering methods","Interactive document map"])
    if route=="Overview": overview()
    elif route=="Data workspace": data_workspace(ROOT/"samples"/"support_tickets.csv",False)
    elif route=="Experiments": experiments()
    elif route=="Cluster explorer": explorer()
    else: guide()
    footer()
