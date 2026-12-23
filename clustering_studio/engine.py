"""Sparse text clustering, bounded latent projections, and transparent diagnostics."""
from dataclasses import asdict
from datetime import datetime, timezone
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans, MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from .text import TextFeatures, clean_text

ALGORITHMS=["K-Means","Mini-batch K-Means","Agglomerative","DBSCAN"]


def valid_silhouette(X, labels, seed=42):
    labels=np.asarray(labels)
    keep=labels!=-1
    subset=X[keep]
    y=labels[keep]
    classes=np.unique(y)
    if len(classes)<2 or len(y)<=len(classes):
        return None,"Needs at least two non-noise clusters and more documents than clusters."
    if len(classes)>=1000:
        return None,"Too many clusters for the bounded 1,000-document silhouette sample."
    rng=np.random.default_rng(seed)
    # Preserve every cluster in the sample, then fill remaining slots deterministically.
    anchors=np.array([rng.choice(np.flatnonzero(y==c)) for c in classes])
    other=np.setdiff1d(np.arange(len(y)),anchors)
    sample=np.concatenate([anchors,rng.choice(other,min(1000-len(anchors),len(other)),replace=False)])
    if len(sample)<=len(classes):
        return None,"Too few sampled documents to compute a silhouette."
    value=float(silhouette_score(subset[sample],y[sample],metric="cosine"))
    return value,f"Cosine silhouette on {len(sample):,} documents; noise excluded."


def project2d(X, seed):
    if X.shape[1]<2:
        col=np.asarray(X.toarray() if sparse.issparse(X) else X).ravel()
        return np.column_stack([col,np.zeros(len(col))]),0.0
    reducer=TruncatedSVD(n_components=2,random_state=seed)
    coords=reducer.fit_transform(X)
    variance=float(np.nan_to_num(reducer.explained_variance_ratio_).sum())
    return coords,variance


def cluster_documents(frame, cleaning, feature_config, algorithm="K-Means", k=4, seed=42,
                       reduce=True, dimensions=50, linkage="average", eps=.5, min_samples=4):
    if len(frame)<3:
        raise ValueError("Provide at least three unique documents for clustering.")
    if algorithm!="DBSCAN" and not 2<=k<len(frame):
        raise ValueError("The number of clusters must be between 2 and one less than the document count.")
    if algorithm=="Agglomerative" and len(frame)>2500:
        raise ValueError("Agglomerative is limited to 2,500 documents. Use Mini-batch K-Means for a larger workspace.")
    if algorithm=="DBSCAN" and len(frame)>4000:
        raise ValueError("DBSCAN is limited to 4,000 documents. Use Mini-batch K-Means for a larger workspace.")
    start=perf_counter()
    features=TextFeatures(cleaning=cleaning,**feature_config)
    try:
        X=features.fit_transform(frame.text.tolist()).tocsr()
    except ValueError as exc:
        raise ValueError(f"Cannot build vocabulary: {exc}. Lower minimum document frequency.") from exc
    zero=np.asarray(X.getnnz(axis=1)).ravel()==0
    if zero.any():
        raise ValueError(f"{int(zero.sum())} documents have no retained features. Lower minimum document frequency.")
    X=normalize(X)
    reducer=None
    if reduce or algorithm=="Agglomerative":
        dims=min(int(dimensions),len(frame)-1,X.shape[1]-1)
        if dims>=2:
            reducer=TruncatedSVD(n_components=dims,random_state=seed)
            representation=normalize(reducer.fit_transform(X))
        else:
            # At most two features; converting this tiny feature axis is bounded.
            representation=X.toarray()
    else:
        representation=X
    if algorithm=="K-Means":
        model=KMeans(n_clusters=k,n_init=10,random_state=seed)
    elif algorithm=="Mini-batch K-Means":
        model=MiniBatchKMeans(n_clusters=k,n_init=5,batch_size=512,random_state=seed)
    elif algorithm=="Agglomerative":
        model=AgglomerativeClustering(n_clusters=k,linkage=linkage,
                                      metric="euclidean" if linkage=="ward" else "cosine")
    elif algorithm=="DBSCAN":
        model=DBSCAN(eps=eps,min_samples=min_samples,metric="cosine",n_jobs=2)
    else:
        raise ValueError("Unsupported clustering algorithm.")
    labels=model.fit_predict(representation)
    score,note=valid_silhouette(representation,labels,seed)
    coords,variance=project2d(X,seed)
    output=frame.copy()
    output["cluster"]=labels
    output["map_x"]=coords[:,0]
    output["map_y"]=coords[:,1]
    text_X=features.vectorizer_.transform([clean_text(t,cleaning) for t in frame.text])
    names=features.vectorizer_.get_feature_names_out()
    summaries=[]
    representatives={}
    for label in sorted(np.unique(labels)):
        indices=np.flatnonzero(labels==label)
        means=np.asarray(text_X[indices].mean(axis=0)).ravel()
        best=np.argsort(means)[-8:][::-1]
        top=[str(names[j]) for j in best if means[j]>0]
        summaries.append({"cluster":int(label),"documents":len(indices),
                          "share":len(indices)/len(frame),"suggested_topic":" / ".join(top[:3]) if label!=-1 else "Noise / outliers",
                          "top_terms":", ".join(top)})
        centroid=representation[indices].mean(axis=0)
        similarities=cosine_similarity(representation[indices],np.asarray(centroid).reshape(1,-1)).ravel()
        representatives[int(label)]=indices[np.argsort(similarities)[-5:][::-1]]
    return dict(model=model,features=features,reducer=reducer,X=X,text_X=text_X,representation=representation,
                output=output,labels=labels,summaries=pd.DataFrame(summaries),representatives=representatives,
                silhouette=score,silhouette_note=note,map_variance=variance,seconds=perf_counter()-start,
                algorithm=algorithm,created_at=datetime.now(timezone.utc).isoformat(),
                settings=dict(cleaning=asdict(cleaning),features=feature_config,algorithm=algorithm,k=k,seed=seed,
                              reduce=reduce or algorithm=="Agglomerative",dimensions=representation.shape[1],
                              linkage=linkage,eps=eps,min_samples=min_samples))


def sweep_k(run, upper=9):
    X=run["representation"]
    rows=[]
    for k in range(2,min(upper,len(run["output"])-1)+1):
        model=KMeans(n_clusters=k,n_init=5,random_state=run["settings"]["seed"])
        labels=model.fit_predict(X)
        score,_=valid_silhouette(X,labels,run["settings"]["seed"])
        rows.append({"k":k,"silhouette":score,"inertia":float(model.inertia_)})
    return pd.DataFrame(rows)


def top_terms(run, label, limit=20):
    indices=np.flatnonzero(run["labels"]==label)
    means=np.asarray(run["text_X"][indices].mean(axis=0)).ravel()
    names=run["features"].vectorizer_.get_feature_names_out()
    best=np.argsort(means)[-limit:]
    return pd.DataFrame({"term":names[best],"mean_tfidf":means[best]})


def similar_documents(run, query, limit=8):
    feature=run["features"]
    clean=clean_text(query,feature.cleaning)
    if not clean or feature.vectorizer_.transform([clean]).getnnz()==0:
        return pd.DataFrame()
    vector=normalize(feature.transform([query]))
    scores=cosine_similarity(vector,run["X"]).ravel()
    chosen=np.argsort(scores)[-limit:][::-1]
    result=run["output"].iloc[chosen][["row_id","text","cluster"]].copy()
    result["cosine_similarity"]=scores[chosen]
    return result


def assign_documents(run, texts):
    if run["algorithm"] not in ("K-Means","Mini-batch K-Means"):
        raise ValueError("Predicting new cluster membership requires a fitted K-Means model.")
    feature=run["features"]
    clean=[clean_text(t,feature.cleaning) for t in texts]
    valid=np.asarray(feature.vectorizer_.transform(clean).getnnz(axis=1)).ravel()>0
    X=normalize(feature.transform(texts))
    rep=normalize(run["reducer"].transform(X)) if run["reducer"] is not None else X
    labels=run["model"].predict(rep)
    distances=run["model"].transform(rep).min(axis=1)
    result=pd.DataFrame({"text":texts,"cluster":pd.Series(labels,dtype="Int64"),"centroid_distance":distances,
                         "review":np.where(valid,"Assigned","No known vocabulary")})
    result.loc[~valid,"cluster"]=pd.NA
    result.loc[~valid,"centroid_distance"]=np.nan
    return result


def agreement_with_reference(run, reference):
    labels=np.asarray(reference)
    valid=pd.notna(labels)
    if valid.sum()<2:
        raise ValueError("At least two aligned reference labels are required.")
    return {"adjusted_rand":float(adjusted_rand_score(labels[valid].astype(str),run["labels"][valid])),
            "normalized_mutual_information":float(normalized_mutual_info_score(labels[valid].astype(str),run["labels"][valid]))}
