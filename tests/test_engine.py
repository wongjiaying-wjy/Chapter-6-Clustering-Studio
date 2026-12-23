from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from clustering_studio.engine import cluster_documents, assign_documents, similar_documents, sweep_k, valid_silhouette, ALGORITHMS
from clustering_studio.text import CleaningConfig, prepare_frame

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def frame():
    return prepare_frame(pd.read_csv(ROOT/'samples/support_tickets.csv'),'text')[0]


@pytest.mark.parametrize('algorithm',ALGORITHMS)
def test_all_algorithms_keep_sparse_text_and_aligned_projection(frame,algorithm):
    run=cluster_documents(frame,CleaningConfig(),{},algorithm=algorithm,k=4,dimensions=12)
    assert sparse.issparse(run['X'])
    assert run['representation'].shape[1]<=12
    assert len(run['output'])==run['X'].shape[0]
    assert run['output'].row_id.tolist()==frame.row_id.tolist()
    assert np.isfinite(run['output'][['map_x','map_y']].to_numpy()).all()
    assert run['summaries'].documents.sum()==len(frame)
    if run['silhouette'] is not None: assert -1<=run['silhouette']<=1
    assert run['output'].cluster.isin(run['summaries'].cluster).all()


def test_sparse_kmeans_search_assignment_and_k_sweep(frame):
    run=cluster_documents(frame,CleaningConfig(),{},k=4,reduce=False)
    assert sparse.issparse(run['representation'])
    assert not similar_documents(run,'refund payment invoice').empty
    assert similar_documents(run,'zxqvblarp').empty
    result=assign_documents(run,['refund payment invoice','zxqvblarp',''])
    assert pd.notna(result.cluster.iloc[0])
    assert result.cluster.iloc[1:].isna().all()
    labels=run['labels'].copy()
    sweep=sweep_k(run,4)
    assert sweep.k.tolist()==[2,3,4]
    np.testing.assert_array_equal(labels,run['labels'])


def test_degenerate_scores_and_invalid_cluster_counts(frame):
    assert valid_silhouette(np.ones((5,2)),np.zeros(5))[0] is None
    assert valid_silhouette(np.ones((5,2)),np.full(5,-1))[0] is None
    with pytest.raises(ValueError,match='number of clusters'):
        cluster_documents(frame,CleaningConfig(),{},k=len(frame))
    run=cluster_documents(frame,CleaningConfig(),{},algorithm='Agglomerative')
    with pytest.raises(ValueError,match='requires a fitted K-Means'):
        assign_documents(run,['new text'])
