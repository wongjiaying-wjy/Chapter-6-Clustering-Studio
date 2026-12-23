"""Deterministic Unicode text preparation and train-only feature extraction."""
from dataclasses import dataclass
import hashlib
import json
import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import StandardScaler


MALAY_STOP_WORDS = frozenset("ada adalah agar akan aku anda apabila atau bagi bahawa dalam dan dari daripada dengan di dia ia ialah ini itu juga jika kami kamu ke kepada kerana kita lagi lebih maka mereka oleh pada sebagai sahaja saya sebab serta sudah supaya telah tentang tersebut tidak untuk yang".split())


@dataclass(frozen=True)
class CleaningConfig:
    lowercase: bool = True
    remove_urls: bool = True
    remove_numbers: bool = False
    stopwords: str = "English"
    custom_stopwords: tuple = ()
    min_token_length: int = 2


def clean_text(value, config=None):
    config = config or CleaningConfig()
    text = "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)
    if config.lowercase:
        text = text.lower()
    if config.remove_urls:
        text = re.sub(r"https?://\S+|www\.\S+", " ", text, flags=re.I)
    if config.remove_numbers:
        text = re.sub(r"\d+", " ", text)
    tokens = re.findall(r"[^\W_]+(?:'[^\W_]+)?", text, flags=re.UNICODE)
    stop = set(config.custom_stopwords)
    if config.stopwords in ("English", "English + Malay"):
        stop.update(ENGLISH_STOP_WORDS)
    if config.stopwords in ("Malay", "English + Malay"):
        stop.update(MALAY_STOP_WORDS)
    return " ".join(t for t in tokens if len(t) >= config.min_token_length and t.lower() not in stop)


class TextFeatures(BaseEstimator, TransformerMixin):
    """Keep vocabulary, IDF and optional numeric scaling inside a Pipeline."""
    def __init__(self, cleaning=None, max_features=5000, ngram_max=2, min_df=1,
                 extra_features=False, numeric_weight=0.15):
        self.cleaning = cleaning
        self.max_features = max_features
        self.ngram_max = ngram_max
        self.min_df = min_df
        self.extra_features = extra_features
        self.numeric_weight = numeric_weight

    def _clean(self, texts):
        return [clean_text(x, self.cleaning) for x in texts]

    @staticmethod
    def _numeric(texts):
        return np.log1p(np.array([[len(str(t)), sum(c in "!.,;?:" for c in str(t))]
                                for t in texts], dtype=float))

    def fit(self, X, y=None):
        texts = list(X)
        self.vectorizer_ = TfidfVectorizer(
            max_features=self.max_features, ngram_range=(1, self.ngram_max),
            min_df=self.min_df, sublinear_tf=True, lowercase=False,
            token_pattern=r"(?u)\b\w[\w']*\b", dtype=np.float64)
        self.vectorizer_.fit(self._clean(texts))
        if self.extra_features:
            self.scaler_ = StandardScaler(with_mean=False).fit(self._numeric(texts))
        return self

    def transform(self, X):
        texts = list(X)
        matrix = self.vectorizer_.transform(self._clean(texts)).tocsr()
        if self.extra_features:
            extra = self.scaler_.transform(self._numeric(texts)) * self.numeric_weight
            matrix = hstack([matrix, csr_matrix(extra)], format="csr")
        return matrix

    def get_feature_names_out(self, input_features=None):
        names = self.vectorizer_.get_feature_names_out()
        if self.extra_features:
            names = np.append(names, ["[log length]", "[log punctuation]"])
        return names


def prepare_frame(frame, text_col, label_col=None, cleaning=None):
    if text_col not in frame or (label_col is not None and label_col not in frame):
        raise ValueError("Choose columns that exist in the uploaded dataset.")
    if label_col == text_col:
        raise ValueError("Text and target label must use different columns.")
    if len(frame) > 20000:
        raise ValueError("This interactive workspace accepts up to 20,000 rows. Upload a smaller sample.")
    valid = frame[text_col].notna()
    if label_col is not None:
        valid &= frame[label_col].notna()
    work = frame.loc[valid].copy()
    positions = np.flatnonzero(valid.to_numpy())
    out = pd.DataFrame({"row_id": positions + 1, "text": work[text_col].astype(str).str.strip().values})
    if label_col is not None:
        out["label"] = work[label_col].astype(str).str.strip().values
    out["clean_text"] = out.text.map(lambda t: clean_text(t, cleaning))
    good = out.clean_text.str.len().gt(0)
    if label_col is not None:
        good &= out.label.str.len().gt(0)
    before = len(out)
    out = out.loc[good].copy()
    if label_col is not None and len(out):
        conflicts = out.groupby("clean_text").label.nunique()
        if conflicts.gt(1).any():
            raise ValueError(f"{int(conflicts.gt(1).sum())} cleaned texts have conflicting labels. Correct those labels before training.")
    duplicates = int(out.duplicated("clean_text").sum())
    out = out.drop_duplicates("clean_text").reset_index(drop=True)
    audit = {"input_rows": len(frame), "missing_rows": int((~valid).sum()),
             "empty_rows": before - int(good.sum()), "duplicate_rows": duplicates,
             "usable_rows": len(out)}
    if out.empty:
        raise ValueError("No usable text remains. Check your columns and cleaning options.")
    return out, audit


def fingerprint(frame, config=None):
    raw = pd.util.hash_pandas_object(frame, index=True).values.tobytes()
    return hashlib.sha256(raw + repr(config).encode()).hexdigest()


def term_frequencies(texts, limit=25):
    counts = Counter(" ".join(str(t) for t in texts).split())
    return pd.DataFrame(counts.most_common(limit), columns=["term", "count"])


def json_bytes(value):
    return json.dumps(value, indent=2, ensure_ascii=False, default=str, allow_nan=False).encode("utf-8")
