
import re
import html
import unicodedata

import numpy as np
import pandas as pd


def normalize_query(text):
    """
    Normalize a short synthetic or user-entered
    complaint for the classifiers and retriever.

    This mirrors the lightweight inference
    normalization used in Notebooks 07 and 08.
    """

    text = unicodedata.normalize("NFKC", str(text))
    text = html.unescape(text)

    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[[A-Z_]+\]", " ", text)

    text = text.lower()
    text = text.replace("’", "'")

    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)

    text = re.sub(
        r"\b([a-z]+)n't\b",
        r"\1 not",
        text
    )

    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def predict_components(
    text,
    vectorizer,
    classifier,
    labels,
    thresholds,
):
    """
    Predict multiple NHTSA component labels.

    Scores are model outputs, not calibrated
    probabilities of actual vehicle defects.
    """

    cleaned = normalize_query(text)

    if not cleaned:
        return pd.DataFrame()

    vector = vectorizer.transform([cleaned])

    if vector.nnz == 0:
        return pd.DataFrame()

    scores = classifier.predict_proba(vector)[0]

    thresholds = np.asarray(
        thresholds,
        dtype=float
    )

    assert len(scores) == len(labels)
    assert len(scores) == len(thresholds)

    result = pd.DataFrame({
        "Component": labels,
        "Model Score": scores,
        "Threshold": thresholds,
        "Predicted": scores >= thresholds,
    })

    return result.sort_values(
        "Model Score",
        ascending=False
    ).reset_index(drop=True)


def ranked_search(
    text,
    vectorizer,
    matrix,
    top_k=10,
    allowed_indices=None,
):
    """
    Retrieve the most similar complaint rows.

    Matrix rows must correspond exactly to
    the saved retrieval row mapping.
    """

    cleaned = normalize_query(text)

    if not cleaned:
        return np.array([], dtype=int), np.array([])

    query_vector = vectorizer.transform(
        [cleaned]
    )

    if query_vector.nnz == 0:
        return np.array([], dtype=int), np.array([])

    if query_vector.shape[1] != matrix.shape[1]:
        raise ValueError(
            "Query and retrieval feature dimensions differ."
        )

    # Dense vector of 70K scores, not a
    # 70K x 70K similarity matrix.
    scores = (
        matrix @ query_vector.T
    ).toarray().ravel()

    if allowed_indices is None:

        candidates = np.flatnonzero(
            scores > 0
        )

    else:

        allowed_indices = np.asarray(
            allowed_indices,
            dtype=int
        )

        candidates = allowed_indices[
            scores[allowed_indices] > 0
        ]

    if len(candidates) == 0:
        return np.array([], dtype=int), np.array([])

    # Deterministic ranking:
    # similarity descending, row index ascending.
    order = np.lexsort(
        (candidates, -scores[candidates])
    )

    positions = candidates[order[:top_k]]

    return positions, scores[positions]
