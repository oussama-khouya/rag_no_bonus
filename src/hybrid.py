"""BONUS 2: Hybrid retrieval combining BM25 + semantic rankings with RRF.

Lives in its own file so mandatory retriever.py and indexing.py stay untouched.
Formula: score(chunk) = 1 / (60 + rank_bm25) + 1 / (60 + rank_semantic)
We use ranks (0, 1, 2...) instead of raw scores because BM25 and cosine
similarity are on different scales.
"""
from typing import Dict, List

import torch

from src.indexing import load_index, tokenize
from src.models import MinimalSource
from src.retriever import build_bm25
from src.semantic import load_embeddings, semantic_similarity_scores

# standard RRF smoothing constant
RRF_K = 60


def hybrid_search(query: str, k: int = 10) -> List[MinimalSource]:
    """Return top-k MinimalSource matches combining BM25 + semantic.

    Args:
        query: Search query string.
        k: Number of results to return.

    Returns:
        List of MinimalSource objects.
    """
    if k <= 0 or not query.strip():
        return []

    chunks, tokenized = load_index()
    embeddings = load_embeddings()  # as tensor
    if embeddings is None or len(embeddings) != len(chunks):
        raise FileNotFoundError(
            "Semantic embeddings missing or outdated. "
            "Run 'uv run python -m src index_semantic' first."
        )

    # check more candidates than k to increase probability of finding good matches
    pool = min(len(chunks), max(k * 5, 50))

    bm25 = build_bm25(tokenized)
    query_tokens = tokenize(query)
    bm25_scores = bm25.get_scores(query_tokens) if query_tokens else [0.0] * len(chunks)

    # top bm25 indexes from highest score
    bm25_top_index = sorted(
        range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
    )[:pool]

    sem_scores = semantic_similarity_scores(query, embeddings)
    sem_top_index = torch.topk(sem_scores, k=pool).indices.tolist()

    """bm25_top_index = [0, 1, 2, 3, 4]
    sem_top_index  = [3, 0, 4, 1, 2]"""

    # Step 3: add rank points from both lists (rank 0 = 1/60, rank 1 = 1/61...)
    rrf_scores: Dict[int, float] = {}  # {chunk_index : rrf_score}

    # rank is the position of that chunk index inside for ex bm25_top_index
    for rank, idx in enumerate(bm25_top_index):
        if bm25_scores[idx] > 0:
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)

    for rank, idx in enumerate(sem_top_index):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)  # BONUS 2

    # Step 4: sort by combined score (highest first) and return top k
    ranked = sorted(rrf_scores, key=lambda i: rrf_scores[i], reverse=True)[:k]
    return [
        MinimalSource(
            file_path=chunks[i][0],
            first_character_index=chunks[i][1],
            last_character_index=chunks[i][2],
        )
        for i in ranked
    ]
