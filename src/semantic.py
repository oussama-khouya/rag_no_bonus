"""BONUS 1: Semantic embeddings using sentence-transformers and PyTorch tensors.

Encodes all chunks once with all-MiniLM-L6-v2 and saves them to
data/processed/embeddings.pt. At search time, encodes the query and
scores every chunk using model.similarity().
"""
import os
from typing import List, Optional

import torch

from src.chunking import chunk
from src.models import MinimalSource

EMBED_MODEL_PATH = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDINGS_PATH = "data/processed/embeddings.pt"

# Lazy-loaded so BM25 commands don't wait for the model to load
_embed_model: Optional[object] = None

# we load the model one time and use it multiple times


def _load_embed_model() -> object:
    """Load the SentenceTransformer model on CPU."""
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer

        print(f"Loading embedding model {EMBED_MODEL_PATH}...")
        # Runs on CPU
        _embed_model = SentenceTransformer(EMBED_MODEL_PATH, device="cpu")
        _embed_model.max_seq_length = 512
    return _embed_model


# this load the vector embedding tensor from the disk that we already embeded
def load_embeddings() -> Optional[torch.Tensor]:
    """Load saved chunk embeddings tensor from disk."""
    if not os.path.exists(EMBEDDINGS_PATH):
        return None
    # weights_only=True only loads raw tensor data (not arbitrary pickled Python objects),
    # so it is safer against executing malicious code
    tensor: torch.Tensor = torch.load(EMBEDDINGS_PATH, weights_only=True)
    return tensor


# build the doc embedding and save then into processed/embeddings.pt
def build_embeddings(chunks: List[chunk]) -> None:
    """Encode all chunks with encode_document() and save embeddings.pt.

    Args:
        chunks: All indexed chunks.
    """
    model = _load_embed_model()
    texts = [c[3] for c in chunks]

    # Encode all chunks into a PyTorch tensor
    embeddings: torch.Tensor = model.encode_document(  # type: ignore[attr-defined]
        texts,
        batch_size=32,
        convert_to_tensor=True,
        show_progress_bar=True,
    )

    # we just wanna check or create the dir name and save the tensor embeddings
    os.makedirs(os.path.dirname(EMBEDDINGS_PATH), exist_ok=True)
    torch.save(embeddings, EMBEDDINGS_PATH)
    print(f"Embeddings saved to {EMBEDDINGS_PATH}")


def semantic_similarity_scores(query: str, embeddings: torch.Tensor) -> torch.Tensor:
    """Encode query with encode_query() and score using similarity()."""
    model = _load_embed_model()
    query_embedding = model.encode_query(  # type: ignore[attr-defined]
        query,
        convert_to_tensor=True,
    )
    similarities: torch.Tensor = model.similarity(  # type: ignore[attr-defined]
        query_embedding, embeddings
    )[0]
    return similarities


# BONUS 1: Standalone helpers so mandatory indexing.py and retriever.py stay untouched
def run_semantic_index() -> None:
    """Build embeddings.pt from the chunks already saved in index.pkl (BONUS 1)."""
    from src.indexing import load_index

    chunks, _tokenized = load_index()
    build_embeddings(chunks)


def semantic_search(query: str, k: int = 10) -> List[MinimalSource]:
    """Return top-k MinimalSource matches using embeddings.pt."""
    from src.indexing import load_index

    if k <= 0 or not query.strip():
        return []

    chunks, _tokenized = load_index()
    embeddings = load_embeddings()
    if embeddings is None or len(embeddings) != len(chunks):
        raise FileNotFoundError(
            "Semantic embeddings missing or outdated. "
            "Run 'uv run python -m src index_semantic' first."
        )

    scores = semantic_similarity_scores(query, embeddings)
    top_k = min(k, len(chunks))
    top_indices = torch.topk(scores, k=top_k).indices.tolist()
    return [
        MinimalSource(
            file_path=chunks[i][0],
            first_character_index=chunks[i][1],
            last_character_index=chunks[i][2],
        )
        for i in top_indices
    ]
