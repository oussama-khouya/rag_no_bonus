from typing import List, Tuple
from pathlib import Path
import re
import os
from src.chunking import chunk, chunk_file, read_file
from tqdm import tqdm
import pickle


INDEXED_EXTENSIONS = {".py", ".txt", ".md"}
INDEX_DIR = "data/processed"
INDEX_FILE = "index.pkl"

# Common English filler words that add noise to BM25 scores
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "of", "on", "or", "that",
    "the", "this", "to", "use", "using", "what", "when", "where", "which",
    "with",
}


# collect all files return a list of path string
def _collect_files(corpus_dir: str) -> List[str]:
    """Walk corpus_dir and return sorted paths of indexable files.

    Args:
        corpus_dir: Root directory to walk.

    Returns:
        Sorted list of file paths.
    """
    return sorted(
        str(p)
        for p in Path(corpus_dir).rglob("*")
        if p.is_file() and p.suffix.lower() in INDEXED_EXTENSIONS
    )


# we tokenize the text return list of tokens
# ["hello", "user_name" ,"user", "name", "123"] for each chunk
def tokenize(text: str) -> List[str]:
    """Tokenize text for BM25 search.

    Lowercases, extracts words, and splits snake_case identifiers.

    Args:
        text: Text to tokenize.

    Returns:
        List of tokens.
    """
    # Lowercase first so words like "OpenAI" / "vLLM" stay whole
    raw_tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())

    tokens: List[str] = []
    for token in raw_tokens:
        if token not in STOPWORDS:
            tokens.append(token)

        # Split snake_case: "my_function" -> ["my", "function"]
        if "_" in token:
            parts = [p for p in token.split("_") if p and p not in STOPWORDS]
            if len(parts) > 1:
                tokens.extend(parts)

    return tokens


# tuple( list(chunks), [ [tokens of each chunk],[]])
def build_index(
    corpus_dir: str, max_chunk_size: int
) -> Tuple[List[chunk], List[List[str]]]:
    """Build the search index from a corpus directory.

    Args:
        corpus_dir: Path to the corpus (e.g. "data/raw").
        max_chunk_size: Maximum chunk size in characters.

    Returns:
        Tuple of (chunks, tokenized_corpus).
    """
    files = _collect_files(corpus_dir)
    print(f"Found {len(files)} files to index.")

    all_chunks: List[chunk] = []
    for file_path in tqdm(files, desc="Chunking files"):
        text_file = read_file(file_path)
        if text_file.strip():
            all_chunks.extend(chunk_file(file_path, text_file, max_chunk_size))

    print(f"Created {len(all_chunks)} chunks.")

    # Tokenize each chunk (text + file path parts for better matching)
    tokenized: List[List[str]] = []
    for file_path, _start, _end, text in tqdm(
        all_chunks, desc="Tokenizing chunks"
    ):
        path_text = " ".join(Path(file_path).parts)
        tokens = tokenize(text) + tokenize(path_text)
        tokenized.append(tokens)

    return all_chunks, tokenized


# create the dir and save the chunks and tokenized into pickle
def save_index(
    chunks: List[chunk],
    tokenized: List[List[str]],
    index_dir: str = INDEX_DIR,
) -> None:
    """Save the index to disk as a pickle file.

    Args:
        chunks: List of Chunk tuples.
        tokenized: Tokenized corpus for BM25.
        index_dir: Directory to save the index in.
    """
    os.makedirs(index_dir, exist_ok=True)
    path = os.path.join(index_dir, INDEX_FILE)
    with open(path, "wb") as f:
        pickle.dump({"chunks": chunks, "tokenized": tokenized}, f)
    print(f"Index saved to {path}")


# this load the index from the pickle file
def load_index(
    index_dir: str = INDEX_DIR,
) -> Tuple[List[chunk], List[List[str]]]:
    """Load the index from disk.

    Args:
        index_dir: Directory containing the index file.

    Returns:
        Tuple of (chunks, tokenized_corpus).

    Raises:
        FileNotFoundError: If the index file does not exist.
    """
    path = os.path.join(index_dir, INDEX_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Index not found at {path}. Run 'index' first."
        )
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["chunks"], data["tokenized"]


# call all other functions:
# build the index (chunks, tokenized) and save it into pickle
def run_index(
    corpus_dir: str = "data/raw", max_chunk_size: int = 2000
) -> None:
    """Ingest corpus directory and save index under data/processed/.

    Args:
        corpus_dir: Directory containing raw files.
        max_chunk_size: Maximum chunk size in characters.
    """
    if not os.path.isdir(corpus_dir):
        print(f"Error: corpus directory '{corpus_dir}' not found.")
        return
    try:
        chunks, tokenized = build_index(corpus_dir, max_chunk_size)
        save_index(chunks, tokenized)
        print("Ingestion complete! Indices saved under data/processed/")
    except Exception as e:
        print(f"Error during indexing: {e}")
