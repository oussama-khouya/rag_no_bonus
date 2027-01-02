"""CLI entry point for the RAG pipeline.

All commands are invoked as: uv run python -m src <command> [options]
Built with Python Fire.
"""
import sys

import fire

from src.answer_generation import generate_answer, run_answer_dataset
from src.evaluation import run_evaluate
from src.indexing import load_index, run_index
from src.retriever import build_bm25, run_search_dataset, search

# we use a fire module from google that let us  build cli auto
# we just make a class and each method inside that calss
# can become a command line


class CLI:
    """RAG against the machine CLI commands."""

    # uv run python -m src index
    # uv run python -m src index --max_chunk_size=1000 override it
    def index(self, max_chunk_size: int = 2000) -> None:
        """Ingest data/raw/ and build the index under data/processed/.

        Args:
            max_chunk_size: Maximum chunk size in characters.
        """
        run_index("data/raw", max_chunk_size)

    def search(self, query: str, k: int = 10) -> None:
        """Return the top-k sources for a single query.

        Args:
            query: The search query string.
            k: Number of results to return.
        """
        try:
            chunks, tokenized = load_index()
            bm25 = build_bm25(tokenized)
            results = search(query, chunks, bm25, k)
            if not results:
                print("No results found.")
                return
            for s in results:
                print(
                    f"{s.file_path} "
                    f"[{s.first_character_index}:{s.last_character_index}]"
                )
        except Exception as e:
            print(f"Error during search: {e}")

    # uv run python -m src search_dataset data/questions.json
    def search_dataset(
        self,
        dataset_path: str,
        k: int = 10,
        save_directory: str = "data/output/search_results",
    ) -> None:
        """Run search over a whole dataset and write a StudentSearchResults JSON.

        Args:
            dataset_path: Path to dataset JSON file.
            k: Number of results per question.
            save_directory: Output directory for results.
        """
        run_search_dataset(dataset_path, k, save_directory)

    def answer(self, query: str, k: int = 10) -> None:
        """Answer a single query using retrieved context.

        Args:
            query: The question to answer.
            k: Number of sources to retrieve.
        """
        try:
            chunks, tokenized = load_index()
            bm25 = build_bm25(tokenized)
            sources = search(query, chunks, bm25, k)
            print(generate_answer(query, sources))
        except Exception as e:
            print(f"Error during answer: {e}")

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
    ) -> None:
        """Generate answers for a dataset, producing StudentSearchResultsAndAnswer.

        Args:
            student_search_results_path: Path to StudentSearchResults JSON.
            save_directory: Output directory for results.
        """
        run_answer_dataset(student_search_results_path, save_directory)

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        """Report recall@k against a ground-truth dataset.

        Args:
            student_search_results_path: Path to StudentSearchResults JSON.
            dataset_path: Path to ground-truth dataset JSON.
        """
        run_evaluate(student_search_results_path, dataset_path)

    # SEMANTIC INDEXING
    def index_semantic(self) -> None:
        """Build semantic embeddings tensor under data/processed/embeddings.pt """
        try:
            from src.semantic import run_semantic_index

            run_semantic_index()
        except Exception as e:
            print(f"Error during semantic indexing: {e}")

    def search_semantic(self, query: str, k: int = 10) -> None:
        """Return top-k sources using semantic embeddings """
        try:
            from src.semantic import semantic_search

            results = semantic_search(query, k)
            if not results:
                print("No results found.")
                return
            for s in results:
                print(
                    f"{s.file_path} "
                    f"[{s.first_character_index}:{s.last_character_index}]"
                )
        except Exception as e:
            print(f"Error during semantic search: {e}")

    # SEARCH HYBRID
    def search_hybrid(self, query: str, k: int = 10) -> None:
        """Return top-k sources combining BM25 and semantic rankings (BONUS 2)."""
        try:
            from src.hybrid import hybrid_search

            results = hybrid_search(query, k)
            if not results:
                print("No results found.")
                return
            for s in results:
                print(
                    f"{s.file_path} "
                    f"[{s.first_character_index}:{s.last_character_index}]"
                )
        except Exception as e:
            print(f"Error during hybrid search: {e}")


def main() -> None:
    """Entry point for the CLI."""
    try:
        fire.Fire(CLI)
    except SystemExit:
        pass
    except (KeyboardInterrupt, EOFError):
        print("\nInterrupted by user. Exiting.")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
