"""Generate answers using Qwen/Qwen3-0.6B.

Loads the model and tokenizer once, then generates answers
from retrieved context chunks.
"""
import json
import os
import re
from typing import List, Optional, Tuple

from tqdm import tqdm

from src.chunking import read_file
from src.models import (
    MinimalAnswer,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)

# Lazy-loaded globals so the model is only loaded when needed
# we don't to load it for every question
_model: Optional[object] = None
_tokenizer: Optional[object] = None

MODEL_NAME = "Qwen/Qwen3-0.6B"
MAX_NEW_TOKENS_Gen = 260
MAX_CONTEXT_CHARS = 5222  # how much context text to feed the model
# cause the model have context window limit


# here we load the qwen model and its tokenizer from huggingface_transformers
def _load_model() -> Tuple[object, object]:
    """Load the Qwen3-0.6B model and tokenizer.

    Returns:
        Tuple of (tokenizer, model).
    """
    global _model, _tokenizer
    if _model is not None and _tokenizer is not None:
        return _tokenizer, _model

    # Import here so torch is only loaded when answering
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading model {MODEL_NAME}...")
    _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    _model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype="auto",
    )
    print("Model loaded.")
    return _tokenizer, _model

# read the retriaved chunks thats the context we build ad return


def _build_context(sources: List[MinimalSource]) -> str:
    """Build context text from retrieved sources.

    Reads the original files and extracts the character ranges.
    Stops adding sources once MAX_CONTEXT_CHARS is reached.

    Args:
        sources: List of MinimalSource with file paths and ranges.

    Returns:
        Combined context string.
    """
    context_parts: List[str] = []
    total_len = 0

    for source in sources:
        try:
            file_text = read_file(source.file_path)
            chunk_text = file_text[
                source.first_character_index:source.last_character_index
            ]
        except (FileNotFoundError, OSError):
            continue

        if total_len + len(chunk_text) > MAX_CONTEXT_CHARS:
            break

        header = f"--- Source: {source.file_path} ---\n"
        context_parts.append(header + chunk_text)
        total_len += len(chunk_text) + len(header)

    return "\n\n".join(context_parts)

# the model returns
# <think>
# I should inspect the code.
# The function returns 10.
# </think>
# so we should remove that and let only the answer


def _strip_think_tags(text: str) -> str:
    """Remove <think>...</think> blocks from model output.

    Args:
        text: Raw model output.

    Returns:
        Cleaned text.
    """
    # re.sub(pattern, replacement, text)
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


# it return the answer  for one question
def generate_answer(
    question: str, sources: List[MinimalSource]
) -> str:
    """Generate an answer to a question using retrieved sources.

    Args:
        question: The question to answer.
        sources: Retrieved source locations.

    Returns:
        The generated answer string.
    """
    if not sources:
        return "No sources found."

    context = _build_context(sources)
    if not context.strip():
        return "No sources found."

    tokenizer, model = _load_model()

    # Build chat messages with thinking disabled
    # this is an augementation part btw
    messages = [
        {
            "role": "system",
            "content": (
                "Answer using ONLY the context below. "
                "Be concise and list specific tools, frameworks, or commands "
                "mentioned in the context. "
                "If the answer is not in the context, say I do not know."
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}",
        },
    ]

    # Use the chat template with thinking disabled
    input_text_format = tokenizer.apply_chat_template(  # type: ignore
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    inputs: dict = tokenizer(  # type: ignore
        input_text_format, return_tensors="pt"
    )

    """
    inputs = {
    "input_ids": tensor([[101, 205, 307, 408, 509]]),
    "attention_mask": tensor([[1, 1, 1, 1, 1]])}
    """

    # Generate
    import torch
    # Context manager that temporarily disables gradient calculation in PyTorch
    # since we aren't updating weights, turning it off reduces memory usage
    with torch.no_grad():
        outputs = model.generate(  # type: ignore
            **inputs,  # Python's dictionary unpacking operator.
            max_new_tokens=MAX_NEW_TOKENS_Gen,
            do_sample=False,  # greedy decoding
        )

        """
        outputs generate the next token ids like that through the neural network
        output = [601, 702, 803, 904] token answers id
        """

    # Decode only the new tokens
    # input_ids length tells us where the prompt ends and generated answer begins
    input_len = inputs["input_ids"].shape[1]
    answer_tokens = outputs[0][input_len:]
    answer = tokenizer.decode(  # type: ignore
        answer_tokens, skip_special_tokens=True
    )

    # Clean up any thinking tags
    answer = _strip_think_tags(answer)

    return answer.strip() if answer.strip() else "No answer generated."


# generate an answer for an entire data set of questions from student search results
def run_answer_dataset(
    student_search_results_path: str,
    save_directory: str = "data/output/search_results_and_answer",
) -> None:
    """Generate answers for a dataset from search results.

    Args:
        student_search_results_path: Path to StudentSearchResults JSON.
        save_directory: Directory to save the output JSON.
    """
    if not os.path.exists(student_search_results_path):
        print(f"Error: file not found '{student_search_results_path}'")
        return

    try:
        with open(student_search_results_path, "r", encoding="utf-8") as f:
            search_data = StudentSearchResults.model_validate(json.load(f))
    except Exception as e:
        print(f"Error reading search results: {e}")
        return

    print(f"Loaded {len(search_data.search_results)} questions ...")
    answers = [
        MinimalAnswer(
            question_id=sr.question_id,
            question=sr.question,
            retrieved_sources=sr.retrieved_sources,
            answer=generate_answer(sr.question, sr.retrieved_sources),
        )
        for sr in tqdm(search_data.search_results, desc="Generating answers")
    ]

    output = StudentSearchResultsAndAnswer(
        search_results=answers, k=search_data.k
    )
    os.makedirs(save_directory, exist_ok=True)
    out_file = os.path.join(
        save_directory, os.path.basename(student_search_results_path)
    )
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(output.model_dump_json(indent=2))
    print(f"Saved student_search_results_and_answer to {out_file}")
