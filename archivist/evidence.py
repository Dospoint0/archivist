"""Direct evidence selection with CPU readers and a single borrowed Qwen handle.

Index: _load_reader, _proposal, _shortlist, _margin, _choose, EvidenceSelector.
"""
from __future__ import annotations

import math
import re
import weakref
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from archivist.runtime import VerifiedArtifact, _revalidate


def _load_reader(files: tuple[VerifiedArtifact, ...], name: str):
    """In verified files. Load a CPU reader from only pinned descriptors, closing them on exit."""
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    with TemporaryDirectory() as folder, ExitStack() as stack:
        for file in files:
            path = Path(file.artifact.path)
            if path.parent.name == name:
                _, fd, _ = stack.enter_context(_revalidate(file))
                (Path(folder) / path.name).symlink_to(f"/proc/self/fd/{fd}")
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        model = AutoModelForQuestionAnswering.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        )
        return tokenizer, model.cpu().eval()


def _proposal(question, texts, tokenizer, model):
    """In ranked texts. Out positive one-based passage ID and source span, or zero for CLS."""
    batch = tokenizer([question] * len(texts), list(texts), max_length=384, stride=96,
                      truncation="only_second", padding=True, return_offsets_mapping=True,
                      return_overflowing_tokens=True, return_tensors="pt")
    offsets = batch.pop("offset_mapping").tolist()
    indices = batch.pop("overflow_to_sample_mapping").tolist()
    output = model(**batch)
    candidates = []
    for k, idx in enumerate(indices):
        start = output.start_logits[k].tolist()
        end = output.end_logits[k].tolist()
        valid = [i for i, segment in enumerate(batch.sequence_ids(k))
                 if segment == 1 and offsets[k][i][1] > offsets[k][i][0]]
        if valid:
            candidates.append(max(
                (start[i] + end[j] - start[0] - end[0], idx + 1, offsets[k][i][0], offsets[k][j][1])
                for pos, i in enumerate(valid) for j in valid[pos:pos + 30]
            ))
    if not candidates:
        return 0, ""
    margin, number, x, y = max(candidates)
    if not math.isfinite(margin):
        raise ValueError("non-finite reader margin")
    return (number, texts[number - 1][x:y]) if margin > 0 else (0, "")


def _shortlist(llama, question, texts, hint):
    """In disagreeing proposals. Out valid IDs from the wide review. Reject malformed replies."""
    context = "\n".join(f"[{i}] {text}" for i, text in enumerate(texts, 1))
    prompt = ("<|im_start|>system\nUse only the exact event requested. A reader suggestion may be wrong. "
              "Select every excerpt needed to answer the question, including premises from separate notes. "
              "Return only the minimal list of excerpt numbers separated by commas. No explanation or answer. "
              "If information is missing return 0 alone.<|im_end|>\n"
              f"<|im_start|>user\n{context}\nReader suggestion: {hint}\n"
              f"Question: {question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    if len(llama.tokenize(prompt.encode(), special=True)) > 3584:
        raise ValueError("review exceeds input budget")
    choice = llama.create_completion(prompt, temperature=0, seed=42, max_tokens=80,
                                     stop=["<|im_end|>", "<|endoftext|>"])["choices"][0]
    text = choice["text"].strip()
    body = r"[1-9][0-9]*"
    sequence = rf"{body}(?:\s*,\s*{body})*"
    if choice["finish_reason"] != "stop" or not re.fullmatch(
        rf"{sequence}|\[{sequence}\]|\[{body}\](?:\s*,?\s*\[{body}\])*", text
    ):
        return []
    ids = list(map(int, re.findall(body, text)))
    return ids if max(ids) <= len(texts) and len(ids) == len(set(ids)) else []


def _margin(llama, instruction: str) -> float:
    """In binary prompt. Out 1 minus 0 logit. Reset context and reject tokenizer or score drift."""
    from llama_cpp import llama_get_logits_ith

    prompt = (f"<|im_start|>user\n{instruction}<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n\n</think>\n\n").encode()
    tokens = llama.tokenize(prompt, special=True)
    if len(tokens) > 3584:
        raise ValueError("support check exceeds input budget")
    for digit, token in [(b"0", 15), (b"1", 16)]:
        if (llama.tokenize(prompt + digit, special=True) != tokens + [token]
                or llama.detokenize([token]) != digit):
            raise ValueError("unexpected Qwen option token")
    llama.reset()
    try:
        llama.eval(tokens)
        scores = llama_get_logits_ith(llama.ctx, -1)
        margin = float(scores[16]) - float(scores[15])
        if not math.isfinite(margin):
            raise ValueError("invalid next-token logits")
        return margin
    finally:
        llama.reset()


def _choose(llama, question, texts, tiny, primary):
    """In reader proposals. Out checked passage ID or zero using the measured qwen_all_check order."""
    number, phrase = tiny
    if not number or not primary:
        return 0
    if number != primary:
        ids = _shortlist(llama, question, texts, f"[{number}] {phrase}")
        number = next((n for n in (primary, number) if n in ids), 0)
        if not number:
            return 0
    prompt = (f"Notes:\n{texts[number - 1]}\nUser question: {question}\n"
              "Does the note directly support an answer to the requested detail for the exact "
              "event or subject? A related topic is insufficient. Respond only 1 for yes or 0 for no.")
    return number if _margin(llama, prompt) > 0 else 0


class EvidenceSelector:
    def __init__(self, files: tuple[VerifiedArtifact, ...]):
        """In pinned artifacts. Keep CPU models lazy so sync never opens them."""
        self.files = files
        self.readers = None
        self.checked = None

    def select(self, llama: Any, question: str, texts: tuple[str, ...]) -> int:
        """In borrowed Qwen and indexed text. Out passage ID or zero, guarding control tokens."""
        import torch

        if not texts or any("<|" in text for text in (question, *texts)):
            return 0
        if self.readers is None:
            self.readers = tuple(_load_reader(self.files, name) for name in (
                "tinyroberta-squad2", "deberta-v3-base-squad2",
            ))
        previous = torch.get_num_threads()
        try:
            torch.set_num_threads(4)
            with torch.inference_mode():
                tiny, primary = (_proposal(question, texts, *reader) for reader in self.readers)
        finally:
            torch.set_num_threads(previous)
        if not tiny[0] or not primary[0]:
            return 0
        if self.checked is None or self.checked() is not llama:
            if not _margin(llama, "Return only 0") < 0 < _margin(llama, "Return only 1"):
                raise ValueError("failed Qwen binary direction controls")
            self.checked = weakref.ref(llama)
        return _choose(llama, question, texts, tiny, primary[0])
