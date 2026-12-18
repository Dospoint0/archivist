"""Matched selectors for the installed Qwen3.5 weights.

Index: presentation, choose_ids, BinaryScorer, options, select.
"""
import hashlib
import json
import math
from time import perf_counter_ns

from scripts.evidence_trace import resolve

CAP = 3
MIN_TOP = 0.08
MIN_ITEM = 0.04
METHODS = ("draft", "score", "ids", "options")
SYSTEM = (
    "Choose up to three distinct excerpt letters that together answer the question. "
    "Include each necessary premise. Check speaker, negation, quantities and dates. "
    "If evidence is insufficient choose an empty list. Return JSON only."
)


def presentation(pool, qid, number):
    """In canonical pool and pass. Out deterministic shared permutation, avoiding accidental identity."""
    if number != 3 or len(pool) < 2:
        return pool
    order = sorted(pool, key=lambda r: hashlib.sha256(f'{qid}:{r["id"]}'.encode()).digest())
    return order if order != pool else order[1:] + order[:1]


def choose_ids(model, question, pool, order, trace):
    """In displayed excerpts. Out stable IDs or abstention. Retain malformed responses as empty selections."""
    letters = {chr(65 + i): r["id"] for i, r in enumerate(pool)}
    reverse = {v: k for k, v in letters.items()}
    user = json.dumps(dict(question=question, excerpts=[
        [reverse[r["id"]], r["text"]] for r in order]), ensure_ascii=False)
    schema = dict(type="object", properties=dict(ids=dict(type="array", maxItems=CAP,
                  items=dict(type="string", enum=list(letters)))), required=["ids"], additionalProperties=False)
    trace.update(letters=letters, input_tokens=model.count_messages(SYSTEM, user))
    if trace["input_tokens"] > 3584:
        raise ValueError("ID prompt exceeds matched input budget")
    raw = trace["raw"] = model.complete_json(SYSTEM, user, schema=schema, max_tokens=64)
    try:
        pairs = json.loads(raw, object_pairs_hook=tuple)
        if isinstance(pairs, tuple) and len(pairs) == 1 and pairs[0][0] == "ids":
            ids = pairs[0][1]
            if isinstance(ids, list) and len(ids) <= CAP and len(set(ids)) == len(ids):
                return [letters[i] for i in ids]
    except (ValueError, TypeError, KeyError, IndexError, RecursionError):
        pass
    return None


class BinaryScorer:
    def __init__(self, llama):
        """In active answer handle. Out checked scorer. Reject absent or reversed next-token access."""
        self.llama = llama
        self.controls = [self.score(f"Return only {i}") for i in (0, 1)]
        if not self.controls[0]["margin"] < 0 < self.controls[1]["margin"]:
            raise ValueError("failed binary direction controls")

    def score(self, instruction):
        """In one decision. Out raw logits and yes-minus-no log odds, rejecting token or context drift."""
        from llama_cpp import llama_get_logits_ith

        ll = self.llama
        prompt = (f"<|im_start|>user\n{instruction}<|im_end|>\n"
                  "<|im_start|>assistant\n<think>\n\n</think>\n\n").encode()
        tokens = ll.tokenize(prompt, special=True)
        if len(tokens) > 3584:
            raise ValueError("option prompt exceeds matched input budget")
        for digit, token in [(b"0", 15), (b"1", 16)]:
            if ll.tokenize(prompt + digit, special=True) != tokens + [token] or ll.detokenize([token]) != digit:
                raise ValueError("unexpected Qwen option token")
        ll.reset()
        ll.eval(tokens)
        scores = llama_get_logits_ith(ll.ctx, -1)
        no, yes = float(scores[15]), float(scores[16])
        ll.reset()
        if not math.isfinite(yes - no):
            raise ValueError("invalid next-token logits")
        return dict(tokens=len(tokens), no=no, yes=yes, margin=yes - no)


def options(scorer, question, order, trace):
    """In independent excerpts. Out contributing IDs gated on a separate selected-set sufficiency test."""
    trace.update(controls=scorer.controls, scores={}, tokens={"0": 15, "1": 16})
    prefix = f"Question: {question}\n"
    suffix = " Respond only 1 for yes or 0 for no."
    for row in order:
        prompt = prefix + "Excerpt: " + row["text"] + "\n"
        scores = trace["scores"][row["id"]] = {}
        scores["relevant"] = scorer.score(prompt + "Is the excerpt relevant to the question?" + suffix)
        scores["contributes"] = scorer.score(prompt + "Does it supply a fact needed for the answer?" + suffix)
    ranked = sorted(trace["scores"].items(), key=lambda pair: -pair[1]["contributes"]["margin"])
    chosen = trace["proposed"] = [k for k, s in ranked if min(v["margin"] for v in s.values()) > 0][:CAP]
    if chosen:
        texts = [row["text"] for row in order if row["id"] in chosen]
        trace["sufficiency"] = scorer.score(prefix + "Evidence: " + json.dumps(texts, ensure_ascii=False)
                                             + "\nCan the question be fully answered from this evidence?" + suffix)
        if trace["sufficiency"]["margin"] <= 0:
            return []
    return chosen


def select(key, question, sources, pool, model, scorer, trace):
    """In frozen excerpts and method. Out exact source slices in trace, never model-supplied text."""
    _, method, number, qid = key
    start = perf_counter_ns()
    order = pool if method == "score" else presentation(pool, qid, number)
    trace.update(order=[r["id"] for r in order], question=question)
    if not pool:
        chosen = None
    elif method == "score":
        chosen = [r["id"] for r in pool[:CAP] if r["score"] >= MIN_ITEM] if pool[0]["score"] >= MIN_TOP else []
    elif method == "ids":
        chosen = choose_ids(model, question, pool, order, trace)
    elif method == "options":
        chosen = options(scorer, question, order, trace)
    else:
        raise ValueError(method)
    trace["selection_ns"] = perf_counter_ns() - start
    outcome = "answer" if chosen else "empty" if chosen is None else "abstain"
    chosen = chosen or []
    quotes = resolve(sources, pool, chosen)
    trace.update(outcome=outcome, chosen=chosen, rejected=[r["id"] for r in pool if r["id"] not in chosen],
                 quotes=quotes, final=dict(outcome=outcome, quotes=quotes))
