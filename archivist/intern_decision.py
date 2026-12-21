"""Text-only yes/no scoring for the pinned Intern-Decision-4B GGUF, without remote code."""
import ast
import hashlib
import json
import math

HASHES = {
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    "inference.py": "c904e2c67ca0775621a22375ee373d2ba30b52117cda870c6c9ef74143b29863",
    "tokenizer.json": "94a639c4b33b192cc5a22cd3d7f0aaf6d97efa9577957a0382b55292ca4f0f00",
    "tokenizer_config.json": "f26d55ed6da1fc0de69fbaefae7b855f762e36d0052c05f4fdec312f72a22ae1",
}


def template(folder):
    """In verified official files. Read only the system prompt literal and local tokenizer."""
    from transformers import AutoTokenizer

    for name, digest in HASHES.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected Intern file {name}")
    lines = (folder / "inference.py").read_text().splitlines()
    system, = [ast.literal_eval(line.split("=", 1)[1].strip()) for line in lines if line.startswith("SYSTEM_PROMPT =")]
    return system, AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)


def render(system, tokenizer, state, question):
    """In a text-only binary task. Out the official one-field schema with a reserved decision marker."""
    user = ("Return one answer for every field using the supplied answer symbols.\n\n"
            f"## State\n{json.dumps(state, ensure_ascii=False)}\n## Decision schema\nsupport: {question}\n"
            "    A = no: The answer is no (negative, or disagree with the claim).\n"
            "    B = yes: The answer is yes (affirmative, or align with the claim).")
    if "<decision>" in user:
        raise ValueError("Reserved marker in input")
    messages = [dict(role="system", content=system), dict(role="user", content=user),
                dict(role="assistant", content=json.dumps({"support": "<decision>"}, indent=4))]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False,
                                         enable_thinking=False, add_vision_id=True)


class InternScorer:
    def __init__(self, llama, folder):
        """In loaded GGUF and local assets. Validate option symbols and reject reversed controls."""
        self.llama = llama
        self.system, self.tokenizer = template(folder)
        self.tokens = {}
        for symbol in ("A", "B", "<decision>"):
            token, = self.tokenizer.encode(symbol, add_special_tokens=False)
            self.tokens[symbol] = token
        self.controls = [self.decide("The door is open.", f"Is the door {word}?")
                         for word in ("closed", "open")]
        if not self.controls[0]["margin"] < 0 < self.controls[1]["margin"]:
            raise ValueError("Intern direction controls failed")

    def decide(self, state, question):
        """In evidence and question. Return raw yes-minus-no logits before the marker, rejecting token drift."""
        from llama_cpp import llama_get_logits_ith

        text = render(self.system, self.tokenizer, state, question)
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        ll = self.llama
        if ll.tokenize(text.encode(), add_bos=False, special=True) != ids:
            raise ValueError("Intern tokenizer mismatch")
        marker = self.tokens["<decision>"]
        if ids.count(marker) != 1 or len(ids) > 3584:
            raise ValueError("Invalid Intern input")
        prefix = ids[:ids.index(marker)]
        ll.reset()
        ll.eval(prefix)
        scores = llama_get_logits_ith(ll.ctx, -1)
        no, yes = float(scores[self.tokens["A"]]), float(scores[self.tokens["B"]])
        if not math.isfinite(yes - no):
            raise ValueError("Nonfinite Intern margin")
        return dict(tokens=len(prefix), no=no, yes=yes, margin=yes-no)
