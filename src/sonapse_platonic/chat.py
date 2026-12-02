"""Local conversational demonstrator: confidence-aware specialist routing.

HONEST SCOPE: this is NOT a generative language model. No compatible local LM with a located
tokenizer/vocabulary was found in the central banks (see reports/RESEARCH_MATRIX.md: Omega-Chat,
SUPERMIX-ANTIPODE). The demonstrator routes each turn to specialists:
  * math      - exact arithmetic via a restricted AST evaluator
  * evidence  - TF-IDF retrieval over central research reports + this repo's results
  * collective- runs the genuine SUPERMIX-central MoE and aligned local models on a 16-d vector
  * memory    - recalls earlier turns of the session
and falls back to "I don't know" below a confidence threshold."""
from __future__ import annotations

import ast
import math
import operator as op
import re
from pathlib import Path
from typing import List, Tuple

import numpy as np

_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow,
        ast.USub: op.neg, ast.UAdd: op.pos, ast.Mod: op.mod, ast.FloorDiv: op.floordiv}
_FUN = {"sqrt": math.sqrt, "log": math.log, "exp": math.exp, "sin": math.sin, "cos": math.cos}


def safe_eval(expr: str) -> float:
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUN and len(n.args) == 1:
            return _FUN[n.func.id](ev(n.args[0]))
        raise ValueError("unsupported expression")
    return ev(ast.parse(expr, mode="eval"))


class Retriever:
    def __init__(self, paths: List[Path]):
        self.chunks: List[Tuple[str, str]] = []
        for p in paths:
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for para in re.split(r"\n\s*\n", txt):
                para = para.strip()
                if 40 < len(para) < 1500:
                    self.chunks.append((p.name, para))
        self.vocab = {}
        docs = [self._tok(c) for _, c in self.chunks]
        for d in docs:
            for w in set(d):
                self.vocab[w] = self.vocab.get(w, 0) + 1
        self.N = max(len(docs), 1)
        self.vecs = [self._vec(d) for d in docs]

    @staticmethod
    def _tok(s):
        return re.findall(r"[a-z0-9]+", s.lower())

    def _vec(self, toks):
        v = {}
        for w in toks:
            v[w] = v.get(w, 0) + 1
        for w in v:
            v[w] *= math.log((1 + self.N) / (1 + self.vocab.get(w, 0)))
        n = math.sqrt(sum(x * x for x in v.values())) or 1
        return {w: x / n for w, x in v.items()}

    def query(self, q, k=2):
        qv = self._vec(self._tok(q))
        sc = [(sum(qv.get(w, 0) * x for w, x in v.items()), i) for i, v in enumerate(self.vecs)]
        sc.sort(reverse=True)
        return [(s, *self.chunks[i]) for s, i in sc[:k]]


class ChatAgent:
    def __init__(self, threshold=0.12):
        from . import integration as I
        root = Path(__file__).resolve().parents[2]
        docs = list((root / "reports").glob("*.md")) + [I.KJK_ROOT / "SONAPSE-central/research/SCIENTIFIC_REPORT_all.md",
                                                       I.KJK_ROOT / "SONAPSE-central/research/mechanism_selection_matrix.md"]
        self.ret = Retriever(docs)
        self.threshold = threshold
        self.history: List[Tuple[str, str]] = []
        self._moe = None

    def collective(self, vec):
        import torch
        from . import integration as I
        if self._moe is None:
            ref = [r for r in I.central_moe_teachers() if r.seed == 42][-1]
            self._moe = (ref, I.load_central_moe(ref))
        ref, m = self._moe
        with torch.no_grad():
            p = torch.softmax(m(torch.tensor([vec], dtype=torch.float32)), -1)[0]
        return int(p.argmax()), float(p.max()), ref.sha256[:12]

    def respond(self, msg: str) -> Tuple[str, str, float]:
        m = msg.strip()
        route, conf, ans = "fallback", 0.0, "I don't know - no specialist is confident enough."
        nums = re.findall(r"-?\d+(?:\.\d+)?", m)
        if re.search(r"(what did i|earlier|before) (say|ask)", m.lower()) and self.history:
            route, conf, ans = "memory", 1.0, "Earlier you said: " + " | ".join(h[0] for h in self.history[-3:])
        elif re.fullmatch(r"[\d\s\.\+\-\*/\(\)%a-z,\^]*", m.lower().replace("what is", "").replace("?", "")) and re.search(r"\d", m) \
                and len(nums) < 16:
            expr = m.lower().replace("what is", "").replace("?", "").replace("^", "**").strip()
            try:
                route, conf, ans = "math", 1.0, f"{expr} = {safe_eval(expr):.10g}"
            except Exception:
                pass
        if route == "fallback" and len(nums) == 16:
            cls, p, sha = self.collective([float(x) for x in nums])
            route, conf, ans = "collective", p, (f"Genuine SUPERMIX-central MoE (sha {sha}) assigns class {cls} with p={p:.2f}."
                                                 + ("" if p >= 0.5 else " Low confidence."))
        if route == "fallback":
            hits = self.ret.query(m)
            if hits and hits[0][0] >= self.threshold:
                s, src, txt = hits[0]
                route, conf, ans = "evidence", s, f"[{src}] {txt[:600]}"
        self.history.append((m, ans))
        return ans, route, conf


def repl():
    a = ChatAgent()
    print("SONAPSE-PLATONIC specialist chat (non-generative). Ctrl+C to exit.")
    while True:
        try:
            q = input("> ")
        except (EOFError, KeyboardInterrupt):
            break
        ans, route, conf = a.respond(q)
        print(f"[{route} {conf:.2f}] {ans}")
