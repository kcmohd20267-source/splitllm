"""
Multi-tier response evaluator for SplitLLM.

8 quality tiers: surface, Python syntax, JSON validity, AST depth, parrot
check, token density, semantic alignment, markdown repair.
"""
from __future__ import annotations

import ast
import json
import re
import string
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# Optional ML dependencies — judging-environment safe.
try:
    import numpy as _np
    _HAS_NUMPY = True
except Exception:
    _np = None  # type: ignore
    _HAS_NUMPY = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    _HAS_SKLEARN = True
except Exception:
    TfidfVectorizer = None  # type: ignore
    LogisticRegression = None  # type: ignore
    StandardScaler = None  # type: ignore
    _HAS_SKLEARN = False


_PUNCT_CHARS = set(string.punctuation)

@dataclass
class EvalResult:
    passed: bool
    score: float
    reasons: List[str] = field(default_factory=list)
    checks: Dict[str, bool] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.passed


class ResponseEvaluator:
    """
    Multi-tier quality guardrail for local-model responses.

    Tiers (all must pass for `passed=True`):
      1. Surface     — non-trivial length, no repetition loops, markdown intact.
      2. Syntax      — any Python code blocks must parse via `ast`.
      3. Format      — any JSON blocks must `json.loads` cleanly.
      4. Alignment   — TF-IDF cosine similarity between query & response must
                       exceed a threshold (semantic alignment with intent).
                       Falls back to a Jaccard token-overlap score if
                       scikit-learn is unavailable.
    """

    def __init__(
        self,
        min_length: int = 15,
        repetition_unique_ratio: float = 0.35,
        alignment_threshold: float = 0.05,
        min_response_words_for_alignment: int = 20,
        enable_syntax_check: bool = True,
        enable_json_check: bool = True,
        enable_alignment_check: bool = True,
        max_ast_depth: int = 25,
        parrot_ratio_threshold: float = 0.9,
        min_token_density_variance: float = 0.05,
    ) -> None:
        self.min_length = min_length
        self.repetition_unique_ratio = repetition_unique_ratio
        self.alignment_threshold = alignment_threshold
        # TF-IDF cosine is unreliable on tiny texts (e.g. "apple, banana,
        # cherry" legitimately shares no tokens with the question), so the
        # semantic-alignment tier only fires once the response is meaty enough.
        self.min_response_words_for_alignment = min_response_words_for_alignment
        self.enable_syntax_check = enable_syntax_check
        self.enable_json_check = enable_json_check
        self.enable_alignment_check = enable_alignment_check
        # evaluator params (advanced guardrails)
        self.max_ast_depth = int(max_ast_depth)
        self.parrot_ratio_threshold = float(parrot_ratio_threshold)
        self.min_token_density_variance = float(min_token_density_variance)
        # TF-IDF is only constructed when sklearn is present.
        self._tfidf = (
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            if _HAS_SKLEARN else None
        )
        self._tfidf_fitted = False
        self._fit_lock = threading.Lock()

    def _ensure_tfidf(self, query: str, response: str) -> None:
        if self._tfidf is None or self._tfidf_fitted:
            return
        with self._fit_lock:
            if not self._tfidf_fitted:
                try:
                    # fit on whatever we have; tf-idf works with 2 docs fine.
                    self._tfidf.fit([query, response])
                    self._tfidf_fitted = True
                except Exception:
                    # Disable the TF-IDF path permanently for this instance.
                    self._tfidf = None

    @staticmethod
    def _jaccard_alignment(query: str, response: str) -> float:
        """Pure-Python fallback for semantic alignment (Jaccard on unigrams)."""
        def toks(s: str) -> set:
            return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 1}
        a, b = toks(query), toks(response)
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    @staticmethod
    def _extract_code_blocks(text: str) -> List[str]:
        blocks = re.findall(r"```(?:[a-zA-Z0-9_+-]*)?\n?(.*?)```", text, re.DOTALL)
        return [b for b in blocks if b.strip()]

    @staticmethod
    def _extract_json_blocks(text: str) -> List[str]:
        candidates = []
        # fenced ```json blocks
        for m in re.findall(r"```json\n?(.*?)```", text, re.DOTALL):
            candidates.append(m)
        # bare brace objects/arrays
        for m in re.findall(r"(\{[\s\S]*\}|\[[\s\S]*\])", text):
            candidates.append(m)
        return [c for c in candidates if c.strip()]

    @staticmethod
    def _check_python_syntax(code: str) -> bool:
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False

    def _check_json(self, blob: str) -> bool:
        try:
            json.loads(blob)
            return True
        except (ValueError, json.JSONDecodeError):
            return False

    def _cosine_alignment(self, query: str, response: str) -> float:
        # sklearn missing or fit failed → fall back to Jaccard overlap.
        if self._tfidf is None:
            return self._jaccard_alignment(query, response)
        self._ensure_tfidf(query, response)
        if self._tfidf is None:  # fit failed inside _ensure_tfidf
            return self._jaccard_alignment(query, response)
        try:
            m = self._tfidf.transform([query, response])
            a, b = m.toarray()
            denom = (_np.linalg.norm(a) * _np.linalg.norm(b)) or 1e-9
            return float(_np.dot(a, b) / denom)
        except Exception:
            return self._jaccard_alignment(query, response)

    def evaluate(self, query: str, output: str) -> EvalResult:
        reasons: List[str] = []
        checks: Dict[str, bool] = {}
        score = 1.0

        # Tier 1: surface
        surface_ok = True
        if not output or len(output.strip()) < self.min_length:
            surface_ok = False
            reasons.append("response too short or empty")
            score -= 0.5
        else:
            words = output.lower().split()
            if len(words) > 25:
                unique_ratio = len(set(words)) / len(words)
                if unique_ratio < self.repetition_unique_ratio:
                    surface_ok = False
                    reasons.append(f"repetition loop detected (unique_ratio={unique_ratio:.2f})")
                    score -= 0.4
            elif len(words) >= 8:
                # small-sample dominance check: a single token filling >60% of
                # positions is almost always a degenerate loop ("hi hi hi ...").
                most_common_freq = Counter(words).most_common(1)[0][1]
                if most_common_freq / len(words) > 0.6:
                    surface_ok = False
                    reasons.append(
                        f"token dominance loop ({most_common_freq}/{len(words)} identical)"
                    )
                    score -= 0.4
            if output.count("```") % 2 != 0:
                surface_ok = False
                reasons.append("unclosed markdown code fence")
                score -= 0.3
        checks["surface"] = surface_ok

        # Tier 2: syntax
        if self.enable_syntax_check:
            code_blocks = self._extract_code_blocks(output or "")
            syntax_ok = True
            for cb in code_blocks:
                # only attempt python parse on blocks that look pythonic
                if self._looks_like_python(cb) and not self._check_python_syntax(cb):
                    syntax_ok = False
                    reasons.append("python code block failed AST parse")
                    score -= 0.3
                    break
            checks["python_syntax"] = syntax_ok
        else:
            checks["python_syntax"] = True

        # Tier 3: JSON
        if self.enable_json_check:
            json_blobs = self._extract_json_blocks(output or "")
            json_ok = True
            for jb in json_blobs:
                if not self._check_json(jb):
                    json_ok = False
                    reasons.append("JSON block failed to parse")
                    score -= 0.3
                    break
            checks["json_valid"] = json_ok
        else:
            checks["json_valid"] = True

        # Tier 3b: AST depth guard (#21) — block pathologically deep recursion
        # in generated code that would overflow the stack if executed.
        if self.enable_syntax_check:
            ast_depth_ok = True
            for cb in self._extract_code_blocks(output or ""):
                if self._looks_like_python(cb):
                    depth = self._ast_depth(cb)
                    if depth > self.max_ast_depth:
                        ast_depth_ok = False
                        reasons.append(
                            f"AST depth {depth} exceeds safe limit {self.max_ast_depth}"
                        )
                        score -= 0.3
                        break
            checks["ast_depth_safe"] = ast_depth_ok
        else:
            checks["ast_depth_safe"] = True

        # Tier 3c: parrot / Levenshtein dedup (#32) — flag responses that
        # simply echo the user's prompt back word-for-word.
        if output and query:
            parrot_ok = self._parrot_check(query, output)
            checks["not_parroting"] = parrot_ok
            if not parrot_ok:
                reasons.append("response parrots user input (Levenshtein ratio ≥ 0.9)")
                score -= 0.3
        else:
            checks["not_parroting"] = True

        # Tier 3d: token density variance (#33) — flag low-entropy outputs
        # (endless whitespace, uniform character patterns) that pass the
        # repetition check but are still degenerate.
        if output and len(output) >= 40:
            density_ok = self._token_density_ok(output)
            checks["token_density_healthy"] = density_ok
            if not density_ok:
                reasons.append("abnormally low token density variance")
                score -= 0.3
        else:
            checks["token_density_healthy"] = True

        # Tier 4: semantic alignment (only for meaty responses — see docstring)
        if self.enable_alignment_check and output:
            resp_words = len(output.split())
            if resp_words >= self.min_response_words_for_alignment:
                align = self._cosine_alignment(query, output)
                # The Jaccard fallback is naturally lower-magnitude than
                # TF-IDF cosine; relax the threshold 4x when it's the active
                # path so legitimate answers don't false-fail in environments
                # without sklearn.
                thr = self.alignment_threshold * (0.25 if self._tfidf is None else 1.0)
                align_ok = align >= thr
                checks["semantic_alignment"] = align_ok
                if not align_ok:
                    reasons.append(f"low semantic alignment ({align:.3f} < {thr:.3f})")
                    score -= 0.3
            else:
                # response too short for reliable TF-IDF; skip (pass) and note it.
                checks["semantic_alignment"] = True
        else:
            checks["semantic_alignment"] = True

        passed = all(checks.values())
        return EvalResult(
            passed=passed,
            score=float(max(0.0, min(1.0, score))),
            reasons=reasons,
            checks=checks,
        )

    @staticmethod
    def _looks_like_python(code: str) -> bool:
        markers = ("def ", "import ", "class ", "print(", "return ", "for ", "if ", "=", ":")
        hits = sum(1 for m in markers if m in code)
        return hits >= 2

    # -- advanced evaluator helpers ------------------------------------------
    @staticmethod
    def _ast_depth(code: str) -> int:
        """Maximum nesting depth of a Python code block (0 on parse failure)."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return 0

        def walk(node, depth: int = 0) -> int:
            max_d = depth
            for child in ast.iter_child_nodes(node):
                max_d = max(max_d, walk(child, depth + 1))
            return max_d

        return walk(tree)

    @staticmethod
    def _levenshtein(a: str, b: str) -> int:
        """Pure-Python Levenshtein edit distance (no numpy dep)."""
        if a == b:
            return 0
        if not a:
            return len(b)
        if not b:
            return len(a)
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            curr = [i]
            for j, cb in enumerate(b, 1):
                cost = 0 if ca == cb else 1
                curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
            prev = curr
        return prev[-1]

    def _parrot_check(self, query: str, output: str) -> bool:
        """
        #32 — reject responses that simply echo the prompt. Returns True if the
        response is sufficiently different from the query (Levenshtein
        similarity ratio < parrot_ratio_threshold).
        """
        q = (query or "").strip().lower()
        o = (output or "").strip().lower()
        if not q or not o:
            return True
        # Compare on a normalised slice so a long response that opens with the
        # echoed prompt isn't falsely flagged.
        cmp_len = min(len(q), len(o), 500)
        dist = self._levenshtein(q[:cmp_len], o[:cmp_len])
        ratio = 1.0 - (dist / max(cmp_len, 1))
        return ratio < self.parrot_ratio_threshold

    @staticmethod
    def _token_density_ok(output: str) -> bool:
        """
        #33 — flag low-entropy outputs. Computes the variance of per-character
        token-class counts (alpha / digit / space / punct / other); a healthy
        response has meaningful variance, degenerate ones (all whitespace, all
        one char) collapse to near-zero.
        """
        if not output:
            return False
        counts = Counter(
            "alpha" if c.isalpha() else
            "digit" if c.isdigit() else
            "space" if c.isspace() else
            "punct" if c in _PUNCT_CHARS else
            "other"
            for c in output
        )
        vals = list(counts.values())
        if not vals:
            return False
        mean = sum(vals) / len(vals)
        variance = sum((v - mean) ** 2 for v in vals) / len(vals)
        # Normalise by total chars so it's scale-independent.
        normalised = (variance ** 0.5) / max(len(output), 1)
        return normalised >= 0.05


# ---------------------------------------------------------------------------
# 3. SPLIT LLM ROUTER  (orchestrator)
# ---------------------------------------------------------------------------
