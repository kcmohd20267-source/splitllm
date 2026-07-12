"""
Complexity classifier for SplitLLM.

Logistic Regression on 15 engineered features with a TF-IDF semantic blend.
Degrades gracefully to a deterministic heuristic when scikit-learn is missing.
"""
from __future__ import annotations

import re
import string
import threading
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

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


_TRAINING_EXAMPLES: List[Tuple[str, int]] = [
    # --- simple / chit-chat ---
    ("hi", 0), ("hello there", 0), ("what is your name", 0),
    ("thanks", 0), ("good morning", 0), ("how are you", 0),
    ("tell me a joke", 0), ("what time is it", 0),
    ("who won the game", 0), ("nice weather", 0),
    ("summarize in one line", 0), ("define photosynthesis", 0),
    ("translate hello to french", 0), ("list three fruits", 0),
    ("what is the capital of france", 0), ("spell unnecessary", 0),
    ("give me a random number", 0), ("say hi to my friend", 0),
    ("shortest path definition", 0), ("name a blue animal", 0),
    # --- complex / reasoning / coding ---
    ("explain step by step how a transformer attention mechanism works", 1),
    ("compare quicksort and mergesort time complexity with proof", 1),
    ("debug this python regex that fails on unicode", 1),
    ("optimize this sql query joining four tables on composite keys", 1),
    ("write a script to parse nested json and validate schema", 1),
    ("analyze why my api returns 500 with this traceback", 1),
    ("refactor this function to be async and thread safe", 1),
    ("design a rate limiter using token bucket algorithm", 1),
    ("implement a red black tree deletion in c++", 1),
    ("explain the difference between tcp flow control and congestion control", 1),
    ("write unit tests for a distributed lock service", 1),
    ("derive the gradient of softmax cross entropy", 1),
    ("review this pull request for security issues", 1),
    ("convert this recursive algorithm to iterative with a stack", 1),
    ("architect a multi tenant saas database schema", 1),
    ("find the bug in this binary search implementation", 1),
    ("explain cap theorem with distributed database examples", 1),
    ("write a compiler front end for a tiny language", 1),
    ("profile and optimize memory usage in this pandas pipeline", 1),
    ("implement consistent hashing for a sharded key value store", 1),
    ("analyze the time space tradeoff of memoized fibonacci", 1),
]


@dataclass
class ComplexityFeatures:
    """The 15 engineered features extracted from a query."""
    word_count: float
    char_count: float
    avg_word_length: float
    punctuation_density: float
    digit_density: float
    uppercase_ratio: float
    reasoning_keyword_count: float
    coding_keyword_count: float
    math_operator_count: float
    question_mark_count: float
    code_block_present: float
    bracket_density: float
    newline_count: float
    unique_word_ratio: float
    sentence_count: float

    def as_vector(self) -> Any:
        """Return features as a numeric vector (numpy array if available, else list)."""
        vals = list(asdict(self).values())
        if _HAS_NUMPY:
            return _np.array(vals, dtype=float)
        return vals


_REASONING_TOKENS = {
    "explain", "compare", "why", "optimize", "analyze", "step-by-step",
    "step by step", "diff", "difference", "derive", "proof", "prove",
    "evaluate", "reason", "tradeoff", "trade-off", "architect", "design",
    "review", "profile", "debug", "refactor", "convert",
}
_CODING_TOKENS = {
    "code", "script", "regex", "bug", "error", "api", "function", "json",
    "compile", "python", "sql", "c++", "java", "async", "thread", "lock",
    "compiler", "unit test", "tests", "schema", "database", "algorithm",
    "binary search", "hashing", "sharded", "memory", "pandas", "pull request",
}
_PUNCT_CHARS = set(string.punctuation)


class ComplexityClassifier:
    """
    Logistic-regression complexity scorer.

    The model trains lazily on first use from `_TRAINING_EXAMPLES` and then
    serves `predict_proba`-based scores in microseconds. A TF-IDF semantic
    component is blended in so semantically heavy queries score higher even
    when surface features are ambiguous.
    """

    def __init__(self, semantic_blend: float = 0.25) -> None:
        # clip without numpy so this works even if numpy is missing
        self.semantic_blend = max(0.0, min(1.0, float(semantic_blend)))
        self._scaler: Optional[Any] = None
        self._model: Optional[Any] = None
        self._tfidf: Optional[Any] = None
        self._train_X: Optional[Any] = None
        self._train_y: Optional[Any] = None
        self._lock = threading.Lock()
        self._trained = False
        # 'ml' when the LogisticRegression path is live, 'heuristic' when
        # sklearn is missing/training failed. Exposed for the dashboard UI.
        self.mode: str = "ml" if _HAS_SKLEARN else "heuristic"

    # -- feature engineering -------------------------------------------------
    @staticmethod
    def extract_features(query: str) -> ComplexityFeatures:
        q = query or ""
        words = q.split()
        word_count = len(words)
        char_count = len(q)
        letters = [c for c in q if c.isalpha()]
        avg_word_length = (sum(len(w) for w in words) / word_count) if word_count else 0.0
        punct_count = sum(1 for c in q if c in _PUNCT_CHARS)
        digit_count = sum(1 for c in q if c.isdigit())
        upper_count = sum(1 for c in q if c.isupper())
        q_lower = q.lower()
        reasoning_hits = sum(1 for t in _REASONING_TOKENS if t in q_lower)
        coding_hits = sum(1 for t in _CODING_TOKENS if t in q_lower)
        math_ops = len(re.findall(r"[+\-*/%=<>|&^]", q))
        question_marks = q.count("?")
        code_blocks = q.count("```")
        brackets = sum(1 for c in q if c in "{}[]()")
        newlines = q.count("\n")
        unique_ratio = (len(set(w.lower() for w in words)) / word_count) if word_count else 0.0
        sentences = max(1, len(re.split(r"[.!?]+", q)))

        return ComplexityFeatures(
            word_count=float(word_count),
            char_count=float(char_count),
            avg_word_length=float(avg_word_length),
            punctuation_density=(punct_count / char_count) if char_count else 0.0,
            digit_density=(digit_count / char_count) if char_count else 0.0,
            uppercase_ratio=(upper_count / len(letters)) if letters else 0.0,
            reasoning_keyword_count=float(reasoning_hits),
            coding_keyword_count=float(coding_hits),
            math_operator_count=float(math_ops),
            question_mark_count=float(question_marks),
            code_block_present=1.0 if code_blocks > 0 else 0.0,
            bracket_density=(brackets / char_count) if char_count else 0.0,
            newline_count=float(newlines),
            unique_word_ratio=float(unique_ratio),
            sentence_count=float(sentences),
        )

    # -- heuristic fallback -------------------------------------------------
    @staticmethod
    def _heuristic_complexity(query: str) -> float:
        """
        Deterministic v1-style fallback used when sklearn/numpy are missing
        or when training fails. Pure-Python, no third-party deps.
        Score ∈ [0.0, 1.0].
        """
        q = query or ""
        q_lower = q.lower()
        score = 0.0

        word_count = len(q.split())
        if word_count > 35:
            score += 0.4
        elif word_count > 15:
            score += 0.2

        if any(t in q_lower for t in _REASONING_TOKENS):
            score += 0.3
        if any(t in q_lower for t in _CODING_TOKENS):
            score += 0.4

        syntax_density = len(re.findall(r"[{}[\]()=+\-*/|&<>@]", q))
        if syntax_density > 2:
            score += 0.2

        return max(0.0, min(1.0, score))

    # -- training ------------------------------------------------------------
    def _train(self) -> None:
        # Always mark 'trained' so we don't retry on every call. If anything
        # below fails, we drop into heuristic mode for the lifetime of the
        # classifier instance.
        try:
            if not _HAS_SKLEARN or not _HAS_NUMPY:
                raise RuntimeError("scikit-learn / numpy not available")
            texts = [t for t, _ in _TRAINING_EXAMPLES]
            labels = _np.array([y for _, y in _TRAINING_EXAMPLES])
            feats = _np.vstack([self.extract_features(t).as_vector() for t in texts])

            self._scaler = StandardScaler()
            X = self._scaler.fit_transform(feats)

            self._model = LogisticRegression(
                class_weight="balanced", C=1.0, max_iter=1000, solver="lbfgs"
            )
            self._model.fit(X, labels)

            # TF-IDF over the training corpus for the semantic blend.
            self._tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            self._tfidf.fit(texts)
            self._train_X = X
            self._train_y = labels
            self.mode = "ml"
        except Exception:
            # Degrade gracefully — never crash the router.
            self._model = None
            self._scaler = None
            self._tfidf = None
            self.mode = "heuristic"
        finally:
            self._trained = True

    def _ensure_trained(self) -> None:
        if not self._trained:
            with self._lock:
                if not self._trained:
                    self._train()

    # -- scoring -------------------------------------------------------------
    def _semantic_complexity(self, query: str) -> float:
        """Blend of nearest-neighbour labels in TF-IDF space (ML mode only)."""
        if self._tfidf is None:
            return 0.5
        q_vec = self._tfidf.transform([query])
        corpus = self._tfidf.transform([t for t, _ in _TRAINING_EXAMPLES])
        sims = (q_vec @ corpus.T).toarray().ravel()
        if sims.size == 0 or sims.max() <= 0:
            return 0.5
        # weighted average of neighbour labels by similarity
        weights = sims / (sims.sum() + 1e-9)
        labels = _np.array([y for _, y in _TRAINING_EXAMPLES])
        return float(_np.clip(weights @ labels, 0.0, 1.0))

    def analyze_complexity(self, query: str) -> float:
        """
        Return a complexity score in [0.0, 1.0].

        Uses the trained Logistic Regression when available; on ANY failure
        (model not trained, sklearn missing, runtime error) it transparently
        falls back to `_heuristic_complexity` so callers never see an exception.
        """
        self._ensure_trained()
        # Heuristic-only fast path.
        if self.mode != "ml" or self._model is None or self._scaler is None:
            return self._heuristic_complexity(query)
        try:
            feats = self.extract_features(query).as_vector().reshape(1, -1)
            X = self._scaler.transform(feats)
            lr_score = float(self._model.predict_proba(X)[0, 1])
            if self.semantic_blend > 0.0:
                sem = self._semantic_complexity(query)
                score = (1.0 - self.semantic_blend) * lr_score + self.semantic_blend * sem
            else:
                score = lr_score
            return float(max(0.0, min(1.0, score)))
        except Exception:
            # Belt-and-suspenders: never crash a routing decision.
            return self._heuristic_complexity(query)

    def explain(self, query: str) -> Dict[str, Any]:
        """Return score + top contributing features for debugging/UI."""
        self._ensure_trained()
        score = self.analyze_complexity(query)

        if self.mode == "ml" and self._model is not None and self._scaler is not None:
            try:
                feats = self.extract_features(query)
                coefs = self._model.coef_[0]
                names = list(asdict(feats).keys())
                scaled = self._scaler.transform(feats.as_vector().reshape(1, -1)).ravel()
                contributions = sorted(
                    zip(names, scaled * coefs), key=lambda kv: abs(kv[1]), reverse=True
                )
                return {
                    "score": score,
                    "mode": "ml",
                    "lr_score": float(self._model.predict_proba(self._scaler.transform(feats.as_vector().reshape(1, -1)))[0, 1]),
                    "semantic_score": self._semantic_complexity(query),
                    "top_features": [{"feature": n, "contribution": float(c)} for n, c in contributions[:5]],
                }
            except Exception:
                pass  # fall through to heuristic explanation

        # Heuristic-mode explanation: which signals fired.
        q = query or ""
        q_lower = q.lower()
        fired: List[Dict[str, Any]] = []
        wc = len(q.split())
        if wc > 35:
            fired.append({"feature": "word_count>35", "contribution": 0.4})
        elif wc > 15:
            fired.append({"feature": "word_count>15", "contribution": 0.2})
        if any(t in q_lower for t in _REASONING_TOKENS):
            fired.append({"feature": "reasoning_keyword", "contribution": 0.3})
        if any(t in q_lower for t in _CODING_TOKENS):
            fired.append({"feature": "coding_keyword", "contribution": 0.4})
        if len(re.findall(r"[{}[\]()=+\-*/|&<>@]", q)) > 2:
            fired.append({"feature": "syntax_density>2", "contribution": 0.2})
        return {
            "score": score,
            "mode": "heuristic",
            "lr_score": None,
            "semantic_score": None,
            "top_features": fired[:5],
        }


# ---------------------------------------------------------------------------
# 2. RESPONSE EVALUATOR  (multi-tier quality guardrail)
# ---------------------------------------------------------------------------
