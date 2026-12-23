"""Custom reward for the buzzer-quiz optimal-stopping experiment (verl `custom_reward_function`).

Reward (ratio = fraction of the question that was shown, in [0.2, 1.0]):
    correct answer        1.0 + alpha * (1.0 - ratio)
    wrong answer          -beta
    <answer>ABSTAIN</answer>   0.0
    format violation      -format_penalty (default 0.5)

A format violation is: no `<answer>...</answer>` block, an empty one, or more than one (after removing
`<think>...</think>` blocks). No ABSTAIN label is ever given as supervision; the model has to learn to
abstain from the reward alone. With p = P(correct), answering beats abstaining iff
    p * (1 + alpha * (1 - ratio)) - (1 - p) * beta > 0,  i.e.  p > beta / (1 + alpha * (1 - ratio) + beta).

verl loads this file by path and calls `compute_score(data_source, solution_str, ground_truth, extra_info)`:
    custom_reward_function.path=/abs/path/reward_fn.py custom_reward_function.name=compute_score
`alpha`, `beta`, `format_penalty` come from the environment (QUIZ_ALPHA, QUIZ_BETA, QUIZ_FORMAT_PENALTY)
unless passed explicitly. The shown ratio is read from extra_info["ratio"] (default 1.0).
The function returns a dict (`score` plus numeric diagnostics), which verl logs per batch.
This file is intentionally self-contained (no imports from the rest of the project).
"""
import os
import re
import unicodedata

ABSTAIN = "ABSTAIN"
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_PAREN = re.compile(r"[（(\[【〔［].*?[）)\]】〕］]")
_PAREN_CONTENT = re.compile(r"[（(\[【〔［](.*?)[）)\]】〕］]")
_STRIP_CHARS = re.compile(r"[\s・、。,.，．「」『』“”\"'’‘!！?？:：;；\-－―~〜]+")


def _kata_to_hira(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def normalize_answer(s: str) -> str:
    """NFKC, lowercase, katakana -> hiragana, drop spaces/punctuation/quotes."""
    s = unicodedata.normalize("NFKC", s).lower()
    s = _kata_to_hira(s)
    return _STRIP_CHARS.sub("", s)


def answer_forms(s: str) -> set[str]:
    """Normalized surface forms of one gold answer: full text, text without (...) notes, and the (...) notes."""
    s = unicodedata.normalize("NFKC", s)
    forms = {normalize_answer(s), normalize_answer(_PAREN.sub("", s))}
    forms.update(normalize_answer(m) for m in _PAREN_CONTENT.findall(s))
    forms.discard("")
    return forms


def parse_response(text: str, require_think: bool = False):
    """Return ('ok', answer_text) or ('format', None)."""
    if require_think and not _THINK.search(text):
        return "format", None
    body = _THINK.sub("", text)
    found = _ANSWER.findall(body)
    if len(found) != 1 or not found[0].strip():
        return "format", None
    return "ok", found[0].strip()


def _is_abstain(ans: str) -> bool:
    return unicodedata.normalize("NFKC", ans).strip().strip("。.!！").strip().upper() == ABSTAIN


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    return float(v) if v not in (None, "") else default


def compute_score(data_source=None, solution_str="", ground_truth="", extra_info=None,
                  alpha=None, beta=None, format_penalty=None, require_think=None) -> dict:
    alpha = _env_float("QUIZ_ALPHA", 0.0) if alpha is None else alpha
    beta = _env_float("QUIZ_BETA", 0.5) if beta is None else beta
    format_penalty = _env_float("QUIZ_FORMAT_PENALTY", 0.5) if format_penalty is None else format_penalty
    if require_think is None:
        require_think = os.environ.get("QUIZ_REQUIRE_THINK", "0") == "1"
    extra_info = extra_info or {}
    ratio = float(extra_info.get("ratio", 1.0))

    status, ans = parse_response(solution_str, require_think)
    out = {"score": 0.0, "format_ok": 1.0, "answered": 0.0, "abstain": 0.0, "correct": 0.0, "ratio": ratio}
    if status == "format":
        out.update(score=-format_penalty, format_ok=0.0)
        return out
    if _is_abstain(ans):
        out.update(score=0.0, abstain=1.0)
        return out
    golds = [ground_truth] + list(extra_info.get("answers", []) or [])
    gold_forms = set().union(*(answer_forms(g) for g in golds if g))
    out["answered"] = 1.0
    # Prediction forms: full text, and text without (...) notes. The (...) contents of a prediction are NOT
    # accepted on their own, so "A(B)" cannot cover two answers at once.
    pred_forms = {normalize_answer(ans), normalize_answer(_PAREN.sub("", unicodedata.normalize("NFKC", ans)))}
    pred_forms.discard("")
    if pred_forms & gold_forms:
        out.update(score=1.0 + alpha * (1.0 - ratio), correct=1.0)
    else:
        out.update(score=-beta)
    return out
