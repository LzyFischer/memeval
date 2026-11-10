"""Metrics.
- F1: snap-research/locomo task_eval/evaluation.py (normalize_answer + Porter stem; cat-1 multi-answer
  partial F1; cat-3 gold truncated at ';'; cat-5 = 1 if prediction says "not mentioned"/"no information available").
- BLEU-1: mem0 evaluation/metrics/utils.py (nltk sentence_bleu, weights (1,0,0,0), smoothing method1).
- LLM judge: mem0 evaluation/metrics/llm_judge.py ACCURACY_PROMPT (json label CORRECT/WRONG).
"""
import json
import re
import string
from collections import Counter, defaultdict

import numpy as np
from nltk.stem import PorterStemmer

from evalprompts.mem0_eval_prompts import ACCURACY_PROMPT

ps = PorterStemmer()


def normalize_answer(s):
    s = str(s).replace(",", "")
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the|and)\b", " ", s)
    return " ".join(s.split())


def f1_score(prediction, ground_truth):
    p = [ps.stem(w) for w in normalize_answer(prediction).split()]
    g = [ps.stem(w) for w in normalize_answer(ground_truth).split()]
    common = Counter(p) & Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    prec, rec = n / len(p), n / len(g)
    return 2 * prec * rec / (prec + rec)


def f1_multi(prediction, ground_truth):
    preds = [x.strip() for x in str(prediction).split(",")]
    gts = [x.strip() for x in str(ground_truth).split(",")]
    return float(np.mean([max(f1_score(p, g) for p in preds) for g in gts]))


def locomo_f1(prediction, answer, category):
    answer = str(answer)
    if category >= 11:  # PerLTQA (perltqa_to_locomo.py): plain stemmed token F1
        return f1_score(prediction, answer)
    if category == 3:
        answer = answer.split(";")[0].strip()
    if category in (2, 3, 4):
        return f1_score(prediction, answer)
    if category == 1:
        return f1_multi(prediction, answer)
    if category == 5:
        p = str(prediction).lower()
        return 1.0 if ("no information available" in p or "not mentioned" in p) else 0.0
    raise ValueError(category)


def bleu1(prediction, reference):
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    try:
        import nltk
        tok = lambda s: nltk.word_tokenize(s.lower())  # noqa
        tok("warm up")
    except Exception:
        tok = lambda s: re.findall(r"\w+|[^\w\s]", s.lower())  # noqa
    try:
        return float(sentence_bleu([tok(str(reference))], tok(str(prediction)), weights=(1, 0, 0, 0),
                                   smoothing_function=SmoothingFunction().method1))
    except Exception:
        return 0.0


# LoCoMo raw category id -> query type (same mapping as the mem0 / A-Mem / LightMem papers)
CATEGORY_NAMES = {1: "Multihop", 2: "Temporal", 3: "OpenDomain", 4: "SingleHop", 5: "Adversarial",
                  # PerLTQA memory types (perltqa_to_locomo.py)
                  11: "Profile", 12: "Social", 13: "Event", 14: "Dialogue"}
LOCOMO_TYPES = ["Multihop", "Temporal", "OpenDomain", "SingleHop"]
PERLTQA_TYPES = ["Profile", "Social", "Event", "Dialogue"]
TYPE_ORDER = LOCOMO_TYPES + ["Adversarial"] + PERLTQA_TYPES + ["Overall"]


def parse_judge_label(text):
    """Returns 1 / 0, or None if the judge output is unusable (so it can be retried later)."""
    if not text:
        return None
    m = re.findall(r'"label"\s*:\s*"?\s*(CORRECT|WRONG)', text, flags=re.I)
    if m:
        return 1 if m[-1].upper() == "CORRECT" else 0
    words = re.findall(r"\b(CORRECT|WRONG)\b", text)
    if words:
        return 1 if words[-1] == "CORRECT" else 0
    return None


def llm_judge(judge_llm, question, gold, pred, cfg=None):
    """mem0 evaluation/metrics/llm_judge.py (ACCURACY_PROMPT)."""
    cfg = cfg or {}
    rf = {"type": "json_object"} if cfg.get("use_json_format") else None
    resp = judge_llm.chat([{"role": "user", "content": ACCURACY_PROMPT.format(
        question=question, gold_answer=gold, generated_answer=pred)}],
        temperature=cfg.get("temperature", 0.0), max_tokens=cfg.get("max_tokens", 2048),
        response_format=rf, tag="judge")
    return parse_judge_label(resp)


def _agg(rs):
    if not rs:
        return {"n": 0}
    d = {"n": len(rs), "f1": float(np.mean([r["f1"] for r in rs])),
         "bleu1": float(np.mean([r["bleu1"] for r in rs]))}
    js = [r["judge"] for r in rs if r.get("judge") is not None]
    if js:
        d["judge"] = float(np.mean(js))
        d["judge_n"] = len(js)
    return d


def summarize(records):
    """{"Multihop": {...}, "Temporal": {...}, "OpenDomain": {...}, "SingleHop": {...}, "Overall": {...}}"""
    by = defaultdict(list)
    for r in records:
        by[CATEGORY_NAMES.get(r["category"], str(r["category"]))].append(r)
    # the four query types of the dataset are always reported (n=0 -> "-"); Adversarial only if evaluated
    base = PERLTQA_TYPES if any(int(r["category"]) >= 11 for r in records) else LOCOMO_TYPES
    out = {t: _agg(by[t]) for t in base}
    if "Adversarial" in by:
        out["Adversarial"] = _agg(by["Adversarial"])
    out["Overall"] = _agg(records)
    return out


def format_table(summary, with_judge=None):
    """Two-level header: query type -> F1 / BLEU-1 (/ J)."""
    types = [t for t in TYPE_ORDER if t in summary]
    if with_judge is None:
        with_judge = any("judge" in summary[t] for t in types)
    subs = ["F1", "B1"] + (["J"] if with_judge else [])
    w = 7
    top = "".join(f"{t:<{w * len(subs)}}" for t in types)
    sub = "".join(f"{s:<{w}}" for _ in types for s in subs)
    vals = ""
    for t in types:
        v = summary[t]
        for m in ["f1", "bleu1"] + (["judge"] if with_judge else []):
            vals += f"{100 * v[m]:<{w}.2f}" if m in v else f"{'-':<{w}}"
    ns = "  ".join(f"{t}={summary[t]['n']}" for t in types)
    return f"{top}\n{sub}\n{vals}\n(n: {ns})"


def print_summary(summary):
    print(format_table(summary))


if __name__ == "__main__":  # re-summarise an existing predictions file
    import sys
    recs = [json.loads(l) for l in open(sys.argv[1])]
    print_summary(summarize(recs))
