"""SimpleMem (aiming-lab/SimpleMem @ db80b6a, simplemem/core + test_locomo10.py), in-process.

Build (MemoryBuilder.add_dialogues_parallel): dialogues "[<session date_time>] Speaker: text"
  (images as "[Image: caption] text"), windows of 40 with step 38 (overlap 2) + the remainder,
  processed in parallel (so the "previous window entries" context is empty, as in the default config),
  temperature 0.1, up to 3 parse retries -> MemoryEntry(lossless_restatement, keywords, timestamp,
  location, persons, entities, topic). Embedding of lossless_restatement with Qwen3-Embedding-0.6B.
Retrieve (HybridRetriever, ENABLE_PLANNING/REFLECTION=True, MAX_REFLECTION_ROUNDS=2):
  information-requirement analysis -> targeted queries (<=4, incl. original) -> semantic top-25 each
  + query analysis -> BM25 top-5 over lossless_restatement (LanceDB/Tantivy en_stem FTS in the
  original; rank_bm25 + Porter stemmer here) + structured metadata filter top-5 -> dedup ->
  reflection rounds (completeness check / missing-info queries). Category-5 questions disable reflection.
Answer (AnswerGenerator): JSON {"reasoning", "answer"}, temperature 0.1.
"""
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import numpy as np

from common import extract_json, log, iter_sessions, topk_cosine
from prompts import simplemem_prompts as P
from .base import MemoryMethod

try:
    from nltk.stem import PorterStemmer
    _stem = PorterStemmer().stem
except Exception:  # pragma: no cover
    _stem = lambda w: w  # noqa


def _bm25_tok(text):
    return [_stem(w) for w in re.findall(r"\w+", str(text).lower())]


class SimpleMem(MemoryMethod):
    name = "simplemem"
    default_cfg = {"embed_model": "Qwen/Qwen3-Embedding-0.6B", "window_size": 40, "overlap_size": 2,
                   "semantic_top_k": 25, "keyword_top_k": 5, "structured_top_k": 5,
                   "enable_planning": True, "enable_reflection": True, "max_reflection_rounds": 2,
                   "workers": 16, "max_tokens": 8192}

    def __init__(self, llm, embedder_fn=None, **cfg):
        super().__init__(llm, embedder_fn, **cfg)
        self.emb = embedder_fn(self.cfg["embed_model"])
        self.entries, self.embs, self.bm25 = [], None, None

    def _call(self, system, prompt, temperature, tag):
        return self.llm.chat([{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                             temperature=temperature, max_tokens=self.cfg["max_tokens"], tag=tag)

    # ------------------------------------------------------------------ build
    def _extract_window(self, window):
        dialogue_text = "\n".join(window)
        prompt = P.EXTRACTION_PROMPT.format(context="", dialogue_text=dialogue_text)
        for _ in range(3):
            try:
                data = extract_json(self._call(P.EXTRACTION_SYSTEM, prompt, 0.1, "build"))
                if not isinstance(data, list):
                    raise ValueError("expected list")
                out = []
                for it in data:
                    if not isinstance(it, dict) or not it.get("lossless_restatement"):
                        continue
                    out.append({"lossless_restatement": str(it["lossless_restatement"]),
                                "keywords": [str(x) for x in (it.get("keywords") or [])],
                                "timestamp": it.get("timestamp") if it.get("timestamp") not in ("null", "") else None,
                                "location": it.get("location") if it.get("location") not in ("null", "") else None,
                                "persons": [str(x) for x in (it.get("persons") or [])],
                                "entities": [str(x) for x in (it.get("entities") or [])],
                                "topic": it.get("topic")})
                return out
            except Exception as e:
                err = e
        log(f"[simplemem][{self.sid}] window failed after 3 attempts: {err}")
        return []

    def build(self, sample):
        dialogues = []
        for _, date_time, turns in iter_sessions(sample):
            for t in turns:
                text = t.get("text", "")
                if "img_url" in t and "blip_caption" in t:
                    cap = f"[Image: {t['blip_caption']}]"
                    text = f"{cap} {text}" if text else cap
                dialogues.append(f"[{date_time}] {t['speaker']}: {text}")
        W, step = self.cfg["window_size"], self.cfg["window_size"] - self.cfg["overlap_size"]
        windows, pos = [], 0
        while pos + W <= len(dialogues):
            windows.append(dialogues[pos:pos + W])
            pos += step
        if dialogues[pos:]:
            windows.append(dialogues[pos:])
        done = [0]

        def _extract_logged(w):
            out = self._extract_window(w)
            done[0] += 1
            self.tick(done[0], len(windows), "extract", f"entries+={len(out)}")
            return out

        with ThreadPoolExecutor(self.cfg["workers"]) as ex:
            self.entries = [e for r in ex.map(_extract_logged, windows) for e in r]
        self._index()

    def _index(self):
        texts = [e["lossless_restatement"] for e in self.entries]
        self.embs = self.emb.encode(texts) if texts else None
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([_bm25_tok(t) for t in texts]) if texts else None

    def state_dict(self):
        return {"entries": self.entries, "embs": self.embs}

    def load_state_dict(self, s):
        self.entries = s["entries"]
        self._index()

    # ------------------------------------------------------------------ search paths
    def _semantic(self, q):
        idx, _ = topk_cosine(self.emb.encode(q, is_query=True), self.embs, self.cfg["semantic_top_k"])
        return list(idx)

    def _keyword(self, keywords):
        if not keywords or self.bm25 is None:
            return []
        scores = self.bm25.get_scores(_bm25_tok(" ".join(map(str, keywords))))
        idx = [i for i in np.argsort(-scores) if scores[i] > 0]
        return idx[: self.cfg["keyword_top_k"]]

    @staticmethod
    def _parse_time_range(expr):
        try:
            import dateparser
            d = dateparser.parse(expr, settings={"PREFER_DATES_FROM": "past"})
            if d:
                s, e = d.replace(hour=0, minute=0, second=0), d.replace(hour=23, minute=59, second=59)
                if "week" in expr.lower():
                    s, e = s - timedelta(days=7), e + timedelta(days=7)
                return s.isoformat(), e.isoformat()
        except Exception:
            pass
        return None

    def _structured(self, qa_):
        persons, location, entities = qa_.get("persons") or [], qa_.get("location"), qa_.get("entities") or []
        tr = self._parse_time_range(qa_["time_expression"]) if qa_.get("time_expression") else None
        if not any([persons, location, entities, tr]):
            return []
        out = []
        for i, e in enumerate(self.entries):  # AND of conditions, as in the LanceDB WHERE clause
            if persons and not set(persons) & set(e["persons"]):
                continue
            if location and (not e["location"] or location not in str(e["location"])):
                continue
            if entities and not set(entities) & set(e["entities"]):
                continue
            if tr and not (e["timestamp"] and tr[0] <= str(e["timestamp"]) <= tr[1]):
                continue
            out.append(i)
            if len(out) >= self.cfg["structured_top_k"]:
                break
        return out

    def _json_call(self, system, prompt, temperature, fallback, retries=1):
        for _ in range(retries):
            try:
                r = extract_json(self._call(system, prompt, temperature, "answer"))
                if isinstance(r, dict):
                    return r
            except Exception:
                pass
        return fallback

    def _ctx_check(self, idx):
        lines = []
        for k, i in enumerate(idx, 1):
            e = self.entries[i]
            parts = [f"[Info {k}] {e['lossless_restatement']}"]
            if e["timestamp"]:
                parts.append(f"Time: {e['timestamp']}")
            lines.append(" | ".join(parts))
        return "\n".join(lines)

    @staticmethod
    def _dedup(idx):
        seen, out = set(), []
        for i in idx:
            if i not in seen:
                seen.add(i)
                out.append(i)
        return out

    def retrieve(self, query, enable_reflection=True):
        if not self.entries:
            return []
        if not self.cfg["enable_planning"]:
            return self._semantic(query)
        plan = self._json_call(P.INFO_REQ_SYSTEM, P.INFO_REQ_PROMPT.format(query=query), 0.2, {
            "question_type": "general", "key_entities": [query],
            "required_info": [{"info_type": "general", "description": "relevant information", "priority": "high"}],
            "relationships": [], "minimal_queries_needed": 1})
        tq = self._json_call(P.TARGETED_QUERY_SYSTEM, P.TARGETED_QUERY_PROMPT.format(
            original_query=query, question_type=plan.get("question_type", "general"),
            key_entities=plan.get("key_entities", []), required_info=plan.get("required_info", []),
            relationships=plan.get("relationships", []),
            minimal_queries_needed=plan.get("minimal_queries_needed", 1)), 0.3, {"queries": [query]})
        queries = [str(q) for q in (tq.get("queries") or [query])]
        if query not in queries:
            queries.insert(0, query)
        queries = queries[:4]
        results = [i for q in queries for i in self._semantic(q)]
        qa_ = self._json_call(P.ANALYZE_QUERY_SYSTEM, P.ANALYZE_QUERY_PROMPT.format(query=query), 0.1, {
            "keywords": [query], "persons": [], "time_expression": None, "location": None, "entities": []},
            retries=3)
        results += self._keyword(qa_.get("keywords") or [query])
        results += self._structured(qa_)
        results = self._dedup(results)
        if enable_reflection and self.cfg["enable_reflection"]:
            req = plan.get("required_info", [])
            for _ in range(self.cfg["max_reflection_rounds"]):
                if not results:
                    break
                ctx = self._ctx_check(results)
                a = self._json_call(P.COMPLETENESS_SYSTEM, P.COMPLETENESS_PROMPT.format(
                    query=query, required_info=req, context_str=ctx), 0.1, {"assessment": "incomplete"})
                if a.get("assessment", "incomplete") == "complete":
                    break
                m = self._json_call(P.MISSING_QUERY_SYSTEM, P.MISSING_QUERY_PROMPT.format(
                    original_query=query, required_info=req, context_str=ctx), 0.3, {"targeted_queries": []})
                extra = [i for q in (m.get("targeted_queries") or []) for i in self._semantic(str(q))]
                results = self._dedup(results + extra)
        return results

    # ------------------------------------------------------------------ answer
    def _fmt(self, idx):
        out = []
        for k, i in enumerate(idx, 1):
            e = self.entries[i]
            parts = [f"[Context {k}]", f"Content: {e['lossless_restatement']}"]
            if e["timestamp"]:
                parts.append(f"Time: {e['timestamp']}")
            if e["location"]:
                parts.append(f"Location: {e['location']}")
            if e["persons"]:
                parts.append(f"Persons: {', '.join(e['persons'])}")
            if e["entities"]:
                parts.append(f"Related Entities: {', '.join(e['entities'])}")
            if e["topic"]:
                parts.append(f"Topic: {e['topic']}")
            out.append("\n".join(parts))
        return "\n\n".join(out)

    def answer(self, qa, question):
        idx = self.retrieve(question, enable_reflection=(qa["category"] != 5))
        if not idx:
            return {"prediction": "No relevant information found", "context": ""}
        ctx = self._fmt(idx)
        prompt = P.ANSWER_PROMPT.format(query=question, context_str=ctx)
        pred = None
        for _ in range(3):
            resp = self._call(P.ANSWER_SYSTEM, prompt, 0.1, "answer")
            try:
                r = extract_json(resp)
                pred = r.get("answer", resp.strip()) if isinstance(r, dict) else resp.strip()
                break
            except Exception:
                pred = resp.strip()
        return {"prediction": str(pred), "context": ctx}
