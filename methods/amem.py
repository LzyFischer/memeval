"""A-Mem (WujiangXu/A-mem @ 0c8039f: memory_layer.py + test_advanced.py), re-implemented in-process.

Build: every turn -> note content "Speaker " + speaker + "says : " + text  (sic, verbatim), time = session date.
  add_note: analyze_content (keywords/context/tags, json_schema) -> process_memory (top-5 neighbours,
  evolution prompt: strengthen / update_neighbor) -> retriever doc
  "content:... context:... keywords: ... tags: ..." ; every `evo_threshold` evolutions -> consolidate
  (re-embed all notes as content + " , " + context/keywords/tags).
Answer: generate_query_llm (keywords) -> find_related_memories_raw(k=10, + linked neighbours)
  -> category-specific prompt, json_schema {"answer"}; temperature 0.7 (cat-5: 0.5).
Embedder: all-MiniLM-L6-v2 (SimpleEmbeddingRetriever), cosine similarity.
"""
import json
import random
import re

import numpy as np

from common import iter_sessions, topk_cosine
from prompts import amem_prompts as P
from .base import MemoryMethod

ANALYZE_SCHEMA = {"type": "json_schema", "json_schema": {"name": "response", "strict": True, "schema": {
    "type": "object", "properties": {
        "keywords": {"type": "array", "items": {"type": "string"}},
        "context": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}}},
    "required": ["keywords", "context", "tags"], "additionalProperties": False}}}

EVOLVE_SCHEMA = {"type": "json_schema", "json_schema": {"name": "response", "strict": True, "schema": {
    "type": "object", "properties": {
        "should_evolve": {"type": "boolean"},
        "actions": {"type": "array", "items": {"type": "string"}},
        "suggested_connections": {"type": "array", "items": {"type": "integer"}},
        "new_context_neighborhood": {"type": "array", "items": {"type": "string"}},
        "tags_to_update": {"type": "array", "items": {"type": "string"}},
        "new_tags_neighborhood": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}}},
    "required": ["should_evolve", "actions", "suggested_connections", "tags_to_update",
                 "new_context_neighborhood", "new_tags_neighborhood"], "additionalProperties": False}}}

KEYWORD_SCHEMA = {"type": "json_schema", "json_schema": {"name": "response", "strict": True, "schema": {
    "type": "object", "properties": {"keywords": {"type": "string"}},
    "required": ["keywords"], "additionalProperties": False}}}

ANSWER_SCHEMA = {"type": "json_schema", "json_schema": {"name": "response", "strict": True, "schema": {
    "type": "object", "properties": {"answer": {"type": "string"}},
    "required": ["answer"], "additionalProperties": False}}}


class AMem(MemoryMethod):
    name = "amem"
    handles_cat5 = True
    default_cfg = {"embed_model": "sentence-transformers/all-MiniLM-L6-v2", "retrieve_k": 10, "evo_threshold": 100,
                   "temperature": 0.7, "temperature_c5": 0.5, "max_tokens": 2048, "seed": 0}

    def __init__(self, llm, embedder_fn=None, **cfg):
        super().__init__(llm, embedder_fn, **cfg)
        self.emb = embedder_fn(self.cfg["embed_model"])
        self.notes = []      # list of dicts; index == position in retriever corpus (as in the original)
        self.docs = []
        self.embs = None
        self.evo_cnt = 0
        self.rng = random.Random(self.cfg["seed"])

    def _complete(self, prompt, schema, temperature=None, tag="build"):
        return self.llm.chat([{"role": "user", "content": prompt}], response_format=schema,
                             temperature=self.cfg["temperature"] if temperature is None else temperature,
                             max_tokens=self.cfg["max_tokens"], tag=tag)

    # ------------------------------------------------------------------ retriever
    def _add_doc(self, doc):
        v = self.emb.encode([doc])
        self.docs.append(doc)
        self.embs = v if self.embs is None else np.vstack([self.embs, v])

    def _search(self, query, k):
        if not self.docs:
            return []
        idx, _ = topk_cosine(self.emb.encode(query, is_query=True), self.embs, k)
        return list(idx)

    def _consolidate(self):
        self.docs = [n["content"] + " , " + f"{n['context']} {' '.join(n['keywords'])} {' '.join(n['tags'])}"
                     for n in self.notes]
        self.embs = self.emb.encode(self.docs)

    # ------------------------------------------------------------------ build
    def _analyze(self, content):
        resp = self._complete(P.ANALYZE_PROMPT + content, ANALYZE_SCHEMA)
        try:
            resp = re.sub(r'^```json\s*|\s*```$', '', resp, flags=re.MULTILINE).strip()
            a = json.loads(resp)
        except Exception:
            a = {"keywords": [], "context": "General", "tags": []}
        ctx = a.get("context") or "General"
        if isinstance(ctx, list):
            ctx = " ".join(ctx)
        return {"keywords": a.get("keywords") or [], "context": ctx, "tags": a.get("tags") or []}

    def _find_related(self, query, k=5):
        if not self.notes:
            return "", []
        idx = self._search(query, k)
        s = ""
        for i in idx:
            n = self.notes[i]
            s += ("memory index:" + str(i) + "\t talk start time:" + n["timestamp"] + "\t memory content: " +
                  n["content"] + "\t memory context: " + n["context"] + "\t memory keywords: " +
                  str(n["keywords"]) + "\t memory tags: " + str(n["tags"]) + "\n")
        return s, idx

    def _process(self, note):
        neigh, idx = self._find_related(note["content"], k=5)
        prompt = P.EVOLUTION_PROMPT.format(context=note["context"], content=note["content"],
                                           keywords=note["keywords"], nearest_neighbors_memories=neigh,
                                           neighbor_number=len(idx))
        resp = self._complete(prompt, EVOLVE_SCHEMA)
        try:
            r = resp.strip()
            r = r[r.find("{"):r.rfind("}") + 1]
            r = json.loads(r)
        except Exception:
            return False
        if not r.get("should_evolve"):
            return False
        for action in r.get("actions", []):
            if action == "strengthen":
                note["links"].extend([c for c in r.get("suggested_connections", [])
                                      if isinstance(c, int) and 0 <= c < len(self.notes)])
                note["tags"] = r.get("tags_to_update", note["tags"])
            elif action == "update_neighbor":
                new_ctx = r.get("new_context_neighborhood", [])
                new_tags = r.get("new_tags_neighborhood", [])
                for i in range(min(len(idx), len(new_tags))):
                    nb = self.notes[idx[i]]
                    nb["tags"] = new_tags[i]
                    if i < len(new_ctx):
                        nb["context"] = new_ctx[i]
        return True

    def add_note(self, content, time):
        note = {"content": content, "timestamp": time, "links": [], **self._analyze(content)}
        evolved = self._process(note)
        self.notes.append(note)
        self._add_doc("content:" + note["content"] + " context:" + note["context"] + " keywords: " +
                      ", ".join(note["keywords"]) + " tags: " + ", ".join(note["tags"]))
        if evolved:
            self.evo_cnt += 1
            if self.evo_cnt % self.cfg["evo_threshold"] == 0:
                self._consolidate()

    def build(self, sample):
        sessions = list(iter_sessions(sample))
        total, k = sum(len(t) for _, _, t in sessions), 0
        for _, date_time, turns in sessions:
            for t in turns:
                self.add_note("Speaker " + t["speaker"] + "says : " + t["text"], date_time)
                k += 1
                self.tick(k, total, "build", f"notes={len(self.notes)} evolutions={self.evo_cnt}")

    def state_dict(self):
        return {"notes": self.notes, "docs": self.docs, "embs": self.embs, "evo_cnt": self.evo_cnt}

    def load_state_dict(self, s):
        self.notes, self.docs, self.embs, self.evo_cnt = s["notes"], s["docs"], s["embs"], s["evo_cnt"]

    # ------------------------------------------------------------------ answer
    def _find_related_raw(self, query, k):
        if not self.notes:
            return ""
        fmt = lambda n: ("talk start time:" + n["timestamp"] + "memory content: " + n["content"] +  # noqa
                         "memory context: " + n["context"] + "memory keywords: " + str(n["keywords"]) +
                         "memory tags: " + str(n["tags"]) + "\n")
        s = ""
        for i in self._search(query, k):
            s += fmt(self.notes[i])
            j = 0
            for nb in self.notes[i]["links"]:
                s += fmt(self.notes[nb])
                if j >= k:
                    break
                j += 1
        return s

    def answer(self, qa, question):
        resp = self._complete(P.KEYWORD_PROMPT.format(question=question), KEYWORD_SCHEMA, tag="answer")
        try:
            keywords = json.loads(resp)["keywords"]
        except Exception:
            keywords = resp.strip()
        context = self._find_related_raw(keywords, self.cfg["retrieve_k"])
        cat, temp = qa["category"], self.cfg["temperature"]
        if cat == 5:
            opts = ["Not mentioned in the conversation", qa.get("adversarial_answer", qa.get("answer", ""))]
            if self.rng.random() >= 0.5:
                opts = opts[::-1]
            prompt = P.ANSWER_PROMPT_CAT5.format(context=context, question=question, answer_tmp=opts)
            temp = self.cfg["temperature_c5"]
        elif cat == 2:
            prompt = P.ANSWER_PROMPT_CAT2.format(context=context, question=question)
        elif cat == 3:
            prompt = P.ANSWER_PROMPT_CAT3.format(context=context, question=question)
        else:
            prompt = P.ANSWER_PROMPT_DEFAULT.format(context=context, question=question)
        resp = self._complete(prompt, ANSWER_SCHEMA, temperature=temp, tag="answer")
        try:
            pred = json.loads(resp)["answer"]
        except Exception:
            pred = resp
        return {"prediction": str(pred).strip(), "context": context}
