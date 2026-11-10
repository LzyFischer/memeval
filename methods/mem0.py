"""Mem0 (mem0ai/mem0 @ v0.1.118) - classic extract -> update pipeline, re-implemented in-process.

Add (mem0/memory/main.py::_add_to_vector_store):
  1. facts = LLM(system=FACT_RETRIEVAL_PROMPT, user="Input:\\n"+parse_messages(msgs), json_object)["facts"]
  2. for each fact: top-5 existing memories (same user) by embedding -> dedup -> ids mapped to "0","1",...
  3. LLM(user=get_update_memory_messages(old, facts), json_object) -> ADD / UPDATE / DELETE / NONE
LoCoMo protocol (evaluation/src/memzero/add.py): one memory store per speaker; for speaker A,
A's turns are role=user ("A: text") and B's are role=assistant; batches of 2 messages; metadata
timestamp = session date_time.
Search/answer (evaluation/src/memzero/search.py): top_k=30 per speaker, memories rendered as
json.dumps(["<timestamp>: <memory>", ...], indent=4) into evaluation/prompts.py::ANSWER_PROMPT,
sent as a single system message with temperature 0.
Differences vs. the library: in-memory numpy vector store instead of Qdrant; local
sentence-transformers embedder instead of OpenAI embeddings.
"""
import json
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from jinja2 import Template

from common import iter_sessions, log, remove_code_blocks, speakers, topk_cosine
from prompts.mem0_eval_prompts import ANSWER_PROMPT
from prompts.mem0_prompts import FACT_RETRIEVAL_PROMPT, get_update_memory_messages
from .base import MemoryMethod


def get_fact_retrieval_messages(message):
    """mem0.memory.utils.get_fact_retrieval_messages"""
    return FACT_RETRIEVAL_PROMPT, f"Input:\n{message}"


def parse_messages(messages):
    """mem0.memory.utils.parse_messages"""
    response = ""
    for msg in messages:
        if msg["role"] == "system":
            response += f"system: {msg['content']}\n"
        if msg["role"] == "user":
            response += f"user: {msg['content']}\n"
        if msg["role"] == "assistant":
            response += f"assistant: {msg['content']}\n"
    return response


class _Store:
    def __init__(self):
        self.items = {}  # id -> {"text", "emb", "timestamp"}

    def matrix(self):
        ids = list(self.items)
        if not ids:
            return ids, None
        return ids, np.stack([self.items[i]["emb"] for i in ids])

    def search(self, qvec, k):
        ids, mat = self.matrix()
        idx, _ = topk_cosine(qvec, mat, k)
        return [ids[i] for i in idx]


class Mem0(MemoryMethod):
    name = "mem0"
    default_cfg = {"embed_model": "sentence-transformers/all-MiniLM-L6-v2", "batch_size": 2, "top_k": 30,
                   "build_temperature": 0.1, "build_max_tokens": 2000, "answer_max_tokens": 1024}

    def __init__(self, llm, embedder_fn=None, **cfg):
        super().__init__(llm, embedder_fn, **cfg)
        self.emb = embedder_fn(self.cfg["embed_model"])
        self.stores = {}

    # ------------------------------------------------------------------ add
    def _add(self, store, messages, timestamp):
        system_prompt, user_prompt = get_fact_retrieval_messages(parse_messages(messages))
        resp = self.llm.chat([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                             temperature=self.cfg["build_temperature"], max_tokens=self.cfg["build_max_tokens"],
                             response_format={"type": "json_object"}, tag="build")
        try:
            facts = json.loads(remove_code_blocks(resp))["facts"]
            facts = [f for f in facts if isinstance(f, str) and f.strip()]
        except Exception:
            facts = []
        if not facts:
            return

        fact_embs = {f: e for f, e in zip(facts, self.emb.encode(facts))}
        old = {}
        for f in facts:
            for mid in store.search(fact_embs[f], 5):
                old[mid] = {"id": mid, "text": store.items[mid]["text"]}
        old = list(old.values())
        temp_map = {}
        for i, item in enumerate(old):
            temp_map[str(i)] = item["id"]
            old[i] = {"id": str(i), "text": item["text"]}

        prompt = get_update_memory_messages(old, facts)
        resp = self.llm.chat([{"role": "user", "content": prompt}], temperature=self.cfg["build_temperature"],
                             max_tokens=self.cfg["build_max_tokens"], response_format={"type": "json_object"},
                             tag="build")
        try:
            actions = json.loads(remove_code_blocks(resp)) if resp.strip() else {}
        except Exception:
            actions = {}

        for a in actions.get("memory", []) if isinstance(actions, dict) else []:
            try:
                text, ev = a.get("text"), a.get("event")
                if not text:
                    continue
                if ev == "ADD":
                    e = fact_embs.get(text)
                    store.items[str(uuid.uuid4())] = {"text": text, "timestamp": timestamp,
                                                      "emb": e if e is not None else self.emb.encode(text)}
                elif ev == "UPDATE":
                    mid = temp_map[str(a.get("id"))]
                    e = fact_embs.get(text)
                    store.items[mid] = {"text": text, "timestamp": timestamp,
                                        "emb": e if e is not None else self.emb.encode(text)}
                elif ev == "DELETE":
                    store.items.pop(temp_map[str(a.get("id"))], None)
            except Exception as ex:  # hallucinated ids etc. are skipped, like the original
                log(f"[mem0][{self.sid}] skip action {a}: {ex}")

    def _build_speaker(self, sample, me):
        store = _Store()
        bs = self.cfg["batch_size"]
        sessions = list(iter_sessions(sample))
        total = sum((len(t) + bs - 1) // bs for _, _, t in sessions)
        k = 0
        for _, date_time, turns in sessions:
            msgs = [{"role": "user" if t["speaker"] == me else "assistant",
                     "content": f"{t['speaker']}: {t['text']}"} for t in turns]
            for i in range(0, len(msgs), bs):
                self._add(store, msgs[i:i + bs], date_time)
                k += 1
                self.tick(k, total, f"build[{me}]", f"memories={len(store.items)}")
        return store

    def build(self, sample):
        a, b = speakers(sample)
        with ThreadPoolExecutor(2) as ex:  # the two speaker stores are independent (as in add.py)
            fa, fb = ex.submit(self._build_speaker, sample, a), ex.submit(self._build_speaker, sample, b)
            self.stores = {a: fa.result(), b: fb.result()}
        self.speakers = (a, b)

    def state_dict(self):
        return {"speakers": self.speakers, "stores": {k: v.items for k, v in self.stores.items()}}

    def load_state_dict(self, state):
        self.speakers = tuple(state["speakers"])
        self.stores = {}
        for k, items in state["stores"].items():
            s = _Store()
            s.items = items
            self.stores[k] = s

    # ------------------------------------------------------------------ answer
    def answer(self, qa, question):
        qv = self.emb.encode(question, is_query=True)
        a, b = self.speakers
        mems = {}
        for spk in (a, b):
            st = self.stores[spk]
            mems[spk] = [f"{st.items[m]['timestamp']}: {st.items[m]['text']}" for m in st.search(qv, self.cfg["top_k"])]
        prompt = Template(ANSWER_PROMPT).render(
            speaker_1_user_id=a, speaker_2_user_id=b,
            speaker_1_memories=json.dumps(mems[a], indent=4), speaker_2_memories=json.dumps(mems[b], indent=4),
            question=question)
        pred = self.llm.chat([{"role": "system", "content": prompt}], temperature=0.0,
                             max_tokens=self.cfg["answer_max_tokens"], tag="answer")
        ctx = f"{a}:\n" + "\n".join(mems[a]) + f"\n\n{b}:\n" + "\n".join(mems[b])
        return {"prediction": pred.strip(), "context": ctx}
