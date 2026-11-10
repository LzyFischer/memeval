"""LightMem (zjunlp/LightMem @ 8449d57, experiments/locomo/{add,search}_locomo.py), simplified in-process.

Pipeline (config from add_locomo.py):
  1. Pre-compression: LLMLingua-2 on every user message, rate=0.6 (optional, needs `pip install llmlingua`).
  2. Sensory buffer (512 tokens) -> topic segmentation. Original = coarse boundaries from LLMLingua-2
     attention + fine boundaries from embedding similarity of consecutive turns (threshold 0.2 -> 0.5).
     SIMPLIFICATION: we only use the fine (embedding) boundaries.
  3. Short-term buffer (512 tokens) -> one extraction call per full buffer with
     METADATA_GENERATE_PROMPT_locomo (system) + "--- Topic k ---\\n[ts, Wkd] id.Speaker: msg" (user),
     messages_use="user_only", json_object.
  4. Offline update ("sleep-time"): each entry gets an update queue = top-20 earlier entries (keep 10);
     an entry is revised by UPDATE_PROMPT using every later entry whose queue contains it with score >= 0.9.
  5. Retrieval: combined top-60 by embedding; ANSWER_PROMPT (grouped by speaker, "[Memory recorded on: ...]"),
     single system message, temperature 0.
Each LoCoMo turn is fed as (user=turn, assistant="") exactly like extract_locomo_sessions().
"""
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import numpy as np

from common import extract_json, log, iter_sessions, parse_locomo_time, topk_cosine
from prompts.lightmem_prompts import ANSWER_PROMPT, METADATA_GENERATE_PROMPT_locomo, UPDATE_PROMPT
from .base import MemoryMethod

_COMPRESSORS = {}
_C_LOCK = threading.Lock()


def _get_compressor(name):
    with _C_LOCK:
        if name not in _COMPRESSORS:
            from llmlingua import PromptCompressor
            _COMPRESSORS[name] = (PromptCompressor(model_name=name, use_llmlingua2=True), threading.Lock())
        return _COMPRESSORS[name]


class LightMem(MemoryMethod):
    name = "lightmem"
    default_cfg = {"embed_model": "sentence-transformers/all-MiniLM-L6-v2",
                   "compress": True, "compress_rate": 0.6,
                   "llmlingua_model": "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
                   "senmem_tokens": 512, "shortmem_tokens": 512,
                   "update": True, "update_top_k": 20, "update_keep_n": 10, "update_threshold": 0.9,
                   "total_limit": 60, "workers": 5, "build_max_tokens": 8192, "answer_max_tokens": 1024}

    def __init__(self, llm, embedder_fn=None, **cfg):
        super().__init__(llm, embedder_fn, **cfg)
        self.emb = embedder_fn(self.cfg["embed_model"])
        self.entries = []

    # ------------------------------------------------------------------ helpers
    def _ntok(self, text):
        return len(self.tok.encode(text, add_special_tokens=False))

    def _compress(self, text):
        if not self.cfg["compress"] or not text.strip():
            return text
        comp, lock = _get_compressor(self.cfg["llmlingua_model"])
        try:
            with lock:
                out = comp.compress_prompt([text], rate=self.cfg["compress_rate"], target_token=-1,
                                           instruction="")["compressed_prompt"]
            return out.strip() or text
        except Exception as e:
            log(f"[lightmem][{self.sid}] compress error, keep original: {e}")
            return text

    # sensory buffer: SenMemBufferManager.add_messages / cut_with_segmenter (fine boundaries only)
    def _cut(self, force=False):
        buf = self.sen_buf
        if not buf:
            return []
        turns = [buf[i]["content"] + " " + buf[i + 1]["content"] for i in range(0, len(buf) - 1, 2)]
        if len(turns) < 2:
            segs, self.sen_buf, self.sen_tok = [buf[:]], [], 0
            return segs
        embs = self.emb.encode(turns)
        sims = (embs[:-1] * embs[1:]).sum(-1)
        bounds, thr = [], 0.2
        while thr <= 0.5 and not bounds:
            bounds = [i + 1 for i, s in enumerate(sims) if s < thr]
            thr += 0.05
        if not bounds:
            segs, self.sen_buf, self.sen_tok = [buf[:]], [], 0
            return segs
        segs, start = [], 0
        for b in sorted(set(bounds)):
            segs.append(buf[start:2 * b])
            start = 2 * b
        if force:
            segs.append(buf[start:])
            start = len(buf)
        self.sen_buf = buf[start:]
        self.sen_tok = sum(self._ntok(m["content"]) for m in self.sen_buf if m["role"] == "user")
        return [s for s in segs if s]

    def _sen_add(self, pair):
        """pair = [user_msg, assistant_msg]"""
        segs = []
        n = self._ntok(pair[0]["content"])
        if self.sen_tok + n > self.cfg["senmem_tokens"] and self.sen_buf:
            segs = self._cut()
        if not self.sen_buf and n > self.cfg["senmem_tokens"]:
            return segs + [pair]  # oversize message -> its own segment
        self.sen_buf.extend(pair)
        self.sen_tok += n
        return segs

    # short-term buffer: ShortMemBufferManager.add_segments
    def _short_add(self, segs, force=False):
        for seg in segs:
            n = self._ntok(" ".join(m["content"] for m in seg if m["role"] == "user"))
            if self.short_tok + n > self.cfg["shortmem_tokens"] and self.short_buf:
                self.batches.append(self.short_buf)
                self.short_buf, self.short_tok = [], 0
            self.short_buf.append(seg)
            self.short_tok += n
        if force and self.short_buf:
            self.batches.append(self.short_buf)
            self.short_buf, self.short_tok = [], 0

    # ------------------------------------------------------------------ extraction
    def _extract(self, batch, topic_ids):
        # assign_sequence_numbers_with_timestamps: +500ms per message within the same session
        seq, per_session, lines_by_topic, seq2msg = 0, {}, [], {}
        for seg, tid in zip(batch, topic_ids):
            lines = []
            for m in seg:
                k = per_session.get(m["session_time"], 0)
                per_session[m["session_time"]] = k + 1
                dt = m["base_dt"] + timedelta(milliseconds=500 * k)
                m["time_stamp"], m["weekday"] = dt.isoformat(timespec="milliseconds"), dt.strftime("%a")
                m["sequence_number"] = seq
                if m["role"] == "user":
                    seq2msg[seq // 2] = m
                    lines.append(f"[{m['time_stamp']}, {m['weekday']}] {seq // 2}.{m['speaker_name']}: {m['content']}")
                seq += 1
            lines_by_topic.append(f"--- Topic {tid} ---\n" + "\n".join(lines))
        resp = self.llm.chat([{"role": "system", "content": METADATA_GENERATE_PROMPT_locomo},
                              {"role": "user", "content": "\n".join(lines_by_topic)}],
                             temperature=0.0, max_tokens=self.cfg["build_max_tokens"],
                             response_format={"type": "json_object"}, tag="build")
        try:
            data = extract_json(resp)
            data = data.get("data", []) if isinstance(data, dict) else data
        except Exception:
            data = []
        out = []
        for item in data:
            if not isinstance(item, dict) or not item.get("fact"):
                continue
            try:
                src = seq2msg.get(int(item.get("source_id")))
            except Exception:
                src = None
            src = src or next(iter(seq2msg.values()))
            out.append({"memory": item["fact"], "time_stamp": src["time_stamp"], "weekday": src["weekday"],
                        "speaker_name": src["speaker_name"],
                        "float_time_stamp": datetime.fromisoformat(src["time_stamp"]).timestamp()})
        return out

    # ------------------------------------------------------------------ offline update
    def _offline_update(self):
        E = self.entries
        if len(E) < 2:
            return
        mat = np.stack([e["emb"] for e in E])
        ts = np.array([e["float_time_stamp"] for e in E])
        queues = []
        for i, e in enumerate(E):  # construct_update_queue_all_entries: earlier-or-equal timestamps only
            sims = mat @ e["emb"]
            cand = [j for j in np.argsort(-sims) if j != i and ts[j] <= ts[i]][: self.cfg["update_top_k"]]
            queues.append([(j, float(sims[j])) for j in cand][: self.cfg["update_keep_n"]])
        sources = {i: [] for i in range(len(E))}
        for other, q in enumerate(queues):
            for j, s in q:
                if s >= self.cfg["update_threshold"]:
                    sources[j].append(other)

        def upd(i):
            if not sources[i]:
                return i, None
            user = (f"Target memory:{E[i]['memory']}\n" + "Candidate memories:\n" +
                    "\n".join(f"- {E[o]['memory']}" for o in sources[i]))
            resp = self.llm.chat([{"role": "system", "content": UPDATE_PROMPT}, {"role": "user", "content": user}],
                                 temperature=0.0, max_tokens=1024, response_format={"type": "json_object"},
                                 tag="build")
            try:
                r = extract_json(resp)
                return i, r if isinstance(r, dict) and "action" in r else {"action": "ignore"}
            except Exception:
                return i, {"action": "ignore"}

        n_upd = sum(bool(v) for v in sources.values())
        log(f"[lightmem][{self.sid}] offline update: {n_upd}/{len(E)} entries have candidates >= {self.cfg['update_threshold']}")
        cnt = [0]

        def upd_logged(i):
            r = upd(i)
            if r[1] is not None:
                cnt[0] += 1
                self.tick(cnt[0], n_upd, "update")
            return r

        with ThreadPoolExecutor(self.cfg["workers"]) as ex:
            results = list(ex.map(upd_logged, range(len(E))))
        deleted = set()
        for i, r in results:
            if not r:
                continue
            if r.get("action") == "delete":
                deleted.add(i)
            elif r.get("action") == "update" and r.get("new_memory"):
                nm = r["new_memory"]
                E[i]["memory"] = nm if isinstance(nm, str) else str(nm)  # vector is kept, as in the original
        self.entries = [e for i, e in enumerate(E) if i not in deleted]
        log(f"[lightmem][{self.sid}] offline update: updated={sum(1 for _, r in results if r and r.get('action') == 'update')} "
            f"deleted={len(deleted)} -> {len(self.entries)} entries")

    # ------------------------------------------------------------------ build
    def build(self, sample):
        self.tok = self.emb.tokenizer
        if self.cfg["compress"]:
            self.tok = _get_compressor(self.cfg["llmlingua_model"])[0].tokenizer
        self.sen_buf, self.sen_tok, self.short_buf, self.short_tok, self.batches = [], 0, [], 0, []
        sessions = list(iter_sessions(sample))
        n_turns, k = sum(len(t) for _, _, t in sessions), 0
        for s_i, (_, date_time, turns) in enumerate(sessions):
            base = parse_locomo_time(date_time)
            for t_i, t in enumerate(turns):
                content = t["text"]
                if t.get("blip_caption"):
                    content = f"{content} (image description: {t['blip_caption']})"
                meta = {"speaker_name": t["speaker"], "session_time": date_time, "base_dt": base}
                pair = [{"role": "user", "content": self._compress(content), **meta},
                        {"role": "assistant", "content": "", **meta}]
                last = s_i == len(sessions) - 1 and t_i == len(turns) - 1
                segs = self._sen_add(pair)
                if last:
                    segs += self._cut(force=True)
                self._short_add(segs, force=last)
                k += 1
                self.tick(k, n_turns, "compress+segment", f"batches={len(self.batches)}")
        topic_ids, k = [], 0
        for b in self.batches:
            topic_ids.append(list(range(k, k + len(b))))
            k += len(b)
        done = [0]

        def _extract_logged(b, t):
            out = self._extract(b, t)
            done[0] += 1
            self.tick(done[0], len(self.batches), "extract", f"facts+={len(out)}")
            return out

        with ThreadPoolExecutor(self.cfg["workers"]) as ex:
            facts = [f for r in ex.map(_extract_logged, self.batches, topic_ids) for f in r]
        embs = self.emb.encode([f["memory"] for f in facts]) if facts else []
        for f, e in zip(facts, embs):
            f["emb"] = e
        self.entries = facts
        self.n_pre_update = len(facts)
        if self.cfg["update"]:
            self._offline_update()
        del self.sen_buf, self.short_buf, self.batches

    def state_dict(self):
        return {"entries": self.entries}

    def load_state_dict(self, s):
        self.entries = s["entries"]

    # ------------------------------------------------------------------ answer
    @staticmethod
    def _fmt(entries):
        out = []
        for e in entries:
            d = datetime.fromisoformat(e["time_stamp"]).strftime("%d %B %Y")
            out.append(f"[Memory recorded on: {d}, {e['weekday']}]\n{e['memory']}".strip())
        return "\n\n".join(out)

    def answer(self, qa, question):
        mat = np.stack([e["emb"] for e in self.entries]) if self.entries else None
        idx, _ = topk_cosine(self.emb.encode(question, is_query=True), mat, self.cfg["total_limit"])
        groups = {}
        for i in idx:
            e = self.entries[i]
            groups.setdefault(e["speaker_name"], []).append(e)
        names = list(groups)
        n1 = names[0] if names else "Speaker 1"
        n2 = names[1] if len(names) > 1 else "Speaker 2"
        m1 = self._fmt(groups[n1]) if n1 in groups else "No memories available."
        m2 = self._fmt(groups[n2]) if n2 in groups else "No memories available."
        prompt = ANSWER_PROMPT.format(speaker_1_name=n1, speaker_1_memories=m1, speaker_2_name=n2,
                                      speaker_2_memories=m2, question=question)
        pred = self.llm.chat([{"role": "system", "content": prompt}], temperature=0.0,
                             max_tokens=self.cfg["answer_max_tokens"], tag="answer")
        return {"prediction": pred.strip(), "context": f"{n1}:\n{m1}\n\n{n2}:\n{m2}"}
