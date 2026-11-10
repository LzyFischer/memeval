"""Shared utilities: vLLM (OpenAI-compatible) client, embedder, LoCoMo loading, splits, JSON helpers."""
import json
import os
import re
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime

import numpy as np
from openai import OpenAI

try:  # real-time output even when piped into `tee`
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

_LOG_LOCK = threading.Lock()


def log(msg):
    with _LOG_LOCK:
        print(f"{datetime.now().strftime('%m-%d %H:%M:%S')} {msg}", flush=True)


# ----------------------------------------------------------------------------- LLM
class LLM:
    """Thin wrapper around an OpenAI-compatible endpoint (vLLM).

    - Qwen3: thinking is disabled via chat_template_kwargs (enable_thinking=False).
    - A prompt sent only as a `system` message (mem0 / LightMem answer step) is moved to the
      `user` role, because Gemma-3's chat template has no standalone system turn.
    - Token usage is accumulated per `tag` (e.g. "build", "answer", "judge").
    """

    def __init__(self, model, base_url="http://localhost:8000/v1", api_key="EMPTY", timeout=600, max_retries=3,
                 max_concurrency=None, disable_qwen3_thinking=True):
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=api_key or "EMPTY", timeout=timeout)
        self.is_qwen3 = disable_qwen3_thinking and "qwen3" in model.lower()
        self.max_retries = max_retries
        self._sem = threading.Semaphore(max_concurrency) if max_concurrency else None
        self.usage = defaultdict(lambda: defaultdict(int))
        self._lock = threading.Lock()

    def chat(self, messages, temperature=0.0, max_tokens=2048, response_format=None, tag="other"):
        if all(m["role"] == "system" for m in messages):
            messages = [{"role": "user", "content": m["content"]} for m in messages]
        kwargs = dict(model=self.model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        if self.is_qwen3:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        if response_format is not None:
            kwargs["response_format"] = response_format
        last_err = None
        for attempt in range(self.max_retries):
            try:
                if self._sem:
                    with self._sem:
                        resp = self.client.chat.completions.create(**kwargs)
                else:
                    resp = self.client.chat.completions.create(**kwargs)
                text = resp.choices[0].message.content or ""
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
                # some endpoints (e.g. Tinker's OAI API) inline the reasoning and only keep the closing tag
                text = text.split("</think>")[-1].strip()
                if resp.usage is not None:
                    with self._lock:
                        u = self.usage[tag]
                        u["calls"] += 1
                        u["prompt_tokens"] += resp.usage.prompt_tokens or 0
                        u["completion_tokens"] += resp.usage.completion_tokens or 0
                return text
            except Exception as e:  # noqa
                last_err = e
                # structured output not supported / schema rejected -> retry without it
                if response_format is not None and "response_format" in kwargs and "400" in str(e):
                    kwargs.pop("response_format")
                    continue
                time.sleep(2 * (attempt + 1))
        log(f"[LLM] {self.model}: request failed after retries: {last_err}")
        return ""

    def usage_dict(self):
        return {k: dict(v) for k, v in self.usage.items()}


def load_judge_config(path="configs/judge.json"):
    """Judge endpoint config. The API key can also come from the env var named in `api_key_env`."""
    with open(path) as f:
        cfg = json.load(f)
    key = cfg.get("api_key", "")
    env = os.environ.get(cfg.get("api_key_env", "TINKER_API_KEY"))
    if env and (not key or key.startswith("YOUR_")):
        cfg["api_key"] = env
    if not cfg.get("api_key") or cfg["api_key"].startswith("YOUR_"):
        raise ValueError(f"No judge API key: fill `api_key` in {path} or export {cfg.get('api_key_env', 'TINKER_API_KEY')}")
    return cfg


def make_judge_llm(cfg):
    return LLM(cfg["model"], cfg["base_url"], api_key=cfg["api_key"], timeout=cfg.get("timeout", 300),
               max_retries=cfg.get("max_retries", 5), max_concurrency=cfg.get("max_concurrency", 8),
               disable_qwen3_thinking=False)


# ----------------------------------------------------------------------------- embeddings
_EMBEDDERS = {}
_EMB_LOCK = threading.Lock()


class Embedder:
    """sentence-transformers wrapper; returns L2-normalised float32 vectors (cosine == dot)."""

    def __init__(self, name, device=None):
        from sentence_transformers import SentenceTransformer

        self.name = name
        self.model = SentenceTransformer(name, device=device)
        self.tokenizer = self.model.tokenizer
        self.has_query_prompt = "query" in getattr(self.model, "prompts", {})
        self._lock = threading.Lock()

    def encode(self, texts, is_query=False):
        single = isinstance(texts, str)
        texts = [texts] if single else list(texts)
        if not texts:
            return np.zeros((0, self.model.get_sentence_embedding_dimension()), dtype=np.float32)
        kw = {"prompt_name": "query"} if (is_query and self.has_query_prompt) else {}
        with self._lock:
            v = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                                  batch_size=64, show_progress_bar=False, **kw)
        v = v.astype(np.float32)
        return v[0] if single else v


def get_embedder(name, device=None):
    with _EMB_LOCK:
        if name not in _EMBEDDERS:
            _EMBEDDERS[name] = Embedder(name, device)
        return _EMBEDDERS[name]


def topk_cosine(query_vec, matrix, k):
    """Return indices of the top-k rows of `matrix` by dot product (vectors are normalised)."""
    if matrix is None or len(matrix) == 0:
        return np.array([], dtype=int), np.array([])
    sims = matrix @ query_vec
    k = min(k, len(sims))
    idx = np.argsort(-sims)[:k]
    return idx, sims[idx]


# ----------------------------------------------------------------------------- JSON helpers
def remove_code_blocks(content):
    """mem0.memory.utils.remove_code_blocks"""
    m = re.match(r"^```[a-zA-Z0-9]*\n([\s\S]*?)\n```$", content.strip())
    return m.group(1).strip() if m else content.strip()


def extract_json(text):
    """Best-effort JSON extraction (code fences, leading/trailing chatter)."""
    if not text:
        raise ValueError("empty response")
    t = text.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", t)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    starts = [i for i in (t.find("{"), t.find("[")) if i != -1]
    if not starts:
        raise ValueError(f"no JSON found in: {text[:200]}")
    s = min(starts)
    end_char = "}" if t[s] == "{" else "]"
    e = t.rfind(end_char)
    return json.loads(t[s:e + 1])


# ----------------------------------------------------------------------------- LoCoMo data
def load_locomo(path):
    with open(path) as f:
        return json.load(f)


def parse_locomo_time(s):
    """'1:56 pm on 8 May, 2023' -> datetime"""
    s = s.strip().strip("()")
    for fmt in ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %b, %Y"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise ValueError(f"cannot parse LoCoMo time: {s}")


def iter_sessions(sample):
    """Yield (session_idx, date_time_str, turns) in chronological order."""
    conv = sample["conversation"]
    nums = sorted(int(k.split("_")[1]) for k in conv
                  if k.startswith("session_") and not k.endswith("date_time") and isinstance(conv[k], list))
    for n in nums:
        yield n, conv[f"session_{n}_date_time"], conv[f"session_{n}"]


def speakers(sample):
    return sample["conversation"]["speaker_a"], sample["conversation"]["speaker_b"]


def gold_answer(qa):
    if qa["category"] == 5:
        return "Not mentioned in the conversation"
    return str(qa.get("answer", ""))


# ----------------------------------------------------------------------------- splits
def load_split(split_file, split_name):
    """Return {sample_id: None | set(qa_idx)} or None (= everything).

    Accepted formats:
      {"train": [...], "test": [...]}   or a bare list (treated as the requested split)
    where each list element is either
      "conv-26"                                    -> all QAs of that conversation
      {"sample_id": "conv-26", "qa_idx": [0, 3]}   -> only these QA indices
    """
    if not split_file:
        return None
    with open(split_file) as f:
        obj = json.load(f)
    items = obj if isinstance(obj, list) else obj[split_name]
    sel = {}
    for it in items:
        if isinstance(it, str):
            sel[it] = None
        else:
            sid = it["sample_id"]
            idx = it.get("qa_idx")
            if idx is None:
                sel[sid] = None
            elif not (sid in sel and sel[sid] is None):
                sel[sid] = (sel.get(sid) or set()) | set(idx)
    return sel


def select_qas(sample, selection, categories):
    """List of (qa_idx, qa) to evaluate for this sample."""
    if selection is not None and sample["sample_id"] not in selection:
        return []
    allowed = None if selection is None else selection[sample["sample_id"]]
    out = []
    for i, qa in enumerate(sample["qa"]):
        if allowed is not None and i not in allowed:
            continue
        if qa["category"] not in categories:
            continue
        out.append((i, qa))
    return out


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)
