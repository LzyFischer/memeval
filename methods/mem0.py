"""Mem0, run through the official code (third_party/mem0 @ v0.1.118 + pip `mem0ai==0.1.118`).

Build  = evaluation/src/memzero/add.py :: MemoryADD.process_conversation      (called as is)
Answer = evaluation/src/memzero/search.py :: MemorySearch.answer_question     (called as is)

The official LoCoMo scripts talk to the hosted Mem0 platform (`MemoryClient`, needs a Mem0 account).
Here `mem0_client` is `_LocalClient`, which serves the same calls (add / search / delete_all /
update_project) with the open-source `mem0.Memory` from the same release, i.e. the library's own
extract -> update pipeline (FACT_RETRIEVAL_PROMPT, update prompt, top-5 neighbour dedup, json_object,
temperature 0.1 / top_p 0.1 / max_tokens 2000) and its default local Qdrant vector store.

Unavoidable differences from the published numbers:
  - `custom_instructions` (add.py) is a platform feature; the open-source library has no equivalent,
    so it is not applied.
  - embeddings: the platform's embedder is not public and the library default is OpenAI
    text-embedding-3-small; we use a local sentence-transformers model (`embedder` option; pass
    `embedder=openai:text-embedding-3-small` with OPENAI_API_KEY set to use OpenAI's).
  - each speaker gets its own Memory/Qdrant directory (equivalent to the user_id filter, avoids two
    threads sharing one embedded Qdrant instance); the library's telemetry-only "mem0migrations"
    collection is also put there instead of ~/.mem0 (an embedded Qdrant folder can be opened once).
LLM calls go to the vLLM endpoint through common.TrackedOpenAI (transport only).
"""
import json
import os
import sys
import threading

from common import third_party
from .base import MemoryMethod

os.environ.setdefault("MEM0_TELEMETRY", "False")

_IMPORT_LOCK = threading.Lock()
_INIT_LOCK = threading.Lock()
_MODS = {}
_DIMS = {}


def _official():
    with _IMPORT_LOCK:
        if not _MODS:
            src = os.path.join(third_party("mem0"), "evaluation", "src")
            ev = os.path.join(third_party("mem0"), "evaluation")
            for p in (ev, src):  # search.py does `from prompts import ...` (evaluation/prompts.py)
                if p not in sys.path:
                    sys.path.insert(0, p)
            import mem0
            from mem0 import Memory
            from memzero.add import MemoryADD
            from memzero.search import MemorySearch
            if getattr(mem0, "__version__", "0.1.118") not in ("0.1.118",):
                raise RuntimeError(f"expected mem0ai==0.1.118, found {mem0.__version__}")
            _MODS.update(Memory=Memory, MemoryADD=MemoryADD, MemorySearch=MemorySearch)
        return _MODS


class _LocalClient:
    """MemoryClient-compatible facade over open-source `mem0.Memory`, one instance per user_id."""

    def __init__(self, make_memory):
        self._make = make_memory
        self._mems = {}
        self._lock = threading.Lock()

    def _mem(self, user_id):
        with self._lock:
            if user_id not in self._mems:
                self._mems[user_id] = self._make(user_id)
            return self._mems[user_id]

    def update_project(self, **kwargs):  # platform-only (custom_instructions)
        return None

    def delete_all(self, user_id):
        self._mem(user_id).delete_all(user_id=user_id)

    def add(self, messages, user_id, version=None, metadata=None, enable_graph=False):
        return self._mem(user_id).add(messages, user_id=user_id, metadata=metadata)

    def search(self, query, user_id, top_k=10, filter_memories=False, **kwargs):
        res = self._mem(user_id).search(query, user_id=user_id, limit=top_k)
        return res["results"] if isinstance(res, dict) else res


class Mem0(MemoryMethod):
    name = "mem0"
    default_cfg = {"embedder": "huggingface:sentence-transformers/all-MiniLM-L6-v2",
                   "batch_size": 2,  # MemoryADD default
                   "top_k": 30}      # evaluation/Makefile: run-mem0-search --top_k 30

    @classmethod
    def preload(cls, llm, mem_dir, cfg):
        _official()

    def __init__(self, llm, embedder_fn=None, **cfg):
        super().__init__(llm, embedder_fn, **cfg)
        self.mods = _official()

    def _make_memory(self, user_id):
        provider, model = self.cfg["embedder"].split(":", 1)
        emb_cfg = {"model": model}
        dims = None
        if provider == "huggingface":  # Qdrant needs the dimension up front (library default is 1536)
            with _INIT_LOCK:
                if model not in _DIMS:
                    from sentence_transformers import SentenceTransformer
                    _DIMS[model] = SentenceTransformer(model, device="cpu").get_sentence_embedding_dimension()
            dims = emb_cfg["embedding_dims"] = _DIMS[model]
        path = os.path.join(self.store_dir, user_id)
        os.makedirs(path, exist_ok=True)
        config = {
            "llm": {"provider": "openai", "config": {"model": self.llm.model, "api_key": "EMPTY",
                                                     "openai_base_url": self.llm.client.base_url.__str__()}},
            "embedder": {"provider": provider, "config": emb_cfg},
            "vector_store": {"provider": "qdrant", "config": {
                "collection_name": "mem0", "path": os.path.join(path, "qdrant"), "on_disk": True,
                **({"embedding_model_dims": dims} if dims else {})}},
            "history_db_path": os.path.join(path, "history.db"),
        }
        # Memory.__init__ also opens a "mem0migrations" telemetry collection at <mem0_dir>/migrations_qdrant;
        # an embedded Qdrant folder can only be opened once per process, so give each instance its own.
        import mem0.memory.main as mm
        with _INIT_LOCK:
            old, mm.mem0_dir = mm.mem0_dir, path
            try:
                m = self.mods["Memory"].from_config(config)
            finally:
                mm.mem0_dir = old
        m.llm.client = self.llm.openai_client(self)
        return m

    def _client(self):
        return _LocalClient(self._make_memory)

    # ------------------------------------------------------------------ build
    def build(self, sample):
        adder = self.mods["MemoryADD"].__new__(self.mods["MemoryADD"])
        adder.mem0_client, adder.batch_size, adder.data_path, adder.data, adder.is_graph = \
            self._client(), self.cfg["batch_size"], None, None, False
        self.adder_client = adder.mem0_client
        adder.process_conversation(sample, 0)
        a, b = sample["conversation"]["speaker_a"], sample["conversation"]["speaker_b"]
        self._save_meta(a, b)

    def _save_meta(self, a, b):
        self.speakers = (a, b)
        with open(os.path.join(self.store_dir, "speakers.json"), "w") as f:
            json.dump([a, b], f)

    def save(self):
        pass  # Qdrant + history.db are already on disk

    def load(self):
        with open(os.path.join(self.store_dir, "speakers.json")) as f:
            self.speakers = tuple(json.load(f))

    # ------------------------------------------------------------------ answer
    def _searcher(self):
        if getattr(self, "_s", None) is None:
            S = self.mods["MemorySearch"]
            s = S.__new__(S)
            s.mem0_client = getattr(self, "adder_client", None) or self._client()
            s.top_k, s.filter_memories, s.is_graph = self.cfg["top_k"], False, False
            s.openai_client = self.llm.openai_client(self)
            from prompts import ANSWER_PROMPT  # evaluation/prompts.py
            s.ANSWER_PROMPT = ANSWER_PROMPT
            self._s = s
        return self._s

    def answer(self, qa, question):
        os.environ["MODEL"] = self.llm.model  # search.py reads the answer model from $MODEL
        a, b = self.speakers
        (resp, m1, m2, *_rest) = self._searcher().answer_question(
            f"{a}_0", f"{b}_0", question, qa.get("answer", ""), qa["category"])
        ctx = f"{a}:\n" + "\n".join(f"{x['timestamp']}: {x['memory']}" for x in m1) + \
              f"\n\n{b}:\n" + "\n".join(f"{x['timestamp']}: {x['memory']}" for x in m2)
        return {"prediction": (resp or "").strip(), "context": ctx}
