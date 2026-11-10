"""LightMem, run through the official code (third_party/LightMem @ 8449d57, zjunlp/LightMem).

Build  = experiments/locomo/add_locomo.py :: process_single_sample (called as is): load_lightmem config
         (LLMLingua-2 pre-compression rate 0.6 shared with the LLMLingua-2 topic segmenter, 512-token
         buffers, messages_use=user_only, METADATA_GENERATE_PROMPT_locomo, Qdrant, offline update) ->
         add_memory turn by turn -> backup to qdrant_pre_update -> construct_update_queue_all_entries ->
         offline_update_all_entries(score_threshold=0.9). extraction_mode="flat", no summaries: the
         configuration of the README's "LightMem Mode" results.
Answer = experiments/locomo/search_locomo.py with the README's reported setting (`--qdrant-dir
         ./qdrant_post_update --retrieval-mode combined --total-limit 60 --embedder huggingface
         all-MiniLM-L6-v2`): QdrantEntryLoader.load_entries -> retrieve_combined ->
         build_prompt_with_speaker_memories -> one system message, temperature 0.0 (the same call
         process_sample makes; process_sample itself is not used because it also runs its own judge).

Module-level settings of add_locomo.py that the README asks users to edit (API_KEYS / API_BASE_URL /
LLM_MODEL / model paths / output directories) are set to our vLLM server, the HF model ids below and
<memory dir>/qdrant_{pre,post}_update. The memory manager's OpenAI client is swapped for
common.TrackedOpenAI (transport only). The official scripts skip category 5; here run.py rewrites a
category-5 question into LoCoMo's (a)/(b) form when CATEGORIES includes 5.
"""
import argparse
import gc
import importlib
import os
import sys
import threading

from common import log, third_party
from .base import MemoryMethod

_IMPORT_LOCK = threading.Lock()
_MODS = {}
_OWNER = threading.local()


def _official(llm, mem_dir):
    with _IMPORT_LOCK:
        if _MODS:
            return _MODS
        root = third_party("LightMem")
        exp = os.path.join(root, "experiments", "locomo")
        for p in (os.path.join(root, "src"), exp):
            if p not in sys.path:
                sys.path.insert(0, p)
        # both scripts create ./logs (and add_locomo ./qdrant_*) relative to the cwd at import time;
        # import them from inside the memory directory (preload() runs before any worker thread starts)
        sandbox = os.path.join(os.path.abspath(mem_dir), "_lightmem_scripts")
        os.makedirs(sandbox, exist_ok=True)
        cwd = os.getcwd()
        os.chdir(sandbox)
        try:
            add = importlib.import_module("add_locomo")
            search = importlib.import_module("search_locomo")
        finally:
            os.chdir(cwd)
        import logging  # search_locomo's basicConfig also echoes every INFO line to stdout; keep its log file only
        root_logger = logging.getLogger()
        for h in list(root_logger.handlers):
            if type(h) is logging.StreamHandler:
                root_logger.removeHandler(h)
        cfg = _MODS.setdefault("cfg", {})
        add.API_KEYS = ["EMPTY"]
        add.API_BASE_URL = str(llm.client.base_url)
        add.LLM_MODEL = llm.model
        add.QDRANT_PRE_UPDATE_DIR = os.path.join(os.path.abspath(mem_dir), "qdrant_pre_update")
        add.QDRANT_POST_UPDATE_DIR = os.path.join(os.path.abspath(mem_dir), "qdrant_post_update")
        os.makedirs(add.QDRANT_PRE_UPDATE_DIR, exist_ok=True)
        os.makedirs(add.QDRANT_POST_UPDATE_DIR, exist_ok=True)
        add.RUN_LOG_DIR = os.path.join(os.path.abspath(mem_dir), "lightmem_logs")
        os.makedirs(add.RUN_LOG_DIR, exist_ok=True)
        orig_load = add.load_lightmem

        def load_lightmem(*a, **k):  # same config, then route the manager's requests to vLLM
            lm = orig_load(*a, **k)
            owner = getattr(_OWNER, "method", None)
            if owner is not None:
                lm.manager.client = owner.llm.openai_client(owner)
            return lm

        add.load_lightmem = load_lightmem
        _MODS.update(add=add, search=search, cfg=cfg)
        return _MODS


class LightMem(MemoryMethod):
    name = "lightmem"
    default_cfg = {"llmlingua_model": "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
                   "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                   "device": "cuda",
                   "total_limit": 60, "retrieval_mode": "combined", "limit_per_speaker": 30}
    max_workers = 5  # add_locomo.py MAX_WORKERS (each worker holds its own LLMLingua-2 + embedder on the GPU)

    @classmethod
    def preload(cls, llm, mem_dir, cfg):
        mods = _official(llm, mem_dir)
        c = {**cls.default_cfg, **cfg}
        mods["add"].LLMLINGUA_MODEL_PATH = c["llmlingua_model"]
        mods["add"].EMBEDDING_MODEL_PATH = c["embedding_model"]

    def __init__(self, llm, embedder_fn=None, **cfg):
        super().__init__(llm, embedder_fn, **cfg)
        self.mods = _MODS
        if not self.mods:
            raise RuntimeError("LightMem.preload() must run first (run.py does this)")

    # ------------------------------------------------------------------ build
    def build(self, sample):
        add = self.mods["add"]
        args = argparse.Namespace(extraction_mode="flat", enable_summary=False, summary_time_window=3600,
                                  summary_top_k_seeds=15, workers=1)
        _OWNER.method = self
        try:
            res = add.process_single_sample(sample, "EMPTY", args)
        finally:
            _OWNER.method = None
            gc.collect()  # release the embedded Qdrant folder before search opens it again
        if res.get("status") != "success":
            raise RuntimeError(f"LightMem build failed for {self.sid}: {res.get('error')}")
        log(f"[lightmem][{self.sid}] entries: pre-update={res['pre_update_count']} "
            f"post-update={res['post_update_count']}")
        self._init_search()

    def save(self):
        pass  # qdrant_pre_update / qdrant_post_update are on disk

    def load(self):
        self._init_search()

    # ------------------------------------------------------------------ answer
    def _init_search(self):
        s, add = self.mods["search"], self.mods["add"]
        from lightmem.configs.text_embedder.base_config import BaseTextEmbedderConfig
        from lightmem.factory.text_embedder.huggingface import TextEmbedderHuggingface
        with _IMPORT_LOCK:
            if "retriever" not in self.mods:
                embedder = TextEmbedderHuggingface(BaseTextEmbedderConfig(
                    model=self.cfg["embedding_model"], embedding_dims=384,
                    model_kwargs={"device": self.cfg["device"]}))
                lock, embed = threading.Lock(), embedder.embed

                def locked_embed(*a, **k):  # one embedder shared by the conversations answered in parallel
                    with lock:
                        return embed(*a, **k)

                embedder.embed = locked_embed
                self.mods["retriever"] = s.VectorRetriever(embedder)
            loader = s.QdrantEntryLoader(add.QDRANT_POST_UPDATE_DIR)
            self.entries = loader.load_entries(self.sid, with_vectors=True)
        self.retriever = self.mods["retriever"]
        self.answer_client = self.llm.openai_client(self)

    def answer(self, qa, question):
        s = self.mods["search"]
        if self.cfg["retrieval_mode"] == "per-speaker":
            retrieved = s.retrieve_by_speaker(self.entries, self.retriever, question, self.cfg["limit_per_speaker"])
        else:
            retrieved = s.retrieve_combined(self.entries, self.retriever, question, self.cfg["total_limit"])
        user_prompt = s.build_prompt_with_speaker_memories(question, retrieved, enable_summary=False)
        response = self.answer_client.chat.completions.create(
            model=self.llm.model, messages=[{"role": "system", "content": user_prompt}], temperature=0.0)
        return {"prediction": (response.choices[0].message.content or "").strip(), "context": user_prompt}
