"""SimpleMem, run through the official code (third_party/SimpleMem @ db80b6a, aiming-lab/SimpleMem).

Build  = test_locomo10.py :: LoCoMoTester.test_sample: convert_to_dialogues(parse_conversation(...))
         -> SimpleMemSystem.add_dialogues -> finalize (MemoryBuilder: windows of 40 / overlap 2, parallel,
         LanceDB table with Qwen3-Embedding-0.6B vectors + Tantivy FTS).
Answer = LoCoMoTester._process_single_question: HybridRetriever.retrieve (planning + semantic/keyword/
         structured search + reflection; reflection off for category 5) -> AnswerGenerator.generate_answer,
         or LoCoMoTester.generate_category5_answer for category 5 (handles_cat5=True).

Settings: the official `config.py` is config.py.example executed as is, with only the endpoint lines
changed (OPENAI_API_KEY / OPENAI_BASE_URL / LLM_MODEL -> our vLLM server) and USE_STREAMING=False
(identical text, but non-streaming responses carry token usage). LLMClient's OpenAI client is swapped
for common.TrackedOpenAI (transport only). One SimpleMemSystem + LanceDB directory per conversation,
as test_locomo10.py does by clearing the store before every sample. The embedding model object is
shared by the conversations processed concurrently (same weights, encode() serialised by a lock) so
that ten copies of Qwen3-Embedding do not have to fit on the GPU.
"""
import os
import sys
import threading
import types

from common import silence_prints, third_party
from .base import MemoryMethod

_IMPORT_LOCK = threading.Lock()
_MODS = {}


class _SharedEmbedding:
    def __init__(self, real):
        self._real, self._lock = real, threading.Lock()

    def __getattr__(self, name):
        return getattr(self._real, name)

    def encode(self, *a, **k):
        with self._lock:
            return self._real.encode(*a, **k)


def _official(llm):
    with _IMPORT_LOCK:
        if not _MODS:
            root = third_party("SimpleMem")
            if root not in sys.path:
                sys.path.insert(0, root)
            cfg = types.ModuleType("config")  # the user config.py that SimpleMem's settings import first
            cfg.__file__ = os.path.join(root, "config.py.example")
            with open(cfg.__file__) as f:
                exec(compile(f.read(), cfg.__file__, "exec"), cfg.__dict__)
            cfg.OPENAI_API_KEY = "EMPTY"
            cfg.OPENAI_BASE_URL = str(llm.client.base_url)
            cfg.LLM_MODEL = llm.model
            cfg.USE_STREAMING = False
            sys.modules["config"] = cfg
            import main as sm_main
            import test_locomo10
            from simplemem.core import answer_generator, hybrid_retriever, memory_builder
            from simplemem.core.utils import embedding, llm_client
            silence_prints(sm_main, test_locomo10, answer_generator, hybrid_retriever, memory_builder,
                           embedding, llm_client)
            shared = {}
            real_cls = sm_main.EmbeddingModel

            def shared_embedding(*a, **k):  # called under _SYS_LOCK
                if "m" not in shared:
                    shared["m"] = _SharedEmbedding(real_cls(*a, **k))
                return shared["m"]

            sm_main.EmbeddingModel = shared_embedding
            _MODS.update(System=sm_main.SimpleMemSystem, Tester=test_locomo10.LoCoMoTester,
                         parse_conversation=test_locomo10.parse_conversation, config=cfg)
        return _MODS


_SYS_LOCK = threading.Lock()


class _Sample:
    def __init__(self, conversation):
        self.conversation = conversation


class SimpleMem(MemoryMethod):
    name = "simplemem"
    handles_cat5 = True
    default_cfg = {}

    @classmethod
    def preload(cls, llm, mem_dir, cfg):
        _official(llm)

    def __init__(self, llm, embedder_fn=None, **cfg):
        super().__init__(llm, embedder_fn, **cfg)
        self.mods = _official(llm)
        self.system = None

    def _make_system(self, clear):
        with _SYS_LOCK:  # the first call loads the shared embedding model
            system = self.mods["System"](db_path=os.path.join(self.store_dir, "lancedb"),
                                         table_name="memory_entries", clear_db=clear)
        system.llm_client.client = self.llm.openai_client(self)
        self.system = system
        self.tester = self.mods["Tester"](system, dataset_path="", use_llm_judge=False)

    def build(self, sample):
        self._make_system(clear=True)
        dialogues = self.tester.convert_to_dialogues(_Sample(self.mods["parse_conversation"](sample["conversation"])))
        self.system.add_dialogues(dialogues)
        self.system.finalize()
        self.tick(1, 1, "build", f"entries={len(self.system.get_all_memories())}")

    def save(self):
        pass  # LanceDB is on disk

    def load(self):
        self._make_system(clear=False)

    def answer(self, qa, question):
        # LoCoMoTester._process_single_question without the metric computation
        category = qa["category"]
        if category == 5:
            contexts = self.system.hybrid_retriever.retrieve(question, enable_reflection=False)
            adversarial_answer = qa.get("adversarial_answer") or "Unknown answer"
            answer = self.tester.generate_category5_answer(question, contexts, adversarial_answer)
        else:
            contexts = self.system.hybrid_retriever.retrieve(question)
            answer = self.system.answer_generator.generate_answer(question, contexts)
        ctx = self.system.answer_generator._format_contexts(contexts) if contexts else ""
        return {"prediction": str(answer).strip(), "context": ctx}
