"""A-Mem, run through the official code (third_party/A-mem @ 0c8039f, WujiangXu/A-mem).

Build  = test_advanced.py :: evaluate_dataset's memory-construction loop over
         load_dataset.parse_conversation(...), calling advancedMemAgent.add_memory
         ("Speaker " + speaker + "says : " + text, time=session date_time), then the same
         memory / retriever cache files (pickle + SimpleEmbeddingRetriever.save).
Answer = advancedMemAgent.answer_question (keyword query -> find_related_memories_raw(k=10) ->
         category-specific prompt, json_schema, temperature 0.7 / cat-5 0.5) + the same
         json.loads(...)["answer"] fallback as evaluate_dataset.

backend="openai" (memory_layer.OpenAIController: system "You must respond with a JSON object.",
json_schema response_format, max_tokens 1000), with its client swapped for common.TrackedOpenAI
so the requests reach vLLM (transport only). Embeddings: all-MiniLM-L6-v2, as in the original.
PerLTQA categories (>= 11) are passed as category 4, the generic short-answer prompt (the original
asserts category in 1..5).
"""
import json
import os
import pickle
import sys
import threading

from common import silence_prints, third_party
from .base import MemoryMethod

_IMPORT_LOCK = threading.Lock()
_MODS = {}


def _official():
    with _IMPORT_LOCK:
        if not _MODS:
            root = third_party("A-mem")
            if root not in sys.path:
                sys.path.insert(0, root)
            os.environ.setdefault("OPENAI_API_KEY", "EMPTY")  # OpenAIController refuses to start without one
            import test_advanced
            import load_dataset
            import memory_layer
            silence_prints(test_advanced, memory_layer)
            _MODS.update(agent=test_advanced.advancedMemAgent, parse_conversation=load_dataset.parse_conversation)
        return _MODS


class AMem(MemoryMethod):
    name = "amem"
    handles_cat5 = True
    default_cfg = {"retrieve_k": 10, "temperature_c5": 0.5}  # test_advanced.py argparse defaults

    @classmethod
    def preload(cls, llm, mem_dir, cfg):
        _official()

    def __init__(self, llm, embedder_fn=None, **cfg):
        super().__init__(llm, embedder_fn, **cfg)
        mods = _official()
        self.agent = mods["agent"](llm.model, "openai", self.cfg["retrieve_k"], self.cfg["temperature_c5"])
        self.agent.memory_system.llm_controller.llm.client = llm.openai_client(self)
        self.agent.retriever_llm.llm.client = llm.openai_client(self)
        self.parse_conversation = mods["parse_conversation"]

    def _paths(self):
        d = self.store_dir
        return (os.path.join(d, "memory_cache.pkl"), os.path.join(d, "retriever_cache.pkl"),
                os.path.join(d, "retriever_cache_embeddings.npy"))

    def build(self, sample):
        conv = self.parse_conversation(sample["conversation"])
        total = sum(len(s.turns) for s in conv.sessions.values())
        k = 0
        for _, turns in conv.sessions.items():
            for turn in turns.turns:
                turn_datatime = turns.date_time
                conversation_tmp = "Speaker " + turn.speaker + "says : " + turn.text
                self.agent.add_memory(conversation_tmp, time=turn_datatime)
                k += 1
                self.tick(k, total, "build", f"notes={len(self.agent.memory_system.memories)} "
                                             f"evolutions={self.agent.memory_system.evo_cnt}")

    def save(self):
        mem_f, ret_f, emb_f = self._paths()
        with open(mem_f, "wb") as f:
            pickle.dump(self.agent.memory_system.memories, f)
        self.agent.memory_system.retriever.save(ret_f, emb_f)

    def load(self):
        mem_f, ret_f, emb_f = self._paths()
        with open(mem_f, "rb") as f:
            self.agent.memory_system.memories = pickle.load(f)
        self.agent.memory_system.retriever = self.agent.memory_system.retriever.load(ret_f, emb_f)

    def answer(self, qa, question):
        cat = qa["category"] if qa["category"] in (1, 2, 3, 4, 5) else 4
        final_answer = qa.get("adversarial_answer") if cat == 5 else qa.get("answer")  # QA.final_answer
        prediction, user_prompt, raw_context = self.agent.answer_question(question, cat, final_answer)
        try:
            prediction = json.loads(prediction)["answer"]
        except Exception:
            pass
        return {"prediction": str(prediction).strip(), "context": raw_context}
