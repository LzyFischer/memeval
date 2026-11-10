import os
import pickle
import time

from common import log


class MemoryMethod:
    """One instance per conversation.

    build(sample)          : construct the memory from the whole conversation
    answer(qa, question)   : -> {"prediction": str, "context": str}
    `question` is qa["question"], already rewritten by run.py for category-5 (LoCoMo option format)
    unless the method sets handles_cat5=True (then it receives the raw question).

    Persistence: run.py gives every conversation its own directory `self.store_dir` (set before
    build/load). Methods backed by an official implementation keep that implementation's own store
    there (Qdrant / LanceDB / pickles); the default save/load pickles `state_dict()`.
    """

    name = "base"
    handles_cat5 = False
    default_cfg = {}

    def __init__(self, llm, embedder_fn=None, **cfg):
        self.llm = llm
        self.embedder_fn = embedder_fn  # callable(name) -> Embedder (lazy, shared)
        self.cfg = {**self.default_cfg, **{k: v for k, v in cfg.items() if v is not None}}
        self.sample = None
        self.sid = "?"            # set by run.py
        self.store_dir = None     # set by run.py
        self.phase = "build"      # token-usage tag, switched to "answer" by run.py
        self.log_interval = 30    # seconds between progress lines (set by run.py)
        self._last_tick = {}

    def tick(self, i, n, stage="build", extra=""):
        """Throttled progress line: at most one per `log_interval` seconds per stage (+ the final one)."""
        now = time.time()
        if i >= n or now - self._last_tick.get(stage, 0) >= self.log_interval:
            self._last_tick[stage] = now
            log(f"[{self.name}][{self.sid}] {stage} {i}/{n} ({100 * i / max(n, 1):.0f}%) {extra}".rstrip())

    # --- persistence -------------------------------------------------------
    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        pass

    def save(self):
        with open(os.path.join(self.store_dir, "state.pkl"), "wb") as f:
            pickle.dump(self.state_dict(), f)

    def load(self):
        with open(os.path.join(self.store_dir, "state.pkl"), "rb") as f:
            self.load_state_dict(pickle.load(f))

    # --- interface ----------------------------------------------------------
    def build(self, sample):
        raise NotImplementedError

    def answer(self, qa, question):
        raise NotImplementedError
