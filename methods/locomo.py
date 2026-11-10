"""LoCoMo full-context baseline (snap-research/locomo, task_eval/gpt_utils.py).

Reproduces get_input_context() + get_gpt_answers() with batch_size=1:
  prompt = CONV_START_PROMPT + <conversation> + "\\n\\n" + QA_PROMPT.format(question)
  - category 2: question += " Use DATE of CONVERSATION to answer with an approximate date."
  - category 5: QA_PROMPT_CAT_5 with "(a)/(b)" options (added in run.py)
The conversation string is built exactly like the original loop (sessions end up in reverse
chronological order, turns in order, `X said, "..."` + ` and shared <caption>.`). If it exceeds
`max_context_tokens`, later sessions are dropped, as in the original (it stops adding sessions
once the budget is hit).
"""
import threading

from evalprompts.locomo_prompts import CAT2_SUFFIX, CONV_START_PROMPT, QA_PROMPT, QA_PROMPT_CAT_5
from common import iter_sessions, log, speakers
from .base import MemoryMethod

_TOK = {}
_TOK_LOCK = threading.Lock()


def _tokenizer(name):
    with _TOK_LOCK:
        if name not in _TOK:
            from transformers import AutoTokenizer
            _TOK[name] = AutoTokenizer.from_pretrained(name)
        return _TOK[name]


class LoCoMoFullContext(MemoryMethod):
    name = "locomo"
    default_cfg = {"max_context_tokens": 28000, "max_tokens": 128, "temperature": 0.0,
                   "tokenizer": None}

    def build(self, sample):
        self.sample = sample
        tok = _tokenizer(self.cfg["tokenizer"] or self.llm.model)
        n_tok = lambda s: len(tok.encode(s, add_special_tokens=False))  # noqa
        budget = self.cfg["max_context_tokens"]
        query_conv = ""
        for _, date_time, turns in iter_sessions(sample):
            query_conv += "\n\n"
            header = "DATE: " + date_time + "\n" + "CONVERSATION:\n"
            new_turns = ""
            for dialog in turns:
                turn = dialog["speaker"] + ' said, "' + dialog["text"] + '"' + "\n"
                if "blip_caption" in dialog:
                    turn += " and shared %s." % dialog["blip_caption"]
                turn += "\n"
                new_turns += turn
            candidate = header + new_turns + query_conv
            if n_tok(candidate) > budget:
                log(f"[locomo][{sample['sample_id']}] context budget reached, dropping later sessions")
                break
            query_conv = candidate
        a, b = speakers(sample)
        self.context = CONV_START_PROMPT.format(a, b) + query_conv

    def state_dict(self):
        return {"context": self.context}

    def load_state_dict(self, state):
        self.context = state["context"]

    def answer(self, qa, question):
        if qa["category"] == 5:
            q = self.context + "\n\n" + QA_PROMPT_CAT_5.format(question)
        else:
            if qa["category"] == 2:
                question = question + CAT2_SUFFIX
            q = self.context + "\n\n" + QA_PROMPT.format(question)
        pred = self.llm.chat([{"role": "user", "content": q}], temperature=self.cfg["temperature"],
                             max_tokens=self.cfg["max_tokens"], tag="answer")
        return {"prediction": pred.strip(), "context": ""}
