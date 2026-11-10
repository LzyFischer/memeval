"""LLM-as-judge pass over a predictions.jsonl (default judge: DeepSeek on Tinker, see configs/judge.json).

Fills `judge` for every record where it is missing / failed, rewrites the file, updates summary.json.
Runs automatically at the end of run.py; use this script to (re-)judge later, e.g. after the vLLM
server is gone or when some Tinker calls failed:

  python judge.py outputs/mem0/Qwen3-8B/conv_t3_seed0-test_default/predictions.jsonl
  python judge.py "outputs/*/*/*/predictions.jsonl"          # everything
  python judge.py <file> --redo                              # re-judge all records
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time  # noqa: E402
import threading  # noqa: E402

from common import load_judge_config, log, make_judge_llm, save_json  # noqa: E402
from evaluate import llm_judge, print_summary, summarize  # noqa: E402


def judge_predictions(pred_path, judge_llm, judge_cfg, redo=False, workers=None, keys=None):
    recs = [json.loads(l) for l in open(pred_path)]
    todo = [r for r in recs if (redo or r.get("judge") is None)
            and (keys is None or (r["sample_id"], r["qa_idx"]) in keys)]
    log(f"[judge] {pred_path}: {len(todo)} / {len(recs)} records to judge with {judge_cfg['model']}")
    st = {"n": 0, "ok": 0, "fail": 0, "last": 0.0, "t0": time.time()}
    lock = threading.Lock()

    def one(r):
        r["judge"] = llm_judge(judge_llm, r["question"], r["answer"], r["prediction"], judge_cfg)
        with lock:
            st["n"] += 1
            if r["judge"] is None:
                st["fail"] += 1
            else:
                st["ok"] += r["judge"]
            now = time.time()
            if st["n"] == len(todo) or now - st["last"] >= 30:
                st["last"] = now
                judged = st["n"] - st["fail"]
                log(f"[judge] {st['n']}/{len(todo)} | running J={100 * st['ok'] / max(judged, 1):.2f} "
                    f"| failed={st['fail']} | {st['n'] / max(now - st['t0'], 1e-6) * 60:.1f} q/min")

    with ThreadPoolExecutor(workers or judge_cfg.get("max_concurrency", 8)) as ex:
        list(ex.map(one, todo))
    failed = sum(r.get("judge") is None for r in todo)
    if failed:
        log(f"[judge] {failed} judge calls failed (left as null; rerun judge.py to retry)")
    tmp = pred_path + ".tmp"
    with open(tmp, "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, pred_path)
    return recs


def update_summary(pred_path, recs, extra=None):
    sp = os.path.join(os.path.dirname(pred_path), "summary.json")
    old = json.load(open(sp)) if os.path.exists(sp) else {}
    old.update(extra or {})
    old["summary"] = summarize(recs)
    save_json(old, sp)
    return old["summary"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--judge_config", default="configs/judge.json")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    cfg = load_judge_config(args.judge_config)
    llm = make_judge_llm(cfg)
    files = sorted({f for p in args.paths for f in glob.glob(p)})
    for f in files:
        recs = judge_predictions(f, llm, cfg, redo=args.redo)
        s = update_summary(f, recs, {"judge_model": cfg["model"]})
        print(f"\n{f}")
        print_summary(s)
    print(f"judge token usage: {json.dumps(llm.usage_dict())}")
