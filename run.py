"""Run one memory method on LoCoMo (optionally only the test part of a split).

python run.py --method mem0 --model Qwen/Qwen3-8B --split_file splits/conv_split_seed0.json --split test
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (LLM, get_embedder, gold_answer, load_judge_config, load_locomo, load_split,  # noqa: E402
                    log, make_judge_llm, save_json, select_qas)
from evaluate import bleu1, locomo_f1, print_summary, summarize  # noqa: E402
from judge import judge_predictions  # noqa: E402
from evalprompts.locomo_prompts import CAT5_SUFFIX  # noqa: E402

METHODS = {
    "locomo": ("methods.locomo", "LoCoMoFullContext"),
    "mem0": ("methods.mem0", "Mem0"),
    "amem": ("methods.amem", "AMem"),
    "lightmem": ("methods.lightmem", "LightMem"),
    "simplemem": ("methods.simplemem", "SimpleMem"),
}


def parse_opts(opts):
    cfg = {}
    for o in opts or []:
        k, v = o.split("=", 1)
        try:
            cfg[k] = json.loads(v)
        except json.JSONDecodeError:
            cfg[k] = v
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--model", required=True, help="served model name (= HF id by default in the bash scripts)")
    ap.add_argument("--base_url", default="http://localhost:8000/v1")
    ap.add_argument("--data", default="data/locomo10.json")
    ap.add_argument("--split_file", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--categories", default="1,2,3,4")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--workers", type=int, default=10, help="conversations processed in parallel")
    ap.add_argument("--qa_workers", type=int, default=8, help="questions in parallel per conversation")
    ap.add_argument("--rebuild", action="store_true", help="ignore cached memories")
    ap.add_argument("--judge", default="tinker", choices=["tinker", "self", "none"],
                    help="tinker = endpoint in --judge_config (default: DeepSeek on Tinker); "
                         "self = the model under test; none = F1/BLEU-1 only (judge later with judge.py)")
    ap.add_argument("--judge_config", default="configs/judge.json")
    ap.add_argument("--opt", nargs="*", default=[], help="method config overrides, e.g. top_k=10")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit_convs", type=int, default=None, help="debug: only first N conversations")
    ap.add_argument("--log_interval", type=float, default=30, help="seconds between progress lines")
    args = ap.parse_args()

    categories = {int(c) for c in args.categories.split(",")}
    data = load_locomo(args.data)
    selection = load_split(args.split_file, args.split)
    jobs = [(s, select_qas(s, selection, categories)) for s in data]
    jobs = [(s, q) for s, q in jobs if q]
    if args.limit_convs:
        jobs = jobs[: args.limit_convs]
    log(f"[run] {args.method} | {args.model} | {len(jobs)} conversations, {sum(len(q) for _, q in jobs)} questions")

    mod_name, cls_name = METHODS[args.method]
    Method = getattr(__import__(mod_name, fromlist=[cls_name]), cls_name)
    cfg = parse_opts(args.opt)
    cfg_hash = hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:6] if cfg else "default"

    model_tag = args.model.rstrip("/").split("/")[-1]
    split_tag = (os.path.splitext(os.path.basename(args.split_file))[0] + f"-{args.split}") if args.split_file else "all"
    root = os.path.join(args.out_dir, args.method, model_tag)
    # "official" = methods run through the vendored official code (third_party/); keeps these runs apart
    # from the earlier in-process re-implementation outputs (memory_<cfg>/, <split>_<cfg>/)
    mem_dir = os.path.join(root, f"memory_official_{cfg_hash}")
    res_dir = os.path.join(root, f"{split_tag}_official_{cfg_hash}")
    os.makedirs(mem_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)
    pred_path = os.path.join(res_dir, "predictions.jsonl")
    save_json({**vars(args), "method_cfg": {**Method.default_cfg, **cfg}}, os.path.join(res_dir, "config.json"))

    done = {}
    if os.path.exists(pred_path):
        for line in open(pred_path):
            r = json.loads(line)
            done[(r["sample_id"], r["qa_idx"])] = r
    log(f"[run] resuming with {len(done)} finished predictions")
    total_q = sum(1 for s, qas in jobs for i, _ in qas if (s["sample_id"], i) not in done)
    prog = {"n": 0, "f1": 0.0, "t0": time.time(), "last": 0.0}

    llm = LLM(args.model, args.base_url)
    if hasattr(Method, "preload"):  # one-time, single-threaded setup of the official code
        Method.preload(llm, mem_dir, cfg)
    workers = min(args.workers, getattr(Method, "max_workers", args.workers))
    if workers != args.workers:
        log(f"[run] {args.method}: {workers} conversations in parallel (method limit)")
    judge, judge_cfg = None, None
    if args.judge == "tinker":
        judge_cfg = load_judge_config(args.judge_config)  # fail early if the key is missing
        judge = make_judge_llm(judge_cfg)
    elif args.judge == "self":
        judge_cfg = {"model": args.model, "temperature": 0.0, "max_tokens": 256, "use_json_format": True,
                     "max_concurrency": args.qa_workers * args.workers}
        judge = llm
    write_lock = threading.Lock()
    build_times = {}

    def run_conv(sample, qas):
        sid = sample["sample_id"]
        todo = [(i, qa) for i, qa in qas if (sid, i) not in done]
        if not todo:
            return
        m = Method(llm, embedder_fn=get_embedder, **cfg)
        m.sid, m.log_interval = sid, args.log_interval
        m.store_dir = os.path.join(mem_dir, sid)
        done_flag = os.path.join(m.store_dir, "DONE")
        if os.path.exists(done_flag) and not args.rebuild:
            m.load()
            log(f"[build] {sid}: loaded cached memory {m.store_dir}")
        else:
            shutil.rmtree(m.store_dir, ignore_errors=True)  # a half-built store is never reused
            os.makedirs(m.store_dir)
            log(f"[build] {sid}: start")
            t0 = time.time()
            m.build(sample)
            build_times[sid] = time.time() - t0
            m.save()
            open(done_flag, "w").close()
            log(f"[build] {sid}: done in {build_times[sid] / 60:.1f} min -> {m.store_dir}")
        m.phase = "answer"
        log(f"[answer] {sid}: {len(todo)} questions")
        rng = random.Random(f"{args.seed}-{sid}")
        cat5_opts = {}
        for i, qa in todo:  # deterministic option order for category 5
            if qa["category"] == 5:
                cat5_opts[i] = rng.random() < 0.5

        def run_qa(item):
            i, qa = item
            question = qa["question"]
            if qa["category"] == 5 and not m.handles_cat5:
                adv = qa.get("adversarial_answer", qa.get("answer", ""))
                a, b = ("Not mentioned in the conversation", adv) if cat5_opts[i] else (adv, "Not mentioned in the conversation")
                question = question + CAT5_SUFFIX.format(a, b)
            t0 = time.time()
            try:
                out = m.answer(qa, question)
            except Exception:
                traceback.print_exc()
                out = {"prediction": "", "context": ""}
            if qa["category"] == 5 and not m.handles_cat5:  # locomo gpt_utils.get_cat_5_answer
                p = out["prediction"].strip().lower()
                if len(p) in (1, 3):
                    out["prediction"] = a if (p == "a" or p == "(a)") else b
            gold = gold_answer(qa)
            rec = {"sample_id": sid, "qa_idx": i, "category": qa["category"], "question": qa["question"],
                   "answer": gold, "prediction": out["prediction"], "context": out.get("context", ""),
                   "latency": time.time() - t0,
                   "f1": locomo_f1(out["prediction"], gold, qa["category"]),
                   "bleu1": bleu1(out["prediction"], gold)}
            rec["judge"] = None  # filled by the judge pass below (F1 / BLEU-1 are always computed)
            with write_lock:
                with open(pred_path, "a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[(sid, i)] = rec
                prog["n"] += 1
                prog["f1"] += rec["f1"]
                now = time.time()
                if prog["n"] == total_q or now - prog["last"] >= args.log_interval:
                    prog["last"] = now
                    rate = prog["n"] / max(now - prog["t0"], 1e-6)
                    eta = (total_q - prog["n"]) / max(rate, 1e-6)
                    log(f"[answer] {prog['n']}/{total_q} ({100 * prog['n'] / max(total_q, 1):.0f}%) "
                        f"| running F1={100 * prog['f1'] / prog['n']:.2f} | {rate * 60:.1f} q/min "
                        f"| elapsed {(now - prog['t0']) / 60:.1f} min (includes build) | eta~{eta / 60:.1f} min")

        with ThreadPoolExecutor(args.qa_workers) as ex:
            list(ex.map(run_qa, todo))
        log(f"[answer] {sid}: done")

    def safe(job):
        try:
            run_conv(*job)
        except Exception:
            traceback.print_exc()

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(safe, jobs))

    wanted = {(s["sample_id"], i) for s, qas in jobs for i, _ in qas}
    if judge is not None and os.path.exists(pred_path):
        for r in judge_predictions(pred_path, judge, judge_cfg):
            done[(r["sample_id"], r["qa_idx"])] = r
    records = [r for k, r in done.items() if k in wanted]
    summary = summarize(records)
    save_json({"summary": summary, "judge_model": judge_cfg["model"] if judge_cfg else None,
               "usage_this_run": llm.usage_dict(), "judge_usage": judge.usage_dict() if judge else {},
               "build_seconds": build_times, "n_expected": len(wanted), "n_done": len(records)},
              os.path.join(res_dir, "summary.json"))
    print(f"\n[{args.method} | {model_tag} | {split_tag}]")
    print_summary(summary)
    print(f"token usage (this run): {json.dumps(llm.usage_dict())}", flush=True)
    print(f"results -> {res_dir}")


if __name__ == "__main__":
    main()
