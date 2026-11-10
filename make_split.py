"""Create a LoCoMo split file.

conversation-level (memory of a test conversation is never seen in train):
  python make_split.py --mode conv --test 3 --seed 0            -> splits/conv_t3_seed0.json
QA-level (every conversation appears in both; questions are split per conversation, stratified by category):
  python make_split.py --mode qa --test_ratio 0.3 --seed 0      -> splits/qa_r0.3_seed0.json
k-fold over conversations:
  python make_split.py --mode kfold --k 5 --seed 0              -> splits/kfold5_seed0_fold{0..4}.json
"""
import argparse
import json
import os
import random
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/locomo10.json")
ap.add_argument("--mode", choices=["conv", "qa", "kfold"], default="conv")
ap.add_argument("--test", type=int, default=3, help="#test conversations (mode=conv)")
ap.add_argument("--val", type=int, default=0, help="#val conversations (mode=conv)")
ap.add_argument("--test_ratio", type=float, default=0.3)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out_dir", default="splits")
args = ap.parse_args()

data = json.load(open(args.data))
ids = [s["sample_id"] for s in data]
rng = random.Random(args.seed)
os.makedirs(args.out_dir, exist_ok=True)


def dump(obj, name):
    path = os.path.join(args.out_dir, name)
    json.dump(obj, open(path, "w"), indent=1)
    print(path, {k: len(v) for k, v in obj.items()})


if args.mode == "conv":
    perm = ids[:]
    rng.shuffle(perm)
    test, val = sorted(perm[: args.test]), sorted(perm[args.test: args.test + args.val])
    train = sorted(perm[args.test + args.val:])
    dump({"train": train, "val": val, "test": test}, f"conv_t{args.test}_seed{args.seed}.json")
elif args.mode == "kfold":
    perm = ids[:]
    rng.shuffle(perm)
    folds = [perm[i:: args.k] for i in range(args.k)]
    for f in range(args.k):
        dump({"train": sorted(x for j, fo in enumerate(folds) if j != f for x in fo), "test": sorted(folds[f])},
             f"kfold{args.k}_seed{args.seed}_fold{f}.json")
else:
    split = {"train": [], "test": []}
    for s in data:
        by_cat = defaultdict(list)
        for i, qa in enumerate(s["qa"]):
            by_cat[qa["category"]].append(i)
        tr, te = [], []
        for c, idx in by_cat.items():
            rng.shuffle(idx)
            n = round(len(idx) * args.test_ratio)
            te += idx[:n]
            tr += idx[n:]
        split["train"].append({"sample_id": s["sample_id"], "qa_idx": sorted(tr)})
        split["test"].append({"sample_id": s["sample_id"], "qa_idx": sorted(te)})
    dump(split, f"qa_r{args.test_ratio}_seed{args.seed}.json")
