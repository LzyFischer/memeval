"""Collect all summary.json files into one table (rows = model x method, columns = query type x metric).

  python aggregate.py                                   # all runs under outputs/
  python aggregate.py --split conv_t3_seed0-test        # only one split
  python aggregate.py --metrics f1 bleu1 judge --tsv results.tsv --md results.md
"""
import argparse
import glob
import json
import os

from evaluate import TYPE_ORDER

ORDER = ["locomo", "mem0", "amem", "lightmem", "simplemem"]
LABEL = {"f1": "F1", "bleu1": "B1", "judge": "J"}

ap = argparse.ArgumentParser()
ap.add_argument("--out_dir", default="outputs")
ap.add_argument("--split", default=None, help="split tag prefix, e.g. conv_t3_seed0-test or all")
ap.add_argument("--metrics", nargs="+", default=["f1", "bleu1", "judge"])
ap.add_argument("--tsv", default=None)
ap.add_argument("--md", default=None)
args = ap.parse_args()

rows = []
for sp in glob.glob(os.path.join(args.out_dir, "*", "*", "*", "summary.json")):
    method, model, run = sp.split(os.sep)[-4:-1]
    if args.split and not run.startswith(args.split):
        continue
    s = json.load(open(sp))["summary"]
    rows.append((model, ORDER.index(method) if method in ORDER else 99, method, run, s))
rows.sort()
types = [t for t in TYPE_ORDER if any(t in r[4] for r in rows)]

head1 = ["Model", "Method", "Run"] + [t for t in types for _ in args.metrics]
head2 = ["", "", ""] + [LABEL[m] for _ in types for m in args.metrics]
table = []
for model, _, method, run, s in rows:
    line = [model, method, run]
    for t in types:
        for m in args.metrics:
            v = s.get(t, {}).get(m)
            line.append(f"{100 * v:.2f}" if v is not None else "-")
    table.append(line)

md = ["| " + " | ".join(head1) + " |", "|" + "---|" * len(head1), "| " + " | ".join(head2) + " |"] + \
     ["| " + " | ".join(r) + " |" for r in table]
print("\n".join(md))
if args.md:
    open(args.md, "w").write("\n".join(md) + "\n")
if args.tsv:
    with open(args.tsv, "w") as f:
        for r in [head1, head2] + table:
            f.write("\t".join(r) + "\n")
