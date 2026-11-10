"""Convert PerLTQA (English) into LoCoMo-format JSON, so memeval (run.py) and MemRx
(curate/judge/train) run on it unchanged, plus a train/val/test split.

    git clone https://github.com/Elvin-Yiming-Du/PerLTQA
    python perltqa_to_locomo.py --perltqa_dir PerLTQA/Dataset/en_v2 --out data/perltqa_en_v2.json

One PerLTQA character = one LoCoMo "conversation" (sample_id = perltqa-<char_id>).
Split (--split_mode qa): the PerLTQA paper splits the 8593 questions into
5155 / 1719 / 1719 (train / val / test) but did not release the indices, so this draws a
seeded random question-level split with those sizes. Memory is always built from the
whole character. The split file lists {"sample_id", "qa_idx"} per character (memeval),
and every qa carries "split" (MemRx: curate_memrx.py --qa-split test).
--split_mode char (default) keeps --n_chars characters (default: the 10 with the fewest
questions, skipping tiny memories) as the whole set and splits them by character,
default 2 / 1 / 7 (train / val / test), the same ratio as MemRx's run_all.sh on LoCoMo.
The output file only holds that set, ordered train | val | test, so MemRx's
positional flags --n-train 2 --n-val 1 --n-test 7 select the same characters.

Memory -> sessions (--memory all, default):
  session 1        profile fields + profile description     speaker = protagonist
  session 2        social relationships (one turn each)      speaker = protagonist
  event sessions   one per event, dated by "Creation Time"   speaker = protagonist
  dialogue sessions one per (dialogue, timestamp), real speakers from "Name: text"
  all sessions sorted by date (profile/social first).
--memory dialogues keeps only the dialogues (then profile/social QAs are unanswerable:
pair it with --qa_types events,dialogues).

QA -> LoCoMo qa: question/answer (HTML-unescaped), category (11..14 below), evidence
(dia_ids of the referenced memory), plus perltqa_type / reference_memory / anchors.
Categories 11..14 are new ids, so none of LoCoMo's category-specific handling
(cat-1 multi-answer F1, cat-3 ';' split, cat-2 date hint, cat-5 options) fires.
"""
import argparse
import ast
import html
import json
import os
import random
import re
from collections import Counter
from datetime import datetime

QA_TYPES = {"profile": 11, "social_relationship": 12, "events": 13, "dialogues": 14}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
_MONTH_RE = {m.lower()[:3]: i + 1 for i, m in enumerate(MONTHS)}


def clean(s):
    return html.unescape(str(s)).strip()


def parse_date(s):
    """Best-effort date from PerLTQA strings ('2022-05-12 10:00', '2022-5-12 14:00pm',
    'May 12, 2022', 'June 2019', '2018', ...). Returns datetime or None."""
    s = str(s or "").strip()
    if not s:
        return None
    hh, mm = 10, 0
    t = re.search(r"(\d{1,2}):(\d{2})", s)
    if t:
        hh, mm = min(int(t.group(1)), 23), min(int(t.group(2)), 59)
    m = re.search(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s)
    if m:
        y, mo, d = map(int, m.groups())
    else:
        y = re.search(r"\b(1[89]\d{2}|20\d{2})\b", s)
        if not y:
            return None
        y = int(y.group(1))
        mo, d = 1, 1
        mn = re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\b", s, re.I)
        if mn:
            mo = _MONTH_RE[mn.group(1).lower()]
            dd = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\b(?!\d)", s.replace(str(y), ""))
            if dd and 1 <= int(dd.group(1)) <= 31:
                d = int(dd.group(1))
    for day in (d, 28, 1):  # guard against 31 Feb etc.
        try:
            return datetime(y, max(1, min(mo, 12)), day, hh, mm)
        except ValueError:
            continue
    return None


def locomo_time(dt):
    """datetime -> LoCoMo 'h:mm am on d Month, yyyy' (parsed by memeval common.parse_locomo_time)."""
    h = dt.hour % 12 or 12
    return f"{h}:{dt.minute:02d} {'am' if dt.hour < 12 else 'pm'} on {dt.day} {MONTHS[dt.month - 1]}, {dt.year}"


def split_text(text, max_chars=500):
    """Paragraphs, then sentence groups of <= max_chars: long narratives become several turns."""
    out = []
    for para in [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]:
        sents, cur = re.split(r"(?<=[.!?])\s+", para), ""
        for s in sents:
            if cur and len(cur) + len(s) + 1 > max_chars:
                out.append(cur)
                cur = s
            else:
                cur = f"{cur} {s}".strip()
        if cur:
            out.append(cur)
    return out


def parse_line(line, default_speaker):
    line = clean(line)
    m = re.match(r"^([^:：]{1,60})[:：]\s*(.*)$", line, re.S)
    if m and m.group(2):
        return m.group(1).strip(), m.group(2).strip()
    return default_speaker, line


def ref_ids(ref):
    if ref is None:
        return []
    if isinstance(ref, list):
        return [str(x) for x in ref]
    ref = str(ref).strip()
    if ref.startswith("["):
        try:
            return [str(x) for x in ast.literal_eval(ref)]
        except Exception:
            pass
    return [ref]


def as_dict(x):
    """Some v2 characters store a field as a Python-literal string instead of a dict."""
    if isinstance(x, dict):
        return x
    if isinstance(x, str) and x.strip().startswith("{"):
        for f in (json.loads, ast.literal_eval):
            try:
                return f(x)
            except Exception:
                pass
    return {}


def normalize(mem_char):
    for k in ("social_relationship", "events", "dialogues"):
        mem_char[k] = as_dict(mem_char.get(k))
    return mem_char


def char_prefix(mem_char):
    for k in list(mem_char.get("social_relationship", {})) + list(mem_char.get("events", {})):
        return k.split("_")[0]
    return None


def iter_qas(qa_char):
    """Yield (qa_type, memory_id, qa). Profile QAs carry the field name as memory id."""
    for qtype in QA_TYPES:
        block = qa_char.get(qtype) or []
        if qtype == "profile":
            for q in block:
                yield qtype, str(q.get("Reference Memory", "")), q
            continue
        groups = block if isinstance(block, list) else [block]
        for g in groups:
            for mid, lst in g.items():
                for q in lst:
                    yield qtype, mid, q


def build_sample(cid, mem_char, qa_char, memory, qa_types, gold, min_dt):
    prof = mem_char["profile"]
    me = clean(prof.get("Protagonist", cid))
    raw = []  # (sort_key, kind, memory_ids, date, [(speaker, text)])

    if memory == "all":
        turns = [(me, f"[Profile] {k}: {clean(v)}") for k, v in prof.items()
                 if k != "Protagonist" and str(v).strip()]
        turns = [(me, f"[Profile] Name: {me}")] + turns
        turns += [(me, f"[Profile description] {p}") for p in
                  split_text(clean(mem_char.get("profile_description", "")).replace("**", ""))]
        raw.append(((0, min_dt), "profile", {f"profile:{k}" for k in prof}, min_dt, turns))
        turns, rel_ids = [], {}
        for rid, r in mem_char.get("social_relationship", {}).items():
            rel_ids[rid] = len(turns)
            turns.append((me, f"[Relationship] {clean(r.get('Supporting Characters', ''))} "
                              f"({clean(r.get('Relationship', ''))}): {clean(r.get('Description', ''))}"))
        if turns:
            raw.append(((0, min_dt), "social", set(rel_ids), min_dt, turns, rel_ids))

    def ev_of(d):
        e = d.get("events")
        return [str(x) for x in e] if isinstance(e, list) else ([str(e)] if e else [])

    dialogue_dt = {}
    for did, d in mem_char.get("dialogues", {}).items():
        for ts, lines in (d.get("contents") or {}).items():
            dt = parse_date(ts)
            if dt:
                for e in ev_of(d):
                    dialogue_dt.setdefault(e, dt)

    rels = mem_char.get("social_relationship", {})
    if memory == "all":
        for eid, e in mem_char.get("events", {}).items():
            dt = parse_date(e.get("Creation Time")) or dialogue_dt.get(eid) or min_dt
            names = [clean(rels[c]["Supporting Characters"]) for c in e.get("Characters", []) if c in rels]
            head = f"[Event] {clean(e.get('summary', ''))}"
            if e.get("Theme"):
                head += f". Theme: {clean(e['Theme'])}"
            if names:
                head += f". People involved: {', '.join(names)}"
            turns = [(me, head + ".")] + [(me, p) for p in split_text(clean(e.get("content", "")))]
            raw.append(((1, dt), "event", {eid}, dt, turns))

    for did, d in mem_char.get("dialogues", {}).items():
        for ts, lines in (d.get("contents") or {}).items():
            if not lines:
                continue
            evs = ev_of(d)
            dt = parse_date(ts) or next((dialogue_dt[e] for e in evs if e in dialogue_dt), None) or min_dt
            turns = [parse_line(l, me) for l in (lines if isinstance(lines, list) else [lines]) if str(l).strip()]
            raw.append(((1, dt), "dialogue", {did} | {f"event-of:{e}" for e in evs}, dt, turns))

    raw.sort(key=lambda x: (x[0], {"profile": 0, "social": 1, "event": 2, "dialogue": 3}[x[1]]))

    conv, index, others = {}, {}, Counter()
    for s_i, item in enumerate(raw, 1):
        _, kind, mids, dt, turns = item[:5]
        conv[f"session_{s_i}_date_time"] = locomo_time(dt)
        conv[f"session_{s_i}"] = []
        for t_i, (spk, text) in enumerate(turns, 1):
            dia_id = f"D{s_i}:{t_i}"
            conv[f"session_{s_i}"].append({"speaker": spk, "dia_id": dia_id, "text": text})
            if spk != me:
                others[spk] += 1
            if kind == "profile":
                m = re.match(r"\[Profile\] ([^:]+):", text)
                keys = [f"profile:{m.group(1)}"] if m else ["profile:description"]
            elif kind == "social":
                keys = [rid for rid, j in item[5].items() if j == t_i - 1]
            else:
                keys = list(mids)
            for k in keys:
                index.setdefault(k, []).append(dia_id)
    conv["speaker_a"] = me
    # memeval's mem0 / LightMem keep two speaker-level stores; B = most frequent dialogue partner
    conv["speaker_b"] = others.most_common(1)[0][0] if others else "Assistant"

    qa_out, missing = [], Counter()
    for qtype, mid, q in iter_qas(qa_char):
        if qtype not in qa_types:
            continue
        refs = ref_ids(q.get("Reference Memory")) or [mid]
        if qtype == "profile":
            ev = [x for r in refs for x in index.get(f"profile:{r}", [])]
        elif qtype == "events":  # the event itself + the dialogues recorded about it
            ev = [x for r in refs for x in index.get(r, []) + index.get(f"event-of:{r}", [])]
        else:
            ev = [x for r in refs for x in index.get(r, [])]
        if not ev:
            missing[qtype] += 1
        anchors = [clean(k) for a in (q.get("Memory Anchors") or []) for k in a]
        answer = clean(q.get("Answer", ""))
        if gold == "anchors" and anchors:
            answer = ", ".join(anchors)
        qa_out.append({"question": clean(q.get("Question", "")), "answer": answer,
                       "evidence": sorted(set(ev), key=lambda x: tuple(map(int, x[1:].split(":")))),
                       "category": QA_TYPES[qtype], "perltqa_type": qtype, "reference_memory": refs,
                       "full_answer": clean(q.get("Answer", "")), "anchors": anchors})
    return {"sample_id": f"perltqa-{cid}", "character": me, "conversation": conv, "qa": qa_out}, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perltqa_dir", default="PerLTQA/Dataset/en_v2")
    ap.add_argument("--mem_file", default=None, help="default: <dir>/perltmem_en*.json")
    ap.add_argument("--qa_file", default=None, help="default: <dir>/perltqa_en*.json")
    ap.add_argument("--out", default="data/perltqa_en_v2.json")
    ap.add_argument("--split_out", default=None, help="default: splits/<out stem>_split.json")
    ap.add_argument("--memory", choices=["all", "dialogues"], default="all")
    ap.add_argument("--qa_types", default="profile,social_relationship,events,dialogues")
    ap.add_argument("--gold", choices=["answer", "anchors"], default="answer",
                    help="answer = PerLTQA sentence answer; anchors = memory-anchor phrases (shorter)")
    ap.add_argument("--split_mode", choices=["char", "qa"], default="char",
                    help="char = character-level split (default); "
                         "qa = question-level split with the PerLTQA paper's sizes (5155/1719/1719)")
    ap.add_argument("--n_chars", type=int, default=10,
                    help="char mode: keep this many characters as the whole set (0 = all)")
    ap.add_argument("--select", choices=["fewest_qa", "random"], default="fewest_qa",
                    help="char mode: which characters to keep")
    ap.add_argument("--min_turns", type=int, default=200,
                    help="char mode: skip characters with a tiny memory (Chen Zhi: 41 turns, 40 QAs)")
    ap.add_argument("--n_test", type=int, default=None, help="#test characters (char, default 7) or questions (qa, default 1719)")
    ap.add_argument("--n_val", type=int, default=None, help="#val characters (char, default 1) or questions (qa, default 1719)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.n_test is None:
        args.n_test = 1719 if args.split_mode == "qa" else 7
    if args.n_val is None:
        args.n_val = 1719 if args.split_mode == "qa" else 1

    def find(pat):
        cands = sorted(f for f in os.listdir(args.perltqa_dir) if re.match(pat, f))
        if not cands:
            raise FileNotFoundError(f"{pat} in {args.perltqa_dir}")
        return os.path.join(args.perltqa_dir, cands[0])

    mem = json.load(open(args.mem_file or find(r"perltmem_en.*\.json$"), encoding="utf-8"))
    qa = json.load(open(args.qa_file or find(r"perltqa_en.*\.json$"), encoding="utf-8"))
    if isinstance(mem, list):  # v1: list of characters
        mem = {m["profile"]["Protagonist"]: m for m in mem}
    mem = {k: normalize(v) for k, v in mem.items()}
    by_prefix = {char_prefix(m): name for name, m in mem.items()}
    qa_types = [t.strip() for t in args.qa_types.split(",") if t.strip()]

    # QA character names do not always match (v2: "dragon beautiful" = Long Meili):
    # resolve through the id prefix of the referenced memories ("23_0_1" -> character 23)
    samples, tot_missing = [], Counter()
    for block in qa:
        for qa_name, qa_char in block.items():
            name = qa_name if qa_name in mem else None
            if name is None:
                for qtype, mid, _ in iter_qas(qa_char):
                    if qtype != "profile":
                        name = by_prefix.get(mid.split("_")[0])
                        break
            if name is None:
                print(f"[skip] no memory found for QA character {qa_name!r}")
                continue
            if name != qa_name:
                print(f"[map] QA character {qa_name!r} -> memory character {name!r}")
            m = mem[name]
            cid = char_prefix(m) or str(len(samples))
            dates = [parse_date(ts) for d in m.get("dialogues", {}).values() for ts in (d.get("contents") or {})]
            dates += [parse_date(e.get("Creation Time")) for e in m.get("events", {}).values()]
            dates = [d for d in dates if d]
            min_dt = min(dates) if dates else datetime(2020, 1, 1, 10, 0)
            s, miss = build_sample(cid, m, qa_char, args.memory, qa_types, args.gold, min_dt)
            tot_missing.update(miss)
            if s["qa"]:
                samples.append(s)

    rng = random.Random(args.seed)
    samples.sort(key=lambda s: int(s["sample_id"].split("-")[1]))
    if args.split_mode == "qa":
        # PerLTQA paper (Du et al., 2024, Sec. 4.1): 5155 / 1719 / 1719 questions. The indices were
        # never released, so this is a seeded random question-level split with the same sizes.
        # Memory is always built from the whole character; only the questions are split.
        pool = [(si, qi) for si, s in enumerate(samples) for qi in range(len(s["qa"]))]
        rng.shuffle(pool)
        n_test, n_val = min(args.n_test, len(pool)), args.n_val
        for j, (si, qi) in enumerate(pool):
            samples[si]["qa"][qi]["split"] = "test" if j < n_test else "val" if j < n_test + n_val else "train"
        split = {k: [{"sample_id": s["sample_id"], "qa_idx": [i for i, q in enumerate(s["qa"]) if q["split"] == k]}
                     for s in samples] for k in ("train", "val", "test")}
        split = {k: [x for x in v if x["qa_idx"]] for k, v in split.items()}
        ordered = samples
    else:
        # character-level: test characters' memory is never seen in train.
        # First pick the whole set (--n_chars), then split it into train / val / test.
        def n_turns_of(x):
            return sum(len(v) for v in x["conversation"].values() if isinstance(v, list))
        pool = [x for x in samples if n_turns_of(x) >= args.min_turns]
        for x in samples:
            if x not in pool:
                print(f"[skip] {x['sample_id']} ({x['character']}): {n_turns_of(x)} turns < --min_turns {args.min_turns}")
        if args.n_chars and args.n_chars < len(pool):
            if args.select == "fewest_qa":
                pool = sorted(pool, key=lambda x: (len(x["qa"]), int(x["sample_id"].split("-")[1])))[: args.n_chars]
            else:
                pool = rng.sample(pool, args.n_chars)
            pool.sort(key=lambda x: int(x["sample_id"].split("-")[1]))
        print(f"[set] {len(pool)} characters: " + ", ".join(f"{x['sample_id']} {x['character']} ({len(x['qa'])})" for x in pool))
        order = pool[:]
        rng.shuffle(order)
        n_test, n_val = min(args.n_test, len(order)), args.n_val
        test, val, train = order[:n_test], order[n_test:n_test + n_val], order[n_test + n_val:]
        for k, v in (("train", train), ("val", val), ("test", test)):
            for s in v:
                for q in s["qa"]:
                    q["split"] = k
        split = {k: [s["sample_id"] for s in v] for k, v in (("train", train), ("val", val), ("test", test))}
        ordered = train + val + test  # MemRx's positional split (--n-train/--n-val) matches this order
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(ordered, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    split_out = args.split_out or os.path.join("splits", os.path.splitext(os.path.basename(args.out))[0] + "_split.json")
    os.makedirs(os.path.dirname(split_out) or ".", exist_ok=True)
    json.dump(split, open(split_out, "w"), indent=1)

    n_turns = [sum(len(v) for k, v in s["conversation"].items() if isinstance(v, list)) for s in ordered]
    print(f"[out] {args.out}: {len(ordered)} characters, {sum(len(s['qa']) for s in ordered)} QAs, "
          f"turns/char min {min(n_turns)} mean {sum(n_turns) / len(n_turns):.0f} max {max(n_turns)}")
    for k in ("train", "val", "test"):
        c = Counter(q["perltqa_type"] for s in ordered for q in s["qa"] if q["split"] == k)
        n_chars = len({s["sample_id"] for s in ordered for q in s["qa"] if q["split"] == k})
        print(f"  {k:5s} {n_chars:2d} chars  {sum(c.values()):4d} QAs  {dict(c)}")
    if tot_missing:
        print(f"[warn] QAs without resolvable evidence turns (kept; recall undefined): {dict(tot_missing)}")
    print(f"[split] {split_out}  (mode={args.split_mode}, seed={args.seed}; every qa also carries a 'split' field)")
    if args.split_mode == "char":
        print(f"[memrx] --data {args.out} --n-train {len(train)} --n-val {len(val)} --n-test {len(test)}  "
              f"(or curate_memrx.py --qa-split test)")

if __name__ == "__main__":
    main()
