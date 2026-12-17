"""NoLiMa (Modarressi et al., ICML 2025, arXiv 2502.05167; Adobe Research License, non-commercial research) on
MiniCPM5-2B: needles whose questions share minimal words with them ("Actually, Yuki lives next to the Kiasma museum."
-> "Which character has been to Helsinki?").

Follows the official needle sets and task template; haystack = the official shuffled book text (rand_book_k), a
token slice of the requested length with the needle inserted at a sentence boundary at relative depth `depth`.
Formats: "open" (needle_set.json, correct if the character name appears in the output, as in NoLiMa) and "mc"
(needle_set_MC.json: the question lists 4 names, same scoring). Control arm "no_needle": same prompt without the
needle (chance level for mc ~25%).

Sample grid (fixed, deterministic): every (needle id, test, question hop) instance; character = character_set[k % 10]
for instance k; depth cycles through DEPTHS; book cycles through the downloaded books.
usage: python nolima_run.py --lengths 1024,4096,8192,16384 --formats open,mc --tag nolima_check [--variants JSON]
"""
import argparse
import json
import os
import re

import pandas as pd
import torch

import runner
import sgf

D = os.path.join(runner.HERE, "data", "nolima")
DEPTHS = (0.1, 0.25, 0.4, 0.55)
MAX_NEW = 24


def instances(fmt):
    path = os.path.join(D, "needlesets", "needle_set.json" if fmt == "open" else "needle_set_MC.json")
    out, k = [], 0
    for e in json.load(open(path)):
        for tname, t in e["tests"].items():
            args = t["input_args"]
            for hop, q in e["questions"].items():
                char = e["character_set"][k % len(e["character_set"])]
                fill = lambda s: re.sub(r"\{(\d+)\}", lambda m: args[int(m.group(1)) - 1], s.replace("{CHAR}", char))
                out.append({"id": e["id"], "test": tname, "hop": hop, "char": char, "needle": fill(e["needle"]),
                            "question": fill(q), "template": e["task_template"], "k": k})
                k += 1
    return out


def books(tok):
    hb = []
    for i in range(1, 6):
        p = os.path.join(D, "haystack", "rand_shuffle", f"rand_book_{i}.txt")
        if os.path.exists(p):
            hb.append(tok(open(p).read(), add_special_tokens=False).input_ids)
    return hb


def build(tok, inst, hay, L, depth, with_needle=True):
    """Fill the template so the full chat prompt is ~L tokens; needle at a sentence start near `depth`."""
    def render(n_hay):
        text = tok.decode(hay[:n_hay])
        if with_needle:
            cut = int(depth * len(text))
            j = text.find(". ", cut)
            j = cut if j < 0 else j + 2
            text = text[:j] + inst["needle"] + " " + text[j:]
        msg = inst["template"].replace("{haystack}", text).replace("{question}", inst["question"])
        return tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True,
                                       enable_thinking=False, return_tensors="pt", return_dict=True)["input_ids"]
    n = max(64, L - 200)
    ids = render(n)
    ids = render(max(64, n + (L - ids.shape[1])))
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="1024,4096,8192,16384")
    ap.add_argument("--formats", default="open,mc")
    ap.add_argument("--variants", default="{}")
    ap.add_argument("--no_control", action="store_true")
    ap.add_argument("--tag", default="nolima_check")
    args = ap.parse_args()
    tok, model, sink = runner.load()
    hb = books(tok)
    variants = json.loads(args.variants)
    path = os.path.join(runner.HERE, "results", f"{args.tag}.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            done.add((r["fmt"], r["len"], r["k"], r["method"]))
    with open(path, "a") as f:
        for fmt in args.formats.split(","):
            insts = instances(fmt)
            for L in [int(x) for x in args.lengths.split(",")]:
                for inst in insts:
                    depth = DEPTHS[inst["k"] % len(DEPTHS)]
                    hay = hb[inst["k"] % len(hb)]
                    off = (inst["k"] * 7919) % max(1, len(hay) - L - 10)
                    hay = hay[off:]
                    arms = [("full_kv", None, True)] + ([] if args.no_control else [("no_needle", None, False)]) + \
                        [(n, v, True) for n, v in variants.items()]
                    for name, v, wn in arms:
                        if (fmt, L, inst["k"], name) in done:
                            continue
                        ids = build(tok, inst, hay, L, depth, with_needle=wn)
                        if v is None:
                            res = runner.generate(model, tok, sink, ids, "baseline", max_new_tokens=MAX_NEW)
                        else:
                            res = runner.generate(model, tok, sink, ids, "sgf", sgf.SGFConfig(**v),
                                                  max_new_tokens=MAX_NEW)
                        r = {"fmt": fmt, "len": L, "k": inst["k"], "id": inst["id"], "hop": inst["hop"],
                             "depth": depth, "method": name, "char": inst["char"], "n_tokens": int(ids.shape[1]),
                             "output": res["text"], "correct": inst["char"].lower() in res["text"].lower(),
                             "cache_MiB": res["cache_bytes"] / 2**20}
                        f.write(json.dumps(r) + "\n")
                        f.flush()
                    torch.cuda.empty_cache()
                print(fmt, L, "done", flush=True)
    d = pd.read_json(path, lines=True)
    t = d.groupby(["fmt", "len", "method"], sort=False).agg(acc=("correct", "mean"), n=("correct", "size")).round(3)
    h = d.groupby(["fmt", "len", "method", "hop"], sort=False).correct.mean().unstack().round(2)
    md = t.to_markdown() + "\n\nby hop:\n\n" + h.to_markdown()
    open(os.path.join(runner.HERE, "results", f"{args.tag}_summary.md"), "w").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
