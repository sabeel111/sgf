"""Run arms on the frozen AssocNIAH spec (results/benchmark/assoc_spec.jsonl, built by assoc_bench.py freeze).

Every prompt is rebuilt from the spec (book, offset, depth, character) and its token-id hash checked against the
spec before any arm runs. Scoring: correct if the character name appears in the output (as in NoLiMa).

Arms
  full_kv      stock model, uncompressed cache (ceiling)
  no_needle    same prompt without the needle (should be ~0: the name is not guessable)
  mismatch     full KV, needle present, but the question of a pair with a different key; the "correct" rate here is
               how often the model names the only character it saw regardless of the question. High values would
               mean the test measures name retention rather than association.
  variants     SGF / eviction configs given as JSON {name: SGFConfig kwargs}
usage: python assoc_run.py --split dev --tag assoc_dev [--variants JSON] [--no_controls]
"""
import argparse
import hashlib
import json
import os

import pandas as pd
import torch

import assoc_bench
import nolima_run
import runner
import sgf

MAX_NEW = 24


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--lengths", default="8192,16384")
    ap.add_argument("--variants", default="{}")
    ap.add_argument("--no_controls", action="store_true")
    ap.add_argument("--tag", default="assoc_dev")
    args = ap.parse_args()
    spec_path = os.path.join(assoc_bench.OUT, "assoc_spec.jsonl")
    spec = [json.loads(l) for l in open(spec_path)]
    print("spec sha256", hashlib.sha256(open(spec_path, "rb").read()).hexdigest(), flush=True)
    lengths = [int(x) for x in args.lengths.split(",")]
    rows = [r for r in spec if r["split"] == args.split and r["len"] in lengths]
    # mismatch question: deterministic, from another pair of the same split whose key differs
    pool = sorted({(r["key"], r["question"]) for r in spec if r["split"] == args.split})

    tok, model, sink = runner.load()
    hb = nolima_run.books(tok)
    variants = json.loads(args.variants)
    path = os.path.join(runner.HERE, "results", f"{args.tag}.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            done.add((r["pair_id"], r["len"], r["method"]))
    with open(path, "a") as f:
        for r in rows:
            inst = assoc_bench._inst(r, r["char"])
            hay = hb[r["book"]][r["offset"]:]
            ids = nolima_run.build(tok, inst, hay, r["len"], r["depth"])
            h = hashlib.sha256(json.dumps(ids[0].tolist()).encode()).hexdigest()
            assert h == r["ids_sha256"], f"prompt hash mismatch for {r['pair_id']} {r['len']}"
            arms = [("full_kv", None, ids)]
            if not args.no_controls:
                arms.append(("no_needle", None, nolima_run.build(tok, inst, hay, r["len"], r["depth"],
                                                                 with_needle=False)))
                i = int(hashlib.sha1(f"{r['pair_id']}-{r['len']}".encode()).hexdigest(), 16)
                others = [q for k, q in pool if k != r["key"]]
                mm = {**inst, "question": others[i % len(others)]}
                arms.append(("mismatch", None, nolima_run.build(tok, mm, hay, r["len"], r["depth"])))
            arms += [(n, v, ids) for n, v in variants.items()]
            for name, v, x in arms:
                if (r["pair_id"], r["len"], name) in done:
                    continue
                if v is None:
                    res = runner.generate(model, tok, sink, x, "baseline", max_new_tokens=MAX_NEW)
                else:
                    res = runner.generate(model, tok, sink, x, "sgf", sgf.SGFConfig(**v), max_new_tokens=MAX_NEW)
                out = {"pair_id": r["pair_id"], "rel": r["rel"], "len": r["len"], "depth": r["depth"],
                       "method": name, "char": r["char"], "n_tokens": int(x.shape[1]), "output": res["text"],
                       "correct": r["char"].lower() in res["text"].lower(), "cache_MiB": res["cache_bytes"] / 2**20}
                f.write(json.dumps(out) + "\n")
                f.flush()
            torch.cuda.empty_cache()
    d = pd.read_json(path, lines=True)
    t = d.groupby(["len", "method"], sort=False).agg(acc=("correct", "mean"), n=("correct", "size"),
                                                    MiB=("cache_MiB", "mean")).round(3)
    md = t.to_markdown()
    open(os.path.join(runner.HERE, "results", f"{args.tag}_summary.md"), "w").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
