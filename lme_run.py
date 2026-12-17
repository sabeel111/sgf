"""Run arms on the frozen LongMemEval benchmark (lme.py, results/benchmark/lme_spec.jsonl).

Arms: "prior" (question only, no history: negative control), "full_kv" (stock cache: ceiling), and any number of
--variants {name: {"cfg": SGFConfig kwargs, "recall": "none" | "word"}}. "word" = orbital memory with the existing
rarity-ranked word recall (orbital.py), run on the question turn only (the tail). Every prompt is re-rendered from the
dataset and checked against the spec's sha256 before running.

Per row we record correctness (lme.score), the output, memory, and for recall arms whether a recalled record overlaps
an evidence turn (diagnostic only; never used by any method).
usage: python lme_run.py --split dev --lengths 8192 --variants JSON --tag lme_dev
"""
import argparse
import hashlib
import json
import os
import re

import pandas as pd
import torch

import lme
import niah
import orbital
import runner
import sgf

MAX_NEW = 48


def _words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def evidence_hit(picks, ev_text):
    """A recalled record counts as an evidence hit if >= 60% of its content words occur in the evidence turns."""
    evw = orbital.content_words(ev_text)
    for p in picks:
        cw = orbital.content_words(p["text"])
        if cw and len(cw & evw) / len(cw) >= 0.6:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--lengths", default="8192")
    ap.add_argument("--variants", default="{}")
    ap.add_argument("--orbital", default="{}", help="OrbitalConfig overrides (same for every recall arm)")
    ap.add_argument("--no_prior", action="store_true")
    ap.add_argument("--no_full", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="lme")
    args = ap.parse_args()
    tok, model, sink = runner.load()
    src = lme.load_source()
    lengths = {int(x) for x in args.lengths.split(",")}
    spec = [json.loads(l) for l in open(lme.SPEC)]
    spec = [r for r in spec if r["split"] == args.split and r["len"] in lengths]
    if args.limit:
        spec = spec[:args.limit]
    variants = json.loads(args.variants)
    orb_cfg = orbital.OrbitalConfig(**json.loads(args.orbital))
    arms = ([] if args.no_prior else [("prior", None)]) + ([] if args.no_full else [("full_kv", None)]) + \
        list(variants.items())
    path = os.path.join(runner.HERE, "results", f"{args.tag}.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            done.add((r["question_id"], r["len"], r["method"]))
    print(f"{len(spec)} samples x {len(arms)} arms", flush=True)
    with open(path, "a") as f:
        for k, row in enumerate(spec):
            e = src[row["question_id"]]
            ids = lme.render(tok, e, row["sessions"])
            assert hashlib.sha256(json.dumps(ids[0].tolist()).encode()).hexdigest() == row["ids_sha256"], row
            qtext = lme.question_text(e)
            for name, v in arms:
                key = (row["question_id"], row["len"], name)
                if key in done:
                    continue
                extra = {}
                if name == "prior":
                    pids = tok.apply_chat_template([{"role": "user", "content": qtext}], add_generation_prompt=True,
                                                   enable_thinking=False, return_tensors="pt",
                                                   return_dict=True)["input_ids"]
                    res = runner.generate(model, tok, sink, pids, "baseline", max_new_tokens=MAX_NEW)
                elif name == "full_kv":
                    res = runner.generate(model, tok, sink, ids, "baseline", max_new_tokens=MAX_NEW)
                else:
                    cfg = sgf.SGFConfig(**v.get("cfg", {}))
                    if v.get("recall", "none") == "none":
                        res = runner.generate(model, tok, sink, ids, "sgf", cfg, max_new_tokens=MAX_NEW)
                    elif v["recall"] == "word":
                        n_body = niah.body_tail_split(tok, ids, qtext)
                        res = runner.generate_orbital(model, tok, sink, ids, n_body, cfg, orb_cfg,
                                                      max_new_tokens=MAX_NEW)
                        res.pop("_mem", None)
                        picks = res["orbital"]["picks"]
                        extra = {"n_picks": len(picks), "evidence_hit": evidence_hit(picks, lme.evidence_text(e)),
                                 "pool_bytes": res.get("pool_bytes"), "store_bytes": res.get("orbital_store_bytes")}
                    else:
                        raise ValueError(v["recall"])
                out = {"question_id": row["question_id"], "type": row["type"], "len": row["len"],
                       "split": row["split"], "method": name, "overlap": row["overlap"],
                       "evidence_gap": row["evidence_gap"], "answer": row["answer"], "output": res["text"],
                       "correct": lme.score(row["answer"], res["text"]),
                       "cache_MiB": res["cache_bytes"] / 2**20, "prefill_tok_s": res["prefill_tok_s"],
                       "decode_tok_s": res["decode_tok_s"], **extra}
                f.write(json.dumps(out) + "\n")
                f.flush()
            torch.cuda.empty_cache()
            print(k, row["question_id"], row["len"], flush=True)
    d = pd.read_json(path, lines=True)
    d["low_overlap"] = d.overlap <= 1
    t = d.groupby(["len", "method"], sort=False).agg(acc=("correct", "mean"), n=("correct", "size"),
                                                     cache_MiB=("cache_MiB", "mean")).round(3)
    lo = d[d.low_overlap].groupby(["len", "method"], sort=False).agg(acc_low_overlap=("correct", "mean"),
                                                                    n_low=("correct", "size")).round(3)
    md = t.join(lo).to_markdown()
    open(os.path.join(runner.HERE, "results", f"{args.tag}_summary.md"), "w").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
