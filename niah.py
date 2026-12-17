"""Needle-in-a-haystack: magic number + key-value retrieval at 4K/8K/16K, baseline vs SGF.

usage: python niah.py [--n 20] [--lengths 4096,8192,16384] [--tasks magic,kv]
Results are appended to results/niah.jsonl (resumable) and summarized in results/niah_summary.md.
"""
import argparse
import json
import os
import random
import re
import string

import pandas as pd
import torch

import orbital
import runner
import sgf


def body_tail_split(tok, ids, question):
    """Index where the tail (question + end-of-turn markup) starts: paper §3.5 body/tail split."""
    tail = tok(question + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
               add_special_tokens=False).input_ids
    T = ids.shape[1]
    if ids[0, T - len(tail):].tolist() == tail:
        return T - len(tail)
    for k in range(len(tail) - 4, len(tail) + 5):  # tolerate a merged boundary token
        if tok.decode(ids[0, T - k:]).strip().startswith(question[:20]):
            return T - k
    raise ValueError("could not locate the question")

OUT = os.path.join(runner.HERE, "results")
WORDS = ("amber azure bronze cedar cobalt coral crimson dusk ember fern frost garnet harbor ivory jade "
         "juniper lantern maple marble meadow onyx opal orchid pebble quartz raven saffron sable slate "
         "sparrow spruce summit thistle topaz tundra velvet willow zephyr").split()


def haystack_ids(tok):
    df = pd.read_parquet(os.path.join(runner.HERE, "data", "wikitext103_test.parquet"))
    text = "".join(t for t in df["text"].tolist() if not t.strip().startswith("="))  # drop headings
    text = re.sub(r" @(.)@ ", r"\1", text)  # wikitext detokenization artifacts
    text = text.replace(" , ", ", ").replace(" . ", ". ").replace(" 's", "'s")
    return tok(text, add_special_tokens=False).input_ids


def make_sample(tok, hay, task, target_len, depth, rng):
    if task == "magic":
        val = str(rng.randint(1_000_000, 9_999_999))
        needles = [f"The special magic number is {val}."]
        question = "What is the special magic number mentioned in the text above? Answer with the number only."
        answer = val
        target_idx = 0
    else:  # kv: 4 key-value pairs, ask for one (the one at `depth`)
        keys = rng.sample(WORDS, 8)
        pairs = []
        for i in range(4):
            k = f"{keys[2*i]}-{keys[2*i+1]}"
            v = "".join(rng.choices(string.ascii_uppercase + string.digits, k=6))
            pairs.append((k, v))
        needles = [f"The value for the key '{k}' is '{v}'." for k, v in pairs]
        target_idx = 0
        question = (f"Several key-value pairs are hidden in the text above. What is the value for the key "
                    f"'{pairs[0][0]}'? Answer with the value only.")
        answer = pairs[0][1]
    # depths: target at `depth`, distractors at random other depths
    depths = [depth] + [rng.uniform(0.05, 0.95) for _ in range(len(needles) - 1)]

    def build(n_hay):
        start = rng_start
        chunk = hay[start:start + n_hay]
        ins = sorted(zip(depths, needles), key=lambda x: x[0])
        text_parts, prev = [], 0
        for d, nd in ins:
            cut = int(d * len(chunk))
            text_parts.append(tok.decode(chunk[prev:cut]))
            text_parts.append(" " + nd + " ")
            prev = cut
        text_parts.append(tok.decode(chunk[prev:]))
        ctx = "".join(text_parts)
        msgs = [{"role": "user", "content": f"Read the following text carefully.\n\n{ctx}\n\n{question}"}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False,
                                      return_tensors="pt", return_dict=True)["input_ids"]
        return ids

    rng_start = rng.randint(0, len(hay) - target_len - 10)
    ids = build(target_len - 200)
    ids = build(target_len - 200 + (target_len - ids.shape[1]))  # one correction step
    return ids, answer, question


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--lengths", default="4096,8192,16384")
    ap.add_argument("--tasks", default="magic,kv")
    ap.add_argument("--methods", default="baseline,sgf")
    ap.add_argument("--tag", default="niah")
    ap.add_argument("--seed_offset", type=int, default=0, help="fresh samples for a held-out check")
    ap.add_argument("--orbital", default="{}", help="JSON overrides for OrbitalConfig")
    ap.add_argument("--sgf", default="{}", help="JSON overrides for SGFConfig, e.g. '{\"skip_sinks\": false}'")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{args.tag}.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done.add((r["method"], r["task"], r["target_len"], r["idx"]))

    tok, model, sink = runner.load()
    hay = haystack_ids(tok)
    cfg = sgf.SGFConfig(**json.loads(args.sgf))
    ocfg = orbital.OrbitalConfig(**json.loads(args.orbital))
    print("SGF config:", cfg.asdict(), "frame size (decode):", cfg.frame_size(1),
          "frame size (prefill):", cfg.frame_size(runner.CHUNK), flush=True)
    for L in [int(x) for x in args.lengths.split(",")]:
        for task in args.tasks.split(","):
            for i in range(args.n):
                depth = 0.05 + 0.9 * i / max(args.n - 1, 1)
                rng = random.Random(f"{task}-{L}-{i + args.seed_offset}")
                ids, answer, question = make_sample(tok, hay, task, L, depth, rng)
                for method in args.methods.split(","):
                    if (method, task, L, i) in done:
                        continue
                    if method == "sgf_orbital":
                        n_body = body_tail_split(tok, ids, question)
                        res = runner.generate_orbital(model, tok, sink, ids, n_body, cfg, ocfg, max_new_tokens=16)
                        mem = res.pop("_mem")
                        res["orbital"]["needle_stored"] = any(answer in r.text for r in mem.records)
                        res["orbital"]["needle_recalled"] = any(answer in p["text"] for p in res["orbital"]["picks"])
                        res["orbital_cfg"] = ocfg.asdict()
                    else:
                        res = runner.generate(model, tok, sink, ids, mode=method, sgf_cfg=cfg, max_new_tokens=16)
                    res.update(sgf_cfg=cfg.asdict() if method == "sgf" else None, method=method, task=task, target_len=L, idx=i, depth=depth, answer=answer,
                               correct=answer in res["text"])
                    with open(path, "a") as f:
                        f.write(json.dumps(res) + "\n")
                    extra = ""
                    if method == "sgf_orbital":
                        o = res["orbital"]
                        extra = f"stored={o['needle_stored']} recalled={o['needle_recalled']} recs={o['records']} "
                    print(f"{extra}{L:6d} {task:5s} {i:2d} d={depth:.2f} {method:8s} ok={res['correct']!s:5s} "
                          f"T={res['prompt_tokens']} pre={res['prefill_tok_s']:.0f}t/s dec={res['decode_tok_s']:.1f}t/s "
                          f"cache={res['cache_bytes']/2**20:.0f}MiB peak={res['peak_mem_bytes']/2**20:.0f}MiB "
                          f"ans={answer} out={res['text']!r}", flush=True)
    summarize(path)


def summarize(path):
    rows = [json.loads(l) for l in open(path)]
    df = pd.DataFrame(rows)
    g = df.groupby(["target_len", "method"])
    t = pd.DataFrame({
        "n": g.size(),
        "acc_magic": df[df.task == "magic"].groupby(["target_len", "method"])["correct"].mean(),
        "acc_kv": df[df.task == "kv"].groupby(["target_len", "method"])["correct"].mean(),
        "acc_all": g["correct"].mean(),
        "prompt_tok": g["prompt_tokens"].mean().round(0),
        "cache_MiB": (g["cache_bytes"].mean() / 2**20).round(1),
        "peak_GPU_MiB": (g["peak_mem_bytes"].mean() / 2**20).round(0),
        "prefill_tok_s": g["prefill_tok_s"].mean().round(0),
        "decode_tok_s": g["decode_tok_s"].mean().round(1),
    })
    md = t.to_markdown()
    with open(path.replace(".jsonl", "_summary.md"), "w") as f:
        f.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
