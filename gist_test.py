"""Field-only long-range "gist" test (orbital memory off).

A document of target_len tokens is built from Wikipedia (WikiText-103 test) article bodies with titles and section
headings removed. One "target" article segment (~1200 tokens, from the start of the article) is placed early in the
document, so it ends far outside every method's exact recent window; the rest is filler from other articles. The model
is then asked, as a 4-way multiple choice, which subject was discussed: the target's title vs 3 titles of articles
that do not appear. Scored by the next-token probabilities of the letters A-D (no generation), correct letter
position balanced. A no-document run gives the model's prior (chance ~25%).

usage: python gist_test.py --n 40 --lengths 8192,16384 --variants JSON --tag gist
"""
import argparse
import json
import os
import random
import re

import pandas as pd
import torch
from transformers import DynamicCache

import runner
import sgf

TARGET_TOK = 1200
LETTERS = ["A", "B", "C", "D"]


def clean(s):
    s = s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    s = re.sub(r" ([,.;:!?)\]'])", r"\1", s)
    s = re.sub(r"([(\[]) ", r"\1", s)
    return s


def articles():
    df = pd.read_parquet(os.path.join(runner.HERE, "data", "wikitext103_test.parquet"))
    out, title, body = [], None, []
    for line in df["text"].tolist():
        if re.match(r"^ = [^=].* = \n$", line):
            if title and sum(map(len, body)) > 6000:
                out.append((title, clean("".join(body))))
            title, body = clean(line.strip().strip("=").strip()), []
        elif re.match(r"^ (= )+.* (= )+\n$", line):
            continue  # section heading
        elif title is not None:
            body.append(line)
    if title and sum(map(len, body)) > 6000:
        out.append((title, clean("".join(body))))
    return out


def make_sample(tok, arts, art_ids, L, rng):
    idx = list(range(len(arts)))
    rng.shuffle(idx)
    target, distract, fill = idx[0], idx[1:4], idx[4:]
    tgt = art_ids[target][:TARGET_TOK]
    filler = []
    for j in fill:
        filler += art_ids[j]
        if len(filler) > L:
            break
    q_opts = [arts[target][0]] + [arts[j][0] for j in distract]
    correct = rng.randrange(4)
    order = [1, 2, 3]
    rng.shuffle(order)
    opts = order[:]
    opts.insert(correct, 0)
    choice_txt = "\n".join(f"{LETTERS[i]}. {q_opts[o]}" for i, o in enumerate(opts))
    question = (f"Which one of the following subjects is discussed in the text above?\n{choice_txt}\n"
                f"Answer with the letter only.")

    def build(ctx_tok, depth):
        start = int(depth * (ctx_tok - len(tgt)))
        body = filler[:start] + tgt + filler[start:ctx_tok - len(tgt)]
        ctx = tok.decode(body)
        msgs = [{"role": "user", "content": f"Read the following text carefully.\n\n{ctx}\n\n{question}"}]
        return tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False,
                                       return_tensors="pt", return_dict=True)["input_ids"], start

    depth = rng.uniform(0.05, 0.5)
    ids, _ = build(L - 250, depth)
    ids, start = build(L - 250 + (L - ids.shape[1]), depth)
    prior_msgs = [{"role": "user", "content": question}]
    prior = tok.apply_chat_template(prior_msgs, add_generation_prompt=True, enable_thinking=False,
                                    return_tensors="pt", return_dict=True)["input_ids"]
    return ids, prior, correct, {"target": arts[target][0], "depth": depth, "tgt_start": start,
                                 "tgt_end_from_last": ids.shape[1] - (start + len(tgt))}


@torch.no_grad()
def last_logits(model, ids, mode, state):
    T = ids.shape[1]
    lg = None
    for s in range(0, T, runner.CHUNK):
        lg = runner.forward_logits(model, ids[:, s:s + runner.CHUNK].cuda(), mode, state, s)
    return lg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--lengths", default="8192,16384")
    ap.add_argument("--variants", default=None)
    ap.add_argument("--tag", default="gist")
    ap.add_argument("--seed_offset", type=int, default=0)
    args = ap.parse_args()
    tok, model, sink = runner.load()
    arts = articles()
    art_ids = [tok(b, add_special_tokens=False).input_ids for _, b in arts]
    letter_ids = [tok.encode(x, add_special_tokens=False) for x in LETTERS]
    assert all(len(x) == 1 for x in letter_ids), letter_ids
    letter_ids = [x[0] for x in letter_ids]
    variants = {k: sgf.SGFConfig(**v) for k, v in json.loads(args.variants).items()} if args.variants else {
        "sgf": sgf.SGFConfig(), "streaming_equal_mem": sgf.SGFConfig(wells=0, window=1024, bridge=256)}
    path = os.path.join(runner.HERE, "results", f"{args.tag}.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            done.add((r["len"], r["i"], r["method"]))
    print(f"{len(arts)} articles", flush=True)
    with open(path, "a") as f:
        for L in [int(x) for x in args.lengths.split(",")]:
            for i in range(args.n):
                rng = random.Random(10_000 * L + i + args.seed_offset)
                ids, prior, correct, meta = make_sample(tok, arts, art_ids, L, rng)
                runs = [("prior", None), ("full_kv", None)] + list(variants.items())
                for name, cfg in runs:
                    if (L, i, name) in done:
                        continue
                    if name == "prior":
                        lg = last_logits(model, prior, "baseline", DynamicCache())
                    elif name == "full_kv":
                        lg = last_logits(model, ids, "baseline", DynamicCache())
                    else:
                        lg = last_logits(model, ids, "sgf", runner.make_sgf_cache(model, sink, cfg))
                    p = lg[letter_ids].softmax(-1)
                    r = {"len": L, "i": i, "method": name, "correct": correct, "pred": int(p.argmax()),
                         "acc": int(p.argmax()) == correct, "p_correct": p[correct].item(),
                         "n_tokens": ids.shape[1], **meta}
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                torch.cuda.empty_cache()
                print(L, i, flush=True)
    d = pd.read_json(path, lines=True)
    t = d.groupby(["len", "method"], sort=False)[["acc", "p_correct"]].mean().round(3)
    t["n"] = d.groupby(["len", "method"], sort=False).size()
    md = t.to_markdown()
    open(os.path.join(runner.HERE, "results", f"{args.tag}_summary.md"), "w").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
