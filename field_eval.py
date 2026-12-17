"""Field-quality evaluation (what the paper claims for the field alone): language-modeling quality over
long natural text at fixed memory. For 4K/8K/16K wikitext windows, scores the LAST 1024 tokens with
  - full KV (stock cache)
  - SGF field (default config)
  - streaming at equal memory (anchor + 1280 recent tokens, no wells; same max entries as SGF: 1312)
Metrics: perplexity on the scored tokens, top-1 agreement with full KV, mean KL(full || method).
usage: python field_eval.py [--n 5]
"""
import argparse
import json
import math
import os

import pandas as pd
import torch
from transformers import DynamicCache

import runner
import sgf

SCORE = 1024


@torch.no_grad()
def run(model, ids, mode, state):
    T = ids.shape[1]
    logps, outs = [], []
    for s in range(0, T, runner.CHUNK):
        x = ids[:, s:s + runner.CHUNK].cuda()
        pos = torch.arange(s, s + x.shape[1], device="cuda")[None]
        keep = 0 if s + x.shape[1] > T - SCORE - 1 else 1
        if mode == "baseline":
            out = model(input_ids=x, cache=state, position_ids=pos, use_cache=True, logits_to_keep=keep)
        else:
            state.begin(x, s)
            sgf.set_active(state)
            out = model(input_ids=x, position_ids=pos, use_cache=False, logits_to_keep=keep)
            sgf.set_active(None)
        if keep == 0:
            lg = out.logits[0].float()
            lo = max(0, (T - SCORE - 1) - s)
            outs.append(torch.log_softmax(lg[lo:x.shape[1]], -1).cpu())
        del out
    lp = torch.cat(outs)[:-1]  # predictions for tokens T-SCORE .. T-1
    tgt = ids[0, T - SCORE:]
    return lp[-SCORE:], tgt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--lengths", default="4096,8192,16384")
    ap.add_argument("--variants", default=None,
                    help='JSON {name: SGFConfig kwargs}; default = sgf + streaming_equal_mem')
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    tok, model, sink = runner.load()
    df = pd.read_parquet(os.path.join(runner.HERE, "data", "wikitext103_test.parquet"))
    text = "".join(df["text"].tolist())
    all_ids = tok(text, add_special_tokens=False).input_ids
    if args.variants:
        variants = {k: sgf.SGFConfig(**v) for k, v in json.loads(args.variants).items()}
    else:
        variants = {
            "sgf": sgf.SGFConfig(),
            "streaming_equal_mem": sgf.SGFConfig(wells=0, window=1024, bridge=256),
        }
    rows = []
    for L in [int(x) for x in args.lengths.split(",")]:
        for i in range(args.n):
            start = 1000 + i * 40000
            ids = torch.tensor([[tok.bos_token_id] + all_ids[start:start + L - 1]])
            base_lp, tgt = run(model, ids, "baseline", DynamicCache())
            base_nll = -base_lp.gather(1, tgt[:, None])[:, 0]
            rows.append({"len": L, "i": i, "method": "full_kv", "ppl": math.exp(base_nll.mean()),
                         "top1_agree": 1.0, "kl": 0.0})
            for name, cfg in variants.items():
                cache = runner.make_sgf_cache(model, sink, cfg)
                lp, _ = run(model, ids, "sgf", cache)
                nll = -lp.gather(1, tgt[:, None])[:, 0]
                kl = (base_lp.exp() * (base_lp - lp)).sum(-1).mean().item()
                row = {"len": L, "i": i, "method": name, "ppl": math.exp(nll.mean()),
                       "top1_agree": (lp.argmax(-1) == base_lp.argmax(-1)).float().mean().item(), "kl": kl,
                       "cache_MiB": cache.nbytes() / 2**20}
                ws = cache.stats.get("well_share")
                if ws:
                    row["well_share"] = sum(t / c for t, _, c in ws.values()) / len(ws)
                    row["top_well"] = sum(tp / c for _, tp, c in ws.values()) / len(ws)
                    row["well_share_by_layer"] = json.dumps({l: round(t / c, 4) for l, (t, _, c) in sorted(ws.items())})
                rows.append(row)
                del cache
            print(json.dumps([{k: v for k, v in r.items() if k != "well_share_by_layer"}
                              for r in rows[-(len(variants) + 1):]]), flush=True)
            torch.cuda.empty_cache()
    out = pd.DataFrame(rows)
    os.makedirs(os.path.join(runner.HERE, "results"), exist_ok=True)
    sfx = f"_{args.tag}" if args.tag else ""
    out.to_csv(os.path.join(runner.HERE, "results", f"field_eval{sfx}.csv"), index=False)
    cols = [c for c in ["ppl", "top1_agree", "kl", "well_share", "top_well"] if c in out]
    t = out.groupby(["len", "method"], sort=False)[cols].mean().round(4)
    md = t.to_markdown()
    open(os.path.join(runner.HERE, "results", f"field_eval{sfx}_summary.md"), "w").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
