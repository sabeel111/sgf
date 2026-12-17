"""Sanity check: with budgets large enough that nothing merges, SGF must reproduce the
stock full-KV-cache model (teacher-forced logits on a ~3K-token wikitext prompt)."""
import json
import os
import sys

import pandas as pd
import torch
from transformers import DynamicCache

import runner
import sgf

N_TOK = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
CHUNK = 512


def wikitext_ids(tok, n):
    df = pd.read_parquet(os.path.join(runner.HERE, "data", "wikitext103_test.parquet"))
    text = "".join(df["text"].tolist()[:4000])
    return tok(text, return_tensors="pt").input_ids[:, :n]


@torch.no_grad()
def run(model, ids, mode, state):
    """Teacher-forced pass: prompt in CHUNK-sized pieces. Returns argmax per position and
    float logits for every 16th position (CPU)."""
    am, sub = [], []
    for s in range(0, ids.shape[1], CHUNK):
        x = ids[:, s:s + CHUNK].cuda()
        pos = torch.arange(s, s + x.shape[1], device="cuda")[None]
        if mode == "baseline":
            out = model(input_ids=x, cache=state, position_ids=pos,
                        use_cache=True, logits_to_keep=0)
        else:
            state.begin(x, s)
            sgf.set_active(state)
            out = model(input_ids=x, position_ids=pos, use_cache=False, logits_to_keep=0)
            sgf.set_active(None)
        lg = out.logits[0].float()
        am.append(lg.argmax(-1).cpu())
        idx = [i for i in range(x.shape[1]) if (s + i) % 16 == 0]
        sub.append(lg[idx].cpu())
        del out, lg
    return torch.cat(am), torch.cat(sub)


def main():
    tok, model, sink = runner.load()
    ids = wikitext_ids(tok, N_TOK)
    T = ids.shape[1]
    base_am, base_lg = run(model, ids, "baseline", DynamicCache())
    configs = {
        # nothing ever leaves the window: frame is the identity
        "window_only": sgf.SGFConfig(anchor=4, window=8192, bridge=256, wells=8192, band=8192, skip_sinks=False),
        # tokens pass through the bridge into wells, each well has mass 1, no merges, no drops
        "wells_no_merge": sgf.SGFConfig(anchor=32, window=256, bridge=128, wells=8192, band=8192, skip_sinks=False),
        # informational: same but punctuation/markup dropped on absorption
        "wells_no_merge_skip_sinks": sgf.SGFConfig(anchor=32, window=256, bridge=128, wells=8192, band=8192, skip_sinks=True),
        # informational: the compressed configuration used for the needle test
        "default_compressed": sgf.SGFConfig(),
    }
    results = {"tokens": T, "chunk": CHUNK}
    for name, cfg in configs.items():
        cache = runner.make_sgf_cache(model, sink, cfg)
        am, lg = run(model, ids, "sgf", cache)
        agree = (am == base_am).float().mean().item()
        dlog = (lg - base_lg).abs()
        # agreement after the first point where compression could start to matter
        results[name] = {
            "config": cfg.asdict(),
            "argmax_agreement": agree,
            "max_abs_logit_diff": dlog.max().item(),
            "mean_abs_logit_diff": dlog.mean().item(),
            "stats": cache.stats,
            "entries_layer0": cache.n_entries(0),
        }
        print(name, json.dumps(results[name], default=float), flush=True)
        del cache
        torch.cuda.empty_cache()
    # reference noise floor: run the stock baseline twice
    am2, lg2 = run(model, ids, "baseline", DynamicCache())
    results["baseline_vs_baseline"] = {"argmax_agreement": (am2 == base_am).float().mean().item(),
                                       "max_abs_logit_diff": (lg2 - base_lg).abs().max().item()}
    print("baseline_vs_baseline", results["baseline_vs_baseline"])
    # kernel noise floor: same stock model, eager attention instead of SDPA
    model.set_attn_implementation("eager")
    am3, lg3 = run(model, ids, "baseline", DynamicCache())
    model.set_attn_implementation("sdpa")
    results["baseline_eager_vs_sdpa"] = {"argmax_agreement": (am3 == base_am).float().mean().item(),
                                         "max_abs_logit_diff": (lg3 - base_lg).abs().max().item(),
                                         "mean_abs_logit_diff": (lg3 - base_lg).abs().mean().item()}
    print("baseline_eager_vs_sdpa", results["baseline_eager_vs_sdpa"])
    os.makedirs(os.path.join(runner.HERE, "results"), exist_ok=True)
    with open(os.path.join(runner.HERE, "results", "sanity.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)


if __name__ == "__main__":
    main()
