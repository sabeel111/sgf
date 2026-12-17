"""Builds results/REPORT_TABLES.md from the raw result files (every README number comes from here)."""
import glob
import json
import os

import pandas as pd

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load(path):
    return pd.DataFrame([json.loads(l) for l in open(path)])


def niah_table(df):
    df = df.copy()
    df["field_MiB"] = df["cache_bytes"] / 2**20
    df["pool_MiB"] = df.get("pool_bytes", 0) / 2**20 if "pool_bytes" in df else 0
    df["store_KiB"] = df["orbital_store_bytes"] / 2**10 if "orbital_store_bytes" in df else float("nan")
    g = df.groupby(["target_len", "method"])
    t = pd.DataFrame({
        "n": g.size(),
        "magic": df[df.task == "magic"].groupby(["target_len", "method"])["correct"].mean(),
        "kv": df[df.task == "kv"].groupby(["target_len", "method"])["correct"].mean(),
        "all": g["correct"].mean(),
        "KV/field MiB": g["field_MiB"].mean(),
        "pool MiB": g["pool_MiB"].mean() if "pool_MiB" in df else 0,
        "store KiB": g["store_KiB"].median(),
        "peak GPU MiB": g["peak_mem_bytes"].mean() / 2**20,
        "prefill tok/s": g["prefill_tok_s"].mean(),
        "decode tok/s": g["decode_tok_s"].mean(),
    })
    return t.round(3)


def main():
    out = []
    p = os.path.join(R, "niah.jsonl")
    if os.path.exists(p):
        df = load(p)
        out += ["## Needle-in-a-haystack (20 samples per task per length; paper frame)\n",
                niah_table(df).to_markdown(), ""]
        o = df[df.method == "sgf_orbital"]
        if len(o):
            o = o.assign(stored=o.orbital.map(lambda x: x["needle_stored"]),
                         recalled=o.orbital.map(lambda x: x["needle_recalled"]),
                         records=o.orbital.map(lambda x: x["records"]),
                         wr_s=o.get("write_recall_s"))
            o = o.assign(n_picks=o.orbital.map(lambda x: len(x["picks"])))
            t = o.groupby("target_len").agg(stored=("stored", "mean"), recalled=("recalled", "mean"),
                                            picks=("n_picks", "mean"),
                                            correct=("correct", "mean"), records=("records", "median"),
                                            write_recall_s=("wr_s", "mean"))
            out += ["### Orbital memory diagnostics (needle stored by the write gate / recalled for the question)\n",
                    t.round(3).to_markdown(), ""]
            miss = o[~o.correct]
            if len(miss):
                out += ["### SGF+orbital misses\n",
                        miss[["target_len", "task", "idx", "depth", "answer", "text", "stored", "recalled"]]
                        .to_markdown(index=False), ""]
        s = df[df.method == "sgf"]
        out += ["### Plain SGF successes (depth of needle)\n",
                s[s.correct][["target_len", "task", "depth"]].to_markdown(index=False), ""]
    p = os.path.join(R, "heldout.jsonl")
    if os.path.exists(p):
        out += ["## Held-out check (fresh seeds, 10 samples per task per length; v2b config frozen)\n",
                niah_table(load(p)).to_markdown(), ""]
    p = os.path.join(R, "niah_orbital_v2a.jsonl")
    if os.path.exists(p):
        o = load(p)
        o = o.assign(stored=o.orbital.map(lambda x: x["needle_stored"]),
                     recalled=o.orbital.map(lambda x: x["needle_recalled"]))
        t = o.groupby("target_len").agg(acc=("correct", "mean"), stored=("stored", "mean"),
                                        recalled=("recalled", "mean"))
        rk = o[o.recalled]
        t["acc_when_recalled"] = rk.groupby("target_len")["correct"].mean()
        out += ["## Orbital v2a (first attempt: keep_frac 0.15, no relative recall cut, markup in query)\n",
                niah_table(o).to_markdown(), "", t.round(3).to_markdown(), ""]
    p = os.path.join(R, "niah_v1_linearframe.jsonl")
    if os.path.exists(p):
        out += ["## v1 (linear position frame), same samples\n", niah_table(load(p)).to_markdown(), ""]
    rows = []
    for f in sorted(glob.glob(os.path.join(R, "abl_*.jsonl"))):
        d = load(f)
        name = os.path.basename(f)[4:-6]
        r = {"variant": name}
        for L, g in d.groupby("target_len"):
            r[f"acc {L}"] = f"{int(g.correct.sum())}/{len(g)}"
        r["field MiB"] = round(d.cache_bytes.mean() / 2**20, 1)
        r["prefill tok/s"] = round(d.prefill_tok_s.mean())
        r["merges (mean)"] = int(d.sgf_stats.map(lambda x: x["merges"]).mean())
        rows.append(r)
    if rows:
        out += ["## Ablations (SGF field only, 10 samples per task per length)\n",
                pd.DataFrame(rows).to_markdown(index=False), ""]
    p = os.path.join(R, "field_eval_summary.md")
    if os.path.exists(p):
        out += ["## Field quality on long wikitext (last 1024 tokens scored, 5 windows per length)\n",
                open(p).read(), ""]
    p = os.path.join(R, "sanity.json")
    if os.path.exists(p):
        s = json.load(open(p))
        rows = [{"comparison": k, "argmax agreement": v.get("argmax_agreement"),
                 "max |dlogit|": v.get("max_abs_logit_diff"), "mean |dlogit|": v.get("mean_abs_logit_diff")}
                for k, v in s.items() if isinstance(v, dict)]
        out += [f"## Sanity check ({s['tokens']} wikitext tokens, teacher forced, vs stock full KV)\n",
                pd.DataFrame(rows).round(4).to_markdown(index=False), ""]
    open(os.path.join(R, "REPORT_TABLES.md"), "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
