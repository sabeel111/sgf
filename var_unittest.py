"""Unit test of the variance (Jensen) correction on real keys and queries.

One 8K wikitext text is run through SGF with no merging (= full attention) while the pre-RoPE queries
and keys of a few layers are captured. The old keys (positions 32 .. T-769) are clustered into 512 wells
with SGF's own merge code; a one-hot "value" tracks each well's members. For each query (the last 256
tokens) and well we compare the exact contribution  log sum_{i in well} exp(s q.k_i)  against
  log m + s q.mu              (mass bias only, the paper's form)
  ... + 0.5 s^2 q^T Sigma q   (our correction; "pair" and "scalar" forms, optionally capped at log m)
at two relative rotations (delta = 0 and 600 frame positions).
Reports the signed and absolute error per well, weighted by the well's exact attention, and the error in
total attention mass on the wells block (the Jensen under-attention we want to remove).
usage: python var_unittest.py
"""
import json
import os

import pandas as pd
import torch

import runner
import sgf

LAYERS = [0, 2, 13, 28, 40]
L = 8192
NQ = 256
WELLS = 512


@torch.no_grad()
def main():
    tok, model, sink = runner.load()
    df = pd.read_parquet(os.path.join(runner.HERE, "data", "wikitext103_test.parquet"))
    ids_all = tok("".join(df["text"].tolist()), add_special_tokens=False).input_ids
    ids = torch.tensor([[tok.bos_token_id] + ids_all[1000:1000 + L - 1]])
    cfg = sgf.SGFConfig(wells=100000, band=16384, skip_sinks=False)
    cache = runner.make_sgf_cache(model, sink, cfg)
    cache.stash = {l: [] for l in LAYERS}
    for s in range(0, L, runner.CHUNK):
        x = ids[:, s:s + runner.CHUNK].cuda()
        cache.begin(x, s)
        sgf.set_active(cache)
        model(input_ids=x, position_ids=torch.arange(s, s + x.shape[1], device="cuda")[None], use_cache=False,
              logits_to_keep=1)
        sgf.set_active(None)
    scaling = model.model.layers[0].self_attn.scaling
    rows = []
    for l in LAYERS:
        q = torch.cat([t[0] for t in cache.stash[l]], 1).float()  # [Hq, T, D] pre-RoPE
        k = torch.cat([t[1] for t in cache.stash[l]], 1).float()  # [H, T, D]
        Hq, T, D = q.shape
        H = k.shape[0]
        rep = Hq // H
        lo, hi = 32, T - 768
        ko = k[:, lo:hi]  # [H, N, D]
        N = ko.shape[1]
        qq = q[:, T - NQ:]  # [Hq, NQ, D]
        dev = k.device
        koc = ko.cpu()
        onehot = torch.eye(N)[None].expand(H, N, N).contiguous()
        Wk, Wv, Wm, _, Ws, _ = cache._merge_to_budget(koc.clone(), onehot, torch.ones(H, N),
                                                   torch.arange(N).float()[None].expand(H, N).clone(),
                                                   WELLS, torch.zeros(H, N, D // 2))
        member = (Wv * Wm[..., None]) > 0.5  # [H, W, N]
        del onehot, Wv
        # check: centered sum of squares recomputed from membership (float64) == tracked Ws
        Mf, kd = member.double(), koc.double()
        mu_chk = (Mf @ kd) / Wm.double()[..., None]
        ss = Mf @ (kd ** 2) - Wm.double()[..., None] * mu_chk ** 2
        ss_pair = ss[..., :D // 2] + ss[..., D // 2:]
        rel_err_ws = ((ss_pair - Ws.double()).abs().sum() / ss_pair.abs().sum()).item()
        mu_err = ((mu_chk.float() - Wk).abs().max()).item()
        del Mf, kd
        Wk, Wm, Ws, member = Wk.to(dev), Wm.to(dev), Ws.to(dev), member.to(dev)
        Ssc = Ws.sum(-1, keepdim=True)
        for delta in (0, 600):
            qr = cache._rope(qq, torch.full((NQ,), float(delta), device=q.device))  # keys at rotation 0
            res = {"layer": l, "delta": delta, "Ws_rel_err": rel_err_ws, "mu_err": mu_err}
            acc = {}
            for hq in range(Hq):
                h = hq // rep
                S = scaling * qr[hq] @ ko[h].T  # [NQ, N]
                mx = S.max(-1, keepdim=True).values
                exact = torch.log((S - mx).exp() @ member[h].float().T) + mx  # [NQ, W]
                base = torch.log(Wm[h])[None] + scaling * qr[hq] @ Wk[h].T
                qp = qr[hq, :, :D // 2] ** 2 + qr[hq, :, D // 2:] ** 2
                c_pair = 0.5 * scaling ** 2 * qp @ (Ws[h] / (2 * Wm[h][:, None])).T
                c_sc = 0.5 * scaling ** 2 * (qr[hq] ** 2).sum(-1, keepdim=True) * (Ssc[h, :, 0] / (D * Wm[h]))[None]
                capv = torch.log(Wm[h])[None]
                ests = {"mass_only": base, "pair": base + c_pair, "scalar": base + c_sc,
                        "pair_cap": base + torch.minimum(c_pair, capv), "pair_half": base + 0.5 * c_pair}
                w = exact.softmax(-1)  # how much each well matters to this query
                tot_exact = torch.logsumexp(exact, -1)
                for name, e in ests.items():
                    err = e - exact
                    a = acc.setdefault(name, [0.0, 0.0, 0.0])
                    a[0] += (w * err).sum(-1).mean().item() / Hq  # attention-weighted signed error (nats)
                    a[1] += (w * err.abs()).sum(-1).mean().item() / Hq
                    a[2] += (torch.logsumexp(e, -1) - tot_exact).mean().item() / Hq  # log ratio of block mass
            for name, (se, ae, bm) in acc.items():
                rows.append({**res, "est": name, "w_signed_err": round(se, 4), "w_abs_err": round(ae, 4),
                             "block_mass_logratio": round(bm, 4)})
        print(json.dumps([r for r in rows if r["layer"] == l and r["delta"] == 0]), flush=True)
        del member, mu_chk, ss
        torch.cuda.empty_cache()
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(runner.HERE, "results", "var_unittest.csv"), index=False)
    t = out.groupby(["est"], sort=False)[["w_signed_err", "w_abs_err", "block_mass_logratio"]].mean().round(4)
    print(t.to_markdown())
    print("max Ws_rel_err", out.Ws_rel_err.max())
    open(os.path.join(runner.HERE, "results", "var_unittest_summary.md"), "w").write(
        t.to_markdown() + "\n\nper layer/delta:\n\n" +
        out.pivot_table(index=["layer", "delta"], columns="est", values="block_mass_logratio").round(3).to_markdown() + "\n")


if __name__ == "__main__":
    main()
