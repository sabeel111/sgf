"""Semantic Gravity Fields (SGF): a fixed-size, per-layer KV layout for Llama-style models.

Research reimplementation from a verbal description only (no reference code exists).

Per attention layer the growing KV cache is replaced by

    [anchor][wells][bridge][window][current]

* anchor  : the first `anchor` tokens, kept exact.
* wells   : at most `wells` entries per KV head. Each holds the mass-weighted mean
            pre-RoPE key, mean value, mass (token count) and mean original position.
* bridge  : exact tokens that have left the window but are not yet absorbed. They are still
            attended to. When the bridge reaches `bridge` tokens it is absorbed into the wells
            in one batch (amortizes merge cost).
* window  : the most recent `window` tokens, exact.
* current : the tokens being processed now (a prefill chunk or one decode token).

Keys are stored BEFORE RoPE and rotated at read time with positions in a fixed frame:
    anchor -> 0..A-1 (unchanged)
    wells  -> band [A, A+band), order-preserving linear compression of their mean positions
              (older = farther from the current token)
    bridge/window/current -> contiguous, relative distances exact, ending at the frame end.
When the sequence fits in the frame, the mapping is the identity, so SGF == full attention.

log(mass) is added to the attention logit of every well (a well of mass m behaves like m
identical tokens). Punctuation / whitespace / chat-markup tokens (attention sinks) are not
absorbed into wells: they are dropped when they leave the bridge.

Over budget: Ward-style merge of the two wells with closest keys,
    cost(i, j) = m_i m_j / (m_i + m_j) * ||k_i - k_j||^2   (pre-RoPE keys, per KV head).
Several merges per round are done in parallel on disjoint mutual nearest neighbours, cheapest first:
a batched approximation of greedy closest-pair merging, used for speed. Ward only penalizes merging two
heavy wells; the paper's "merge heavy wells last" protection is not reproduced.
"""
from __future__ import annotations

import dataclasses
import math
import unicodedata
from dataclasses import dataclass, asdict

import torch
import torch.nn.functional as F


@dataclass
class SGFConfig:
    anchor: int = 32
    wells: int = 512  # per KV head, per layer
    bridge: int = 256
    window: int = 512
    band: int = 512  # positions reserved for wells in the frame
    skip_sinks: bool = True
    mass_bias: object = True  # True/"log": +log m; False/"none"; "half": +0.5 log m; "cap:X": +min(log m, X)
    var_corr: str = "none"  # Jensen correction for merged wells: "none" | "pair" (per RoPE pair) | "scalar"
    var_lambda: float = 1.0  # multiplier on the variance correction
    var_cap: bool = False  # cap the correction at log(mass)
    evict: str = "none"  # baselines: "h2o" (keep old tokens with most accumulated attention) | "tova" (most
    #                       attention from the current queries); exact tokens, no merging; use with frame="true"
    protect: str = "none"  # SGF + attention protection: "vip" (top-`vip` exact tokens by accumulated attention are
    #                         never merged; demoted ones are merged, not dropped) | "cost" (merge cost x (1 + beta (r_i + r_j)),
    #                         r = well's accumulated attention / mean)
    vip: int = 256
    protect_beta: float = 1.0
    layer_cfg: dict | None = None  # {layer_idx: {field: value}} per-layer overrides (hybrid layouts)
    attn_stats: bool = False  # record share of attention probability landing on wells (diagnostic, slower)
    pool: int = 0  # recalled-pool slots in the frame (orbital recall); 0 = no pool
    frame: str = "paper"  # "true": original positions (eviction baselines); "paper": age map + min-gap spacing (paper §3.2); "linear": v1 linear compression
    keep_young_ratio: float = 0.0  # >0: when mass ratio of a merging pair >= this, keep the lighter (young,
    #                                sharp) well's key/value instead of averaging (paper §3.1 maintenance; threshold ours)

    def frame_size(self, max_chunk: int) -> int:
        return self.anchor + self.band + self.pool + self.bridge + self.window + max_chunk

    def asdict(self):
        return asdict(self)


def build_sink_mask(tokenizer, vocab_size: int) -> torch.Tensor:
    """True for tokens that are never absorbed into wells: special/chat markup, whitespace-only
    and punctuation-only tokens."""
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    special = set(tokenizer.all_special_ids)
    for tok in tokenizer.get_added_vocab().values():
        special.add(tok)
    for i in range(min(vocab_size, len(tokenizer))):
        if i in special:
            mask[i] = True
            continue
        s = tokenizer.decode([i]).strip()
        if s == "" or all(unicodedata.category(c).startswith("P") for c in s):
            mask[i] = True
    return mask


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class LayerState:
    def __init__(self):
        self.anchor_k = self.anchor_v = None  # [H, a, D]
        self.wells_k = self.wells_v = None  # [H, n, D]
        self.wells_m = self.wells_p = None  # [H, n] float32
        self.wells_sc = self.recent_sc = None  # [H, n] / [H, r] attention scores (eviction baselines)
        self.wells_s = None  # [H, n, P] bf16: centered sum of squares of member keys (P=64 RoPE pairs, or 1)
        self.recent_k = self.recent_v = None  # [H, r, D] (bridge + window)
        self.recent_pos = None  # [r] long (original positions)
        self.recent_sink = None  # [r] bool
        self.pool_k = self.pool_v = None  # [H, P, D] recalled pool (pre-RoPE), current turn only

    def pool_nbytes(self):
        return 0 if self.pool_k is None else 2 * self.pool_k.numel() * self.pool_k.element_size()

    def nbytes(self):
        tot = 0
        for t in (self.anchor_k, self.anchor_v, self.wells_k, self.wells_v, self.wells_m,
                  self.wells_p, self.wells_s, self.wells_sc, self.recent_sc, self.recent_k, self.recent_v, self.recent_pos):
            if t is not None:
                tot += t.numel() * t.element_size()
        return tot


class SGFCache:
    """Holds all per-layer state. Before each model call, `begin(input_ids, start_pos)` tells
    it the original positions and sink flags of the tokens being fed."""

    def __init__(self, cfg: SGFConfig, num_layers: int, sink_mask: torch.Tensor, rotary_inv_freq,
                 attention_scaling: float = 1.0):
        self.base_cfg = cfg
        over = {int(k): v for k, v in (cfg.layer_cfg or {}).items()}
        self.cfgs = [dataclasses.replace(cfg, layer_cfg=None, **over.get(i, {})) for i in range(num_layers)]
        self.cfg = self.cfgs[0]  # switched to the current layer's config at the start of attend()
        self.layers = [LayerState() for _ in range(num_layers)]
        self.sink_mask = sink_mask
        self.inv_freq = rotary_inv_freq.float()
        self.attention_scaling = attention_scaling
        self.cur_pos = None
        self.cur_sink = None
        self.stats = {"merges": 0, "absorbed": 0, "dropped_sinks": 0, "max_frame_pos": 0.0}

    # ---------------------------------------------------------------- bookkeeping
    def begin(self, input_ids: torch.Tensor, start_pos: int):
        C = input_ids.shape[-1]
        dev = input_ids.device
        self.cur_pos = torch.arange(start_pos, start_pos + C, device=dev)
        if self.base_cfg.skip_sinks:
            self.cur_sink = self.sink_mask.to(dev)[input_ids[0]]
        else:
            self.cur_sink = torch.zeros(C, dtype=torch.bool, device=dev)

    def nbytes(self):
        return sum(l.nbytes() for l in self.layers)

    def pool_nbytes(self):
        return sum(l.pool_nbytes() for l in self.layers)

    def set_pool(self, kv):
        """kv: per-layer list of (k_pre [H,P,D], v [H,P,D]) or None to clear (start of a new turn)."""
        for i, st in enumerate(self.layers):
            st.pool_k, st.pool_v = (None, None) if kv is None else kv[i]

    def n_entries(self, layer=0):
        l = self.layers[layer]
        a = 0 if l.anchor_k is None else l.anchor_k.shape[1]
        n = 0 if l.wells_k is None else l.wells_k.shape[1]
        r = 0 if l.recent_k is None else l.recent_k.shape[1]
        return a, n, r

    def _cos_sin(self, pos: torch.Tensor, dtype):
        # pos: [..., L] float -> cos/sin [..., L, D]
        freqs = pos.float()[..., None] * self.inv_freq.to(pos.device)
        emb = torch.cat((freqs, freqs), dim=-1)
        return (emb.cos() * self.attention_scaling).to(dtype), (emb.sin() * self.attention_scaling).to(dtype)

    def _rope(self, x, pos):
        # x: [H, L, D]; pos: [L] or [H, L]
        cos, sin = self._cos_sin(pos, x.dtype)
        if cos.dim() == 2:
            cos, sin = cos[None], sin[None]
        return x * cos + rotate_half(x) * sin

    def _mass_bias(self, m):
        mb = self.cfg.mass_bias
        if mb is True or mb == "log":
            return torch.log(m)
        if mb is False or mb == "none":
            return torch.zeros_like(m)
        if mb == "half":
            return 0.5 * torch.log(m)
        if isinstance(mb, str) and mb.startswith("cap:"):
            return torch.log(m).clamp(max=float(mb[4:]))
        raise ValueError(f"unknown mass_bias {mb!r}")

    def _var_correction(self, qr, st, scaling, rep):
        """Second-order (Gaussian) estimate of log mean_i exp(s q.k_i) - s q.mu for each well:
        0.5 s^2 q^T Sigma q with an isotropic variance per RoPE pair (d, d+D/2), rotation-invariant."""
        cfg = self.cfg
        D = qr.shape[-1]
        h = D // 2
        q = qr.float()
        m = st.wells_m.repeat_interleave(rep, 0)  # [Hq, n]
        S = st.wells_s.float().repeat_interleave(rep, 0)  # [Hq, n, P]
        s2 = (scaling * self.attention_scaling) ** 2  # qr already carries attention_scaling; rotated keys add one more
        if S.shape[-1] == 1:  # scalar: per-dim variance = S / (D m)
            qn = (q * q).sum(-1)  # [Hq, C]
            corr = 0.5 * s2 * qn[:, :, None] * (S[..., 0] / (D * m))[:, None, :]
        else:  # per pair: per-dim variance = S_p / (2 m)
            qp = q[..., :h] ** 2 + q[..., h:] ** 2  # [Hq, C, h]
            corr = 0.5 * s2 * torch.einsum("hcp,hnp->hcn", qp, S / (2 * m[..., None]))
        corr = cfg.var_lambda * corr
        if cfg.var_cap:
            corr = torch.minimum(corr, torch.log(m)[:, None, :])
        self.stats["var_corr_mean"] = self.stats.get("var_corr_mean", 0.0) * 0.99 + 0.01 * corr.mean().item()
        return corr

    def _received(self, qr, K, mask, scaling, rep, H):
        """Attention probability each key receives from this chunk's queries, summed over the GQA group
        (H2O) - for TOVA averaged over queries. Returns [H, L]."""
        Hq, C, _ = qr.shape
        out = torch.zeros(Hq, K.shape[1], device=qr.device)
        for h0 in range(0, Hq, 4):
            lg = torch.einsum("hcd,hld->hcl", qr[h0:h0 + 4].float(), K[h0:h0 + 4].float()) * scaling
            if mask is not None:
                lg = lg + (mask[h0:h0 + 4] if mask.shape[0] > 1 else mask).float()
            p = lg.softmax(-1)
            out[h0:h0 + 4] = p.mean(1) if self.cfg.evict == "tova" else p.sum(1)
        return out.view(H, rep, -1).sum(1)

    def _record_share(self, qr, K, mask, scaling, a, n):
        """Mean over query heads/tokens of the softmax probability on the wells block, and on the
        single heaviest-scoring well. Accumulated per layer in self.stats['well_share']."""
        s_tot = s_top = 0.0
        Hq = qr.shape[0]
        for h0 in range(0, Hq, 2):  # a few heads at a time to bound memory at 16K
            m = mask[h0:h0 + 2] if mask.shape[0] > 1 else mask
            logits = torch.einsum("hcd,hld->hcl", qr[h0:h0 + 2].float(), K[h0:h0 + 2].float()) * scaling + m.float()
            p = logits.softmax(-1)[:, :, a:a + n]
            s_tot += p.sum(-1).sum().item() / p.shape[1]
            s_top += p.max(-1).values.sum().item() / p.shape[1]
            del logits, p
        sh = self.stats.setdefault("well_share", {})
        tot, top, cnt = sh.get(self._cur_layer, (0.0, 0.0, 0))
        sh[self._cur_layer] = (tot + s_tot / Hq, top + s_top / Hq, cnt + 1)

    # ---------------------------------------------------------------- attention
    def attend(self, layer_idx: int, q, k, v, scaling: float):
        """q: [Hq, C, D], k/v: [H, C, D] pre-RoPE. Returns [Hq, C, D] and updates state."""
        cfg = self.cfg
        st = self.layers[layer_idx]
        self.cfg = cfg = self.cfgs[layer_idx]
        self._cur_layer = layer_idx
        if getattr(self, "stash", None) is not None and layer_idx in self.stash:
            self.stash[layer_idx].append((q.detach().clone(), k.detach().clone(), self.cur_pos.clone()))
        H, C, D = k.shape
        Hq = q.shape[0]
        dev, dt = k.device, k.dtype
        cur_pos = self.cur_pos

        a = 0 if st.anchor_k is None else st.anchor_k.shape[1]
        n = 0 if st.wells_k is None else st.wells_k.shape[1]
        r = 0 if st.recent_k is None else st.recent_k.shape[1]
        P = 0 if st.pool_k is None else st.pool_k.shape[1]

        # ---- frame positions
        if cfg.frame == "paper":
            shift, wpos = self._paper_frame(st, n, C, cur_pos, force=P > 0)
        elif cfg.frame == "true":
            shift, wpos = 0, (st.wells_p if n else None)
        else:
            r0 = int(st.recent_pos[0]) if r > 0 else int(cur_pos[0])
            old_span = r0 - a
            band_eff = min(cfg.band, old_span) if old_span > 0 else 0
            scale = (band_eff / old_span) if old_span > 0 else 1.0
            shift = r0 - (a + band_eff)
            wpos = a + (st.wells_p - a) * scale if n else None

        keys, vals, biases = [], [], []
        if a:
            keys.append(self._rope(st.anchor_k, torch.arange(a, device=dev)))
            vals.append(st.anchor_v)
            biases.append(torch.zeros(H, a, device=dev))
        if n:
            keys.append(self._rope(st.wells_k, wpos))
            vals.append(st.wells_v)
            biases.append(self._mass_bias(st.wells_m))
        if P:
            # pool sits contiguously right behind the bridge/window block
            first_recent = (int(st.recent_pos[0]) if r else int(cur_pos[0])) - shift
            ppos = torch.arange(first_recent - P, first_recent, device=dev)
            keys.append(self._rope(st.pool_k, ppos))
            vals.append(st.pool_v)
            biases.append(torch.zeros(H, P, device=dev))
        if r:
            keys.append(self._rope(st.recent_k, (st.recent_pos - shift)))
            vals.append(st.recent_v)
            biases.append(torch.zeros(H, r, device=dev))
        q_pos = cur_pos - shift
        keys.append(self._rope(k, q_pos))
        vals.append(v)
        self.stats["max_frame_pos"] = max(self.stats["max_frame_pos"], float(q_pos[-1]))
        qr = self._rope(q, q_pos)

        K = torch.cat(keys, 1)
        V = torch.cat(vals, 1)
        L_cache = K.shape[1] - C
        rep = Hq // H
        K = K.repeat_interleave(rep, 0)
        V = V.repeat_interleave(rep, 0)

        use_var = n > 0 and cfg.var_corr != "none" and st.wells_s is not None
        need_bias = n > 0 and (cfg.mass_bias not in (False, "none") or use_var)
        if need_bias or C > 1:
            mask = torch.zeros(Hq if need_bias else 1, C, L_cache + C, device=dev, dtype=torch.float32)
            if need_bias:
                b = torch.cat(biases, 1).repeat_interleave(rep, 0)  # [Hq, L_cache]
                mask[:, :, :L_cache] = b[:, None, :]
            if use_var:
                corr = self._var_correction(qr, st, scaling, rep)  # [Hq, C, n]
                mask[:, :, a:a + n] += corr
            if C > 1:
                causal = torch.ones(C, C, dtype=torch.bool, device=dev).triu(1)
                mask[:, :, L_cache:].masked_fill_(causal, float("-inf"))
            mask = mask.to(dt)
            out = F.scaled_dot_product_attention(qr[None], K[None], V[None], attn_mask=mask[None], scale=scaling)
            if cfg.attn_stats and n > 0:
                self._record_share(qr, K, mask, scaling, a, n)
        else:
            mask = None
            out = F.scaled_dot_product_attention(qr[None], K[None], V[None], scale=scaling)
        if cfg.evict != "none" or cfg.protect != "none":
            recv = self._received(qr, K, mask, scaling, rep, H)  # [H, L_cache + C]
            acc = cfg.evict != "tova"
            if n:
                st.wells_sc = st.wells_sc + recv[:, a:a + n] if acc else recv[:, a:a + n]
            if r:
                o = a + n + P
                st.recent_sc = st.recent_sc + recv[:, o:o + r] if acc else recv[:, o:o + r]
            self._recv_cur = recv[:, L_cache:]

        self._update(st, k, v)
        return out[0]

    def _paper_frame(self, st, n, C, cur_pos, force=False):
        """Paper §3.2. Frame [0, A+S] with S = band + W + B (decode); a prefill chunk of C tokens
        extends the top by C-1 so its last token is pinned at A+S+C-1. Identity while L fits."""
        cfg = self.cfg
        A, G, WB = cfg.anchor, cfg.band, cfg.window + cfg.bridge
        L = int(cur_pos[-1]) + 1
        top = A + G + cfg.pool + WB + C - 1  # pool slots lie between the band and bridge/window
        if L - 1 <= top and not force:  # identity
            return 0, (st.wells_p if n else None)
        shift = (L - 1) - top  # bridge/window/current contiguous behind the pinned query
        if not n:
            return shift, None
        g_far, g_near = float(A), float(A + G - 1)
        p = st.wells_p  # [H, n]
        age = (L - p).clamp_min(WB)
        p_old = p.min(1, keepdim=True).values
        D = (L - p_old - WB).clamp_min(1)
        u = ((age - WB) / D).clamp(0, 1)
        x = g_near - u * (g_near - g_far)
        # min-gap spacing: sort, clamp rank i into [g_far+i*gap, g_near-(n-1-i)*gap], one upward pass
        gap = min(1.0, (g_near - g_far) / max(n - 1, 1))
        xs, order = x.sort(dim=1)
        i = torch.arange(n, device=x.device, dtype=x.dtype)[None]
        xs = torch.maximum(torch.minimum(xs, g_near - (n - 1 - i) * gap), g_far + i * gap)
        xs = torch.cummax(xs - i * gap, dim=1).values + i * gap
        wpos = torch.empty_like(xs).scatter_(1, order, xs)
        return shift, wpos

    # ---------------------------------------------------------------- state update
    def _update(self, st: LayerState, k, v):
        cfg = self.cfg
        pos, sink = self.cur_pos, self.cur_sink
        a = 0 if st.anchor_k is None else st.anchor_k.shape[1]
        if a < cfg.anchor:
            take = min(cfg.anchor - a, k.shape[1])
            ak, av = k[:, :take], v[:, :take]
            st.anchor_k = ak if st.anchor_k is None else torch.cat([st.anchor_k, ak], 1)
            st.anchor_v = av if st.anchor_v is None else torch.cat([st.anchor_v, av], 1)
            k, v, pos, sink = k[:, take:], v[:, take:], pos[take:], sink[take:]
            if cfg.evict != "none" or cfg.protect != "none":
                self._recv_cur = self._recv_cur[:, take:]
        if k.shape[1] == 0:
            return
        if cfg.evict != "none" or cfg.protect != "none":
            st.recent_sc = self._recv_cur if st.recent_sc is None else torch.cat([st.recent_sc, self._recv_cur], 1)
        if st.recent_k is None:
            st.recent_k, st.recent_v, st.recent_pos, st.recent_sink = k, v, pos, sink
        else:
            st.recent_k = torch.cat([st.recent_k, k], 1)
            st.recent_v = torch.cat([st.recent_v, v], 1)
            st.recent_pos = torch.cat([st.recent_pos, pos])
            st.recent_sink = torch.cat([st.recent_sink, sink])
        r = st.recent_k.shape[1]
        if r > cfg.window + cfg.bridge:
            out = r - cfg.window  # absorb the whole bridge, keep the window
            if cfg.evict != "none":
                self._evict(st, st.recent_k[:, :out], st.recent_v[:, :out], st.recent_pos[:out], st.recent_sc[:, :out])
                st.recent_sc = st.recent_sc[:, out:].contiguous()
            else:
                sc = None
                if cfg.protect != "none":
                    sc = st.recent_sc[:, :out]
                    st.recent_sc = st.recent_sc[:, out:].contiguous()
                self._absorb(st, st.recent_k[:, :out], st.recent_v[:, :out], st.recent_pos[:out], st.recent_sink[:out], sc)
            st.recent_k = st.recent_k[:, out:].contiguous()
            st.recent_v = st.recent_v[:, out:].contiguous()
            st.recent_pos = st.recent_pos[out:]
            st.recent_sink = st.recent_sink[out:]

    def _evict(self, st: LayerState, k, v, pos, sc):
        """H2O / TOVA: exact old tokens compete for `wells` slots per KV head by attention score."""
        H, m, D = k.shape
        np_ = pos.float()[None].expand(H, m)
        if st.wells_k is None:
            Wk, Wv, Wp, Ws = k, v, np_.clone(), sc
        else:
            Wk, Wv = torch.cat([st.wells_k, k], 1), torch.cat([st.wells_v, v], 1)
            Wp, Ws = torch.cat([st.wells_p, np_], 1), torch.cat([st.wells_sc, sc], 1)
        if Wk.shape[1] > self.cfg.wells:
            keep = Ws.topk(self.cfg.wells, dim=1).indices
            keep = keep.gather(1, Wp.gather(1, keep).argsort(1))  # back to position order
            g3 = lambda T: T.gather(1, keep[..., None].expand(-1, -1, T.shape[-1]))
            Wk, Wv, Wp, Ws = g3(Wk), g3(Wv), Wp.gather(1, keep), Ws.gather(1, keep)
        st.wells_k, st.wells_v, st.wells_p, st.wells_sc = Wk, Wv, Wp, Ws
        st.wells_m = torch.ones_like(Wp)

    def _absorb(self, st: LayerState, k, v, pos, sink, sc=None):
        if self.cfg.wells == 0:  # ablation: no wells, evicted tokens are dropped (StreamingLLM-like)
            self.stats["dropped_sinks"] += int(sink.sum())
            return
        keep = ~sink
        self.stats["dropped_sinks"] += int(sink.sum())
        k, v, pos = k[:, keep], v[:, keep], pos[keep]
        if sc is not None:
            sc = sc[:, keep]
        H, m, D = k.shape
        if m == 0:
            return
        self.stats["absorbed"] += m
        nk = k.float()
        nv = v.float()
        nm = torch.ones(H, m, device=k.device)
        np_ = pos.float()[None].expand(H, m)
        P = {"none": 0, "pair": D // 2, "scalar": 1}[self.cfg.var_corr]
        ns = torch.zeros(H, m, P, device=k.device) if P else None
        if st.wells_k is None:
            Wk, Wv, Wm, Wp, Ws, Wc = nk, nv, nm, np_.clone(), ns, sc
        else:
            Wk = torch.cat([st.wells_k.float(), nk], 1)
            Wv = torch.cat([st.wells_v.float(), nv], 1)
            Wm = torch.cat([st.wells_m, nm], 1)
            Wp = torch.cat([st.wells_p, np_], 1)
            Ws = torch.cat([st.wells_s.float(), ns], 1) if P else None
            Wc = torch.cat([st.wells_sc, sc], 1) if sc is not None else None
        if self.cfg.protect == "vip" and Wk.shape[1] > self.cfg.wells:
            # exact tokens (mass 1) with the most accumulated attention are set aside, the rest merge
            vip = min(self.cfg.vip, self.cfg.wells)
            pri = torch.where(Wm == 1, Wc, torch.full_like(Wc, -1.0))
            top = pri.topk(vip, dim=1).indices
            prot = torch.zeros_like(Wm, dtype=torch.bool).scatter(1, top, True)
            n_all = Wk.shape[1]
            ip = prot.nonzero()[:, 1].view(H, vip)
            ir = (~prot).nonzero()[:, 1].view(H, n_all - vip)
            def split(T, idx):
                if T is None:
                    return None
                return T.gather(1, idx[..., None].expand(-1, -1, T.shape[-1])) if T.dim() == 3 else T.gather(1, idx)
            parts_p = [split(T, ip) for T in (Wk, Wv, Wm, Wp, Ws, Wc)]
            parts_r = list(self._merge_to_budget(*[split(T, ir) for T in (Wk, Wv, Wm, Wp)], self.cfg.wells - vip,
                                                 split(Ws, ir), split(Wc, ir)))
            cat = lambda a, b: None if a is None else torch.cat([a, b], 1)
            Wk, Wv, Wm, Wp, Ws, Wc = [cat(a, b) for a, b in zip(parts_p, parts_r)]
        else:
            Wk, Wv, Wm, Wp, Ws, Wc = self._merge_to_budget(Wk, Wv, Wm, Wp, self.cfg.wells, Ws, Wc)
        # keep wells ordered by mean position (oldest first) for readability
        order = Wp.argsort(dim=1)
        g = lambda t: t.gather(1, order[..., None].expand_as(t)) if t.dim() == 3 else t.gather(1, order)
        st.wells_k, st.wells_v = g(Wk).to(k.dtype), g(Wv).to(k.dtype)
        st.wells_m, st.wells_p = g(Wm), g(Wp)
        st.wells_s = g(Ws).to(k.dtype) if Ws is not None else None
        st.wells_sc = g(Wc) if Wc is not None else None

    def _merge_to_budget(self, Wk, Wv, Wm, Wp, budget, Ws=None, Wc=None):
        H = Wk.shape[0]
        ar = None
        while Wk.shape[1] > budget:
            n = Wk.shape[1]
            need = n - budget
            sq = (Wk * Wk).sum(-1)  # [H, n]
            d2 = (sq[:, :, None] + sq[:, None, :] - 2 * Wk @ Wk.transpose(1, 2)).clamp_min(0)
            w = Wm[:, :, None] * Wm[:, None, :] / (Wm[:, :, None] + Wm[:, None, :])
            cost = w * d2
            if self.cfg.protect == "cost" and Wc is not None:
                rr = Wc / Wc.mean(1, keepdim=True).clamp_min(1e-9)
                cost = cost * (1 + self.cfg.protect_beta * (rr[:, :, None] + rr[:, None, :]))
            cost.diagonal(dim1=1, dim2=2).fill_(float("inf"))
            cmin, nn = cost.min(-1)  # [H, n]
            ar = torch.arange(n, device=Wk.device)[None].expand(H, n)
            mutual = (nn.gather(1, nn) == ar) & (ar < nn)
            cnt = int(mutual.sum(1).min())
            t = max(1, min(need, cnt))
            # pick t cheapest mutual pairs per head
            c = torch.where(mutual, cmin, torch.full_like(cmin, float("inf")))
            sel = c.topk(t, dim=1, largest=False).indices  # [H, t] -> i
            j = nn.gather(1, sel)  # [H, t]
            mi, mj = Wm.gather(1, sel), Wm.gather(1, j)
            ms = mi + mj
            g3 = lambda T, idx: T.gather(1, idx[..., None].expand(-1, -1, T.shape[-1]))
            ki, kj, vi, vj = g3(Wk, sel), g3(Wk, j), g3(Wv, sel), g3(Wv, j)
            newk = (ki * mi[..., None] + kj * mj[..., None]) / ms[..., None]
            newv = (vi * mi[..., None] + vj * mj[..., None]) / ms[..., None]
            if self.cfg.keep_young_ratio > 0:
                ratio = torch.maximum(mi, mj) / torch.minimum(mi, mj)
                young = (ratio >= self.cfg.keep_young_ratio)[..., None]
                i_light = (mi <= mj)[..., None]
                newk = torch.where(young, torch.where(i_light, ki, kj), newk)
                newv = torch.where(young, torch.where(i_light, vi, vj), newv)
            newp = (Wp.gather(1, sel) * mi + Wp.gather(1, j) * mj) / ms
            if Ws is not None:  # Chan/Ward merge of centered sums of squares
                dk2 = (ki - kj) ** 2  # [H, t, D]
                if Ws.shape[-1] == 1:
                    dk2 = dk2.sum(-1, keepdim=True)
                else:
                    h = dk2.shape[-1] // 2
                    dk2 = dk2[..., :h] + dk2[..., h:]
                si, sj = g3(Ws, sel), g3(Ws, j)
                news = si + sj + (mi * mj / ms)[..., None] * dk2
                if self.cfg.keep_young_ratio > 0:
                    news = torch.where(young, torch.where(i_light, si, sj), news)
            Wk = Wk.scatter(1, sel[..., None].expand(-1, -1, Wk.shape[-1]), newk)
            Wv = Wv.scatter(1, sel[..., None].expand(-1, -1, Wv.shape[-1]), newv)
            Wm = Wm.scatter(1, sel, ms)
            Wp = Wp.scatter(1, sel, newp)
            if Wc is not None:
                Wc = Wc.scatter(1, sel, Wc.gather(1, sel) + Wc.gather(1, j))
            if Ws is not None:
                Ws = Ws.scatter(1, sel[..., None].expand(-1, -1, Ws.shape[-1]), news)
            keep = torch.ones(H, n, dtype=torch.bool, device=Wk.device).scatter(1, j, False)
            idx = keep.nonzero()[:, 1].view(H, n - t)
            Wk, Wv = Wk.gather(1, idx[..., None].expand(-1, -1, Wk.shape[-1])), Wv.gather(1, idx[..., None].expand(-1, -1, Wv.shape[-1]))
            Wm, Wp = Wm.gather(1, idx), Wp.gather(1, idx)
            if Wc is not None:
                Wc = Wc.gather(1, idx)
            if Ws is not None:
                Ws = Ws.gather(1, idx[..., None].expand(-1, -1, Ws.shape[-1]))
            self.stats["merges"] += t
        return Wk, Wv, Wm, Wp, Ws, Wc


# -------------------------------------------------------------------- model patching
_ACTIVE: dict = {"cache": None}


def set_active(cache: SGFCache | None):
    _ACTIVE["cache"] = cache


def patch_llama_attention(model):
    """Wrap every LlamaAttention.forward: if an SGFCache is active, use SGF; otherwise fall
    through to the stock forward (normal full KV cache baseline)."""
    for layer in model.model.layers:
        attn = layer.self_attn
        orig = attn.forward

        def fwd(hidden_states, position_embeddings=None, attention_mask=None, *args, _orig=orig, _attn=attn, **kwargs):
            cache = _ACTIVE["cache"]
            if cache is None:
                return _orig(hidden_states, position_embeddings, attention_mask, *args, **kwargs)
            B, C, _ = hidden_states.shape
            assert B == 1
            hd = _attn.head_dim
            q = _attn.q_proj(hidden_states).view(C, -1, hd).transpose(0, 1)
            k = _attn.k_proj(hidden_states).view(C, -1, hd).transpose(0, 1)
            v = _attn.v_proj(hidden_states).view(C, -1, hd).transpose(0, 1)
            out = cache.attend(_attn.layer_idx, q, k, v, _attn.scaling)  # [Hq, C, D]
            out = out.transpose(0, 1).reshape(1, C, -1)
            return _attn.o_proj(out), None

        attn.forward = fwd
