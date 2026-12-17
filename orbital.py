"""Orbital memory + orbital recall (paper §3.3-3.5), single-long-input path.

Published (followed): statements are stored as TEXT with their true position and the span of text right
before them; one write gate uses the model's own surprisal while it read the unit; recall candidates share
content words with the prompt and are ranked by word rarity in the store (plus undisclosed terms);
selected records are rehydrated as K/V by re-prefilling [anchor][preceding span][record] from position 0
in a second context sharing the weights; only the record's K/V are kept and placed in the recalled pool,
in the frame just behind bridge+window, for the current turn only; nothing is added to the prompt.
A record still inside the exact window is not recalled.

Our choices (not published): sentence splitting, the gate (mean token surprisal in the top `keep_frac`
of the document's units, plus a store budget), IDF over the store, top-k / pool-size limits, preceding
span length. Undisclosed recall terms (model attention to candidates, record links, time, update
history) are not implemented.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, asdict

import torch

import sgf

STOP = set("""a an the and or but if then else of to in on at by for with from as is are was were be been being
this that these those it its it's he she they them his her their we you your i me my our us not no yes do does did
done have has had having will would can could should may might must shall what which who whom whose when where why
how there here than so such also into about over under after before between during through up down out off
above below again further once all any both each few more most other some own same only very just""".split())


def content_words(text: str):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3 and w not in STOP} | \
           {w for w in re.findall(r"[a-z]+-[a-z]+", text.lower())}


@dataclass
class OrbitalConfig:
    keep_frac: float = 0.75  # write gate: keep units whose mean surprisal is in the top 75% of the document.
    #                          Calibrated so the store is ~10 B per input token, the paper's reported ratio
    #                          (0.04 MB @4K ... 0.4 MB @32K). v2a used 0.15 (too strict for digit needles).
    rel_score: float = 0.5  # recall keeps candidates scoring >= rel_score * best score (our choice)
    min_tokens: int = 4
    max_tokens: int = 64  # longer units are cut into pieces of this size
    max_records: int = 4096  # store budget (records)
    pre_span: int = 64  # tokens of preceding text stored with each record
    top_k: int = 4  # records recalled per turn
    pool_tokens: int = 256  # must equal SGFConfig.pool

    def asdict(self):
        return asdict(self)


@dataclass
class Record:
    text: str
    pos: int  # true position of the first token
    ids: list
    pre_ids: list
    surprisal: float
    words: set


class OrbitalMemory:
    def __init__(self, cfg: OrbitalConfig):
        self.cfg = cfg
        self.records: list[Record] = []
        self.gate_log = {}

    def nbytes(self):
        # what the store holds: statement text + preceding-span text (stored as token ids, 4 B each)
        return sum(len(r.text.encode()) + 4 * len(r.pre_ids) + 8 for r in self.records)

    # ------------------------------------------------------------------ write
    def write_document(self, tok, body_ids: list, nll: torch.Tensor, start_pos: int = 0):
        """body_ids: token ids of the body; nll[i] = surprisal of body_ids[i] given the prefix (nats),
        nll[0] undefined (set to nan). Splits into statement units and stores those passing the gate."""
        cfg = self.cfg
        units = []  # (start, end) token index ranges
        s = 0
        for i, t in enumerate(body_ids):
            piece = tok.decode([t])
            if re.search(r"[.!?]['\"]?\s*$", piece) or "\n" in piece:
                if i + 1 - s >= 1:
                    units.append((s, i + 1))
                s = i + 1
        if s < len(body_ids):
            units.append((s, len(body_ids)))
        # cut long units
        cut = []
        for a, b in units:
            while b - a > cfg.max_tokens:
                cut.append((a, a + cfg.max_tokens))
                a += cfg.max_tokens
            cut.append((a, b))
        units = [(a, b) for a, b in cut if b - a >= cfg.min_tokens]
        scores = []
        for a, b in units:
            v = nll[max(a, 1):b]
            v = v[~torch.isnan(v)]
            scores.append(float(v.mean()) if len(v) else 0.0)
        if not units:
            return
        thr = torch.tensor(scores).quantile(1 - cfg.keep_frac).item()
        self.gate_log = {"units": len(units), "threshold_nats": thr}
        for (a, b), sc in zip(units, scores):
            if sc < thr:
                continue
            text = tok.decode(body_ids[a:b])
            self.records.append(Record(text=text, pos=start_pos + a, ids=body_ids[a:b],
                                       pre_ids=body_ids[max(0, a - cfg.pre_span):a], surprisal=sc,
                                       words=content_words(text)))
        if len(self.records) > cfg.max_records:  # keep the most surprising
            self.records.sort(key=lambda r: -r.surprisal)
            self.records = sorted(self.records[:cfg.max_records], key=lambda r: r.pos)
        self.gate_log["records"] = len(self.records)
        self.gate_log["all_scores"] = list(zip([start_pos + a for a, _ in units], scores))

    # ------------------------------------------------------------------ recall
    def select(self, prompt_text: str, exact_from_pos: int, anchor_len: int = 0):
        q = content_words(prompt_text)
        N = len(self.records)
        if not q or not N:
            return []
        df = {}
        for r in self.records:
            for w in r.words & q:
                df[w] = df.get(w, 0) + 1
        idf = {w: math.log((N + 1) / (c + 0.5)) for w, c in df.items()}
        scored = []
        for r in self.records:
            if r.pos >= exact_from_pos or r.pos < anchor_len:  # still exact (window or anchor)
                continue
            sh = r.words & q
            if sh:
                scored.append((sum(idf[w] for w in sh), r))
        scored.sort(key=lambda x: -x[0])
        picks, used = [], 0
        best = scored[0][0] if scored else 0
        for sc, r in scored:
            if sc < self.cfg.rel_score * best:
                break
            if len(picks) >= self.cfg.top_k:
                break
            if used + len(r.ids) > self.cfg.pool_tokens:
                continue
            picks.append(r)
            used += len(r.ids)
        return sorted(picks, key=lambda r: r.pos)

    # ------------------------------------------------------------------ rehydrate
    @torch.no_grad()
    def rehydrate(self, model, sink_mask, anchor_ids: list, picks: list):
        """Second context on the same weights: [anchor][preceding span][record] from position 0, full
        (identity-frame) attention. Returns per-layer (k_pre, v) of the record tokens, concatenated."""
        if not picks:
            return None
        import runner
        L = model.config.num_hidden_layers
        ks = [[] for _ in range(L)]
        vs = [[] for _ in range(L)]
        for r in picks:
            ids = anchor_ids + r.pre_ids + r.ids
            big = sgf.SGFConfig(anchor=len(anchor_ids), window=1 << 20, bridge=0, wells=1 << 20, band=1 << 20,
                                skip_sinks=False, frame="paper")
            cache = runner.make_sgf_cache(model, sink_mask, big)
            x = torch.tensor([ids], device=model.device)
            runner.forward_logits(model, x, "sgf", cache, 0)
            m = len(r.ids)
            for li, st in enumerate(cache.layers):
                ks[li].append(st.recent_k[:, -m:])
                vs[li].append(st.recent_v[:, -m:])
            del cache
        return [(torch.cat(ks[i], 1), torch.cat(vs[i], 1)) for i in range(L)]
