"""Shared model loading + generation loop for the full-cache baseline and SGF."""
from __future__ import annotations

import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME", os.path.join(HERE, ".hf_home"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DynamicCache

import sgf

MODEL_DIR = os.path.join(HERE, "models", "MiniCPM5-2B")
CHUNK = 512  # prefill chunk, both methods


def load(quant: str = "nf4"):
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    if quant == "nf4":
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    elif quant == "int8":
        q = BitsAndBytesConfig(load_in_8bit=True)
    else:
        q = None
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, quantization_config=q, dtype=torch.bfloat16,
                                                 device_map="cuda:0", attn_implementation="sdpa",
                                                 use_kernels=False)  # no hub kernels: same math for both paths
    model.eval()
    sgf.patch_llama_attention(model)
    sink_mask = build_or_load_sink_mask(tok, model.config.vocab_size)
    return tok, model, sink_mask


def build_or_load_sink_mask(tok, vocab):
    path = os.path.join(HERE, "data", "sink_mask.pt")
    if os.path.exists(path):
        return torch.load(path)
    m = sgf.build_sink_mask(tok, vocab)
    torch.save(m, path)
    return m


def make_sgf_cache(model, sink_mask, cfg: sgf.SGFConfig):
    rot = model.model.rotary_emb
    return sgf.SGFCache(cfg, model.config.num_hidden_layers, sink_mask, rot.inv_freq,
                        getattr(rot, "attention_scaling", 1.0))


def kv_bytes_dynamic(cache: DynamicCache) -> int:
    tot = 0
    for layer in cache.layers:
        for t in (layer.keys, layer.values):
            if t is not None:
                tot += t.numel() * t.element_size()
    return tot


@torch.no_grad()
def forward_logits(model, ids, mode, state, start_pos):
    """One forward call on ids [1, C]; returns last-position logits [vocab] (float)."""
    C = ids.shape[1]
    pos = torch.arange(start_pos, start_pos + C, device=ids.device)[None]
    if mode == "baseline":
        out = model(input_ids=ids, cache=state, position_ids=pos,
                    use_cache=True, logits_to_keep=1)
    else:
        state.begin(ids, start_pos)
        sgf.set_active(state)
        try:
            out = model(input_ids=ids, position_ids=pos, use_cache=False, logits_to_keep=1)
        finally:
            sgf.set_active(None)
    return out.logits[0, -1].float()


@torch.no_grad()
def generate(model, tok, sink_mask, ids, mode="baseline", sgf_cfg=None, max_new_tokens=24, chunk=CHUNK):
    """Greedy generation with chunked prefill. Returns dict with text and measurements."""
    dev = model.device
    ids = ids.to(dev)
    eos = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
              else [model.generation_config.eos_token_id])
    state = DynamicCache() if mode == "baseline" else make_sgf_cache(model, sink_mask, sgf_cfg)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    T = ids.shape[1]
    for s in range(0, T, chunk):
        logits = forward_logits(model, ids[:, s:s + chunk], mode, state, s)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    cache_bytes_prefill = kv_bytes_dynamic(state) if mode == "baseline" else state.nbytes()
    out_ids = []
    steps = 0
    pos = T
    nxt = int(logits.argmax())
    for _ in range(max_new_tokens):
        out_ids.append(nxt)
        if nxt in eos:
            break
        logits = forward_logits(model, torch.tensor([[nxt]], device=dev), mode, state, pos)
        steps += 1
        pos += 1
        nxt = int(logits.argmax())
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    res = {
        "text": tok.decode([i for i in out_ids if i not in eos], skip_special_tokens=True),
        "prompt_tokens": T,
        "new_tokens": len(out_ids),
        "prefill_s": t1 - t0,
        "decode_s": t2 - t1,
        "prefill_tok_s": T / (t1 - t0),
        "decode_steps": steps,
        "decode_tok_s": steps / (t2 - t1) if steps else float("nan"),
        "cache_bytes": cache_bytes_prefill,
        "cache_bytes_end": kv_bytes_dynamic(state) if mode == "baseline" else state.nbytes(),
        "peak_mem_bytes": torch.cuda.max_memory_allocated(),
    }
    if mode == "sgf":
        res["sgf_stats"] = dict(state.stats)
        res["sgf_entries_layer0"] = state.n_entries(0)
    del state
    torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------------------- SGF + orbital memory
@torch.no_grad()
def generate_orbital(model, tok, sink_mask, ids, n_body, sgf_cfg, orb_cfg, max_new_tokens=24, chunk=CHUNK):
    """Paper §3.5 long-input path: body fed in chunks into the field while the model's own surprisal is
    recorded; statement units written to orbital memory; orbital recall on the tail (the question);
    selected records rehydrated into the recalled pool; tail fed last; greedy decode."""
    import dataclasses
    import orbital
    cfg = dataclasses.replace(sgf_cfg, pool=orb_cfg.pool_tokens)
    dev = model.device
    ids = ids.to(dev)
    eos = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
              else [model.generation_config.eos_token_id])
    state = make_sgf_cache(model, sink_mask, cfg)
    mem = orbital.OrbitalMemory(orb_cfg)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    T = ids.shape[1]
    nll = torch.full((n_body,), float("nan"))
    prev_row = None
    for s in range(0, n_body, chunk):
        x = ids[:, s:min(s + chunk, n_body)]
        pos = torch.arange(s, s + x.shape[1], device=dev)[None]
        state.begin(x, s)
        sgf.set_active(state)
        try:
            lg = model(input_ids=x, position_ids=pos, use_cache=False, logits_to_keep=0).logits[0]
        finally:
            sgf.set_active(None)
        # surprisal of token t = -log p(t | prefix), from the previous position's logits
        rows = lg[:-1] if prev_row is None else torch.cat([prev_row[None], lg[:-1]])
        tgt = x[0] if prev_row is not None else x[0, 1:]
        lp = torch.log_softmax(rows.float(), -1).gather(1, tgt[:, None])[:, 0]
        if prev_row is None:
            nll[s + 1:s + x.shape[1]] = -lp.cpu()
        else:
            nll[s:s + x.shape[1]] = -lp.cpu()
        prev_row = lg[-1]
        del lg, rows
    t_body = time.perf_counter()
    body = ids[0, :n_body].tolist()
    mem.write_document(tok, body, nll)
    tail_text = tok.decode(ids[0, n_body:], skip_special_tokens=True)  # no chat markup in recall words
    picks = mem.select(tail_text, exact_from_pos=n_body - cfg.window, anchor_len=cfg.anchor)
    kv = mem.rehydrate(model, sink_mask, body[:cfg.anchor], picks)
    state.set_pool(kv)
    t_recall = time.perf_counter()
    for s in range(n_body, T, chunk):
        logits = forward_logits(model, ids[:, s:min(s + chunk, T)], "sgf", state, s)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    cache_bytes = state.nbytes()
    out_ids, steps, pos = [], 0, T
    nxt = int(logits.argmax())
    for _ in range(max_new_tokens):
        out_ids.append(nxt)
        if nxt in eos:
            break
        logits = forward_logits(model, torch.tensor([[nxt]], device=dev), "sgf", state, pos)
        steps += 1
        pos += 1
        nxt = int(logits.argmax())
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    res = {
        "text": tok.decode([i for i in out_ids if i not in eos], skip_special_tokens=True),
        "prompt_tokens": T, "new_tokens": len(out_ids),
        "prefill_s": t1 - t0, "write_recall_s": t_recall - t_body,
        "prefill_tok_s": T / (t1 - t0),
        "decode_steps": steps, "decode_s": t2 - t1,
        "decode_tok_s": steps / (t2 - t1) if steps else float("nan"),
        "cache_bytes": cache_bytes, "pool_bytes": state.pool_nbytes(), "orbital_store_bytes": mem.nbytes(),
        "cache_bytes_end": state.nbytes(), "peak_mem_bytes": torch.cuda.max_memory_allocated(),
        "sgf_stats": dict(state.stats), "sgf_entries_layer0": state.n_entries(0),
        "orbital": {"records": len(mem.records), "gate": {k: v for k, v in mem.gate_log.items() if k != "all_scores"},
                    "picks": [{"pos": r.pos, "text": r.text, "surprisal": r.surprisal} for r in picks]},
        "_mem": mem,
    }
    state.set_pool(None)
    del state
    torch.cuda.empty_cache()
    return res
