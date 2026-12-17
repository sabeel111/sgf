# Semantic Gravity Fields on MiniCPM5-2B: a research reimplementation

Independent reimplementation, from the paper text only, of **Semantic Gravity Fields (SGF)**
(Curtis Siemens, SemGrav Inc., *Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified
Language Models*, [arXiv:2612.17084](https://arxiv.org/abs/2612.17084); our reading notes are in `paper/NOTES.md`).
Nothing here is the authors' code (they release none), and the parts the paper does not disclose are our own
choices (listed below). Model: `openbmb/MiniCPM5-2B` on an RTX 3050 Laptop (4 GB) with 16 GB RAM.

> **Notice.** This is an unofficial reimplementation for research. It is not affiliated with or endorsed by
> SemGrav Inc. or the paper's author. The paper states that the SGF method is **patent pending**. The MIT license
> below covers this code only and grants no rights under any patent held by others; check the patent situation
> before using the method commercially.

* Step 1: the **field**, `[anchor][gist wells][bridge][window][current]`, on all 42 attention layers.
* Step 2: **orbital memory + orbital recall** with the **recalled pool**, using the paper's long-input path (§3.5).
* Step 3: evaluation and this report.

All numbers below come from `results/REPORT_TABLES.md`, which `make_report.py` builds from the raw per-sample
files in `results/`.

**Write-up:** [`paper/sgf_reimplementation.pdf`](paper/sgf_reimplementation.pdf) (LaTeX source in `paper/`).
Exact settings of every compared arm: `results/variant_configs.json`.

## TL;DR

| 16K-token needle test (40 samples) | accuracy | KV / field memory | peak GPU | prefill tok/s | decode tok/s |
|---|---|---|---|---|---|
| Full KV cache (baseline) | 90.0% | 672 MiB (grows with length) | 2.84 GB | 1080 | 24.5 |
| SGF field only | 0.0% | 44 MiB (fixed, ≤ 54 MiB) | 2.16 GB | 681 | 11.2 |
| **SGF + orbital memory** | **100%** | 45 MiB field + 1.1 MiB pool + 179 KiB store on disk | 2.96 GB* | 643 | 10.0 |

\*The peak includes the full-vocabulary logits computed during prefill for the surprisal write gate. That memory is scratch space, not cache.

* **The field alone does not recall exact needles once they leave the exact window.** This matches the paper: the field
  "cannot keep every exact detail ... orbital memory holds those" (§3.3). The paper never evaluates the field
  alone on RULER (§10).
* **Field plus orbital memory recalls needles at 4K, 8K and 16K with a fixed resident state.** It scores 119/120 on the main set
  and **39/40 on fresh held-out seeds** (full KV: 112/120 and 35/40). Full KV drops KV-pair answers at 16K.
* **On long natural text the field alone is not yet better than a streaming cache of equal memory beyond 4K**
  (perplexity, KL; see below). This is the clearest gap between our field and the paper's, and the place to improve.
* Speed is about half of full KV. The cause is Python orchestration of 42 layers per token; the paper also reports SGF is slower (51 vs 131–190 tok/s).

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch transformers accelerate bitsandbytes huggingface_hub safetensors pandas pyarrow tabulate
uvx --from huggingface_hub hf download openbmb/MiniCPM5-2B --local-dir models/MiniCPM5-2B
uvx --from huggingface_hub hf download Salesforce/wikitext wikitext-103-raw-v1/test-00000-of-00001.parquet --repo-type dataset --local-dir data/wt
mv data/wt/wikitext-103-raw-v1/test-00000-of-00001.parquet data/wikitext103_test.parquet
```
Versions used: torch 2.15.0+cu132, transformers 5.27.1, bitsandbytes 0.51.0, Python 3.12.

* **Weights:** bitsandbytes **4-bit NF4** (double quant, bf16 compute). The model is loaded **once** and both arms run
  on the same weights. The weights take 2.0 GB of GPU memory; the untied embeddings and `lm_head` stay bf16. 4-bit as requested; 8-bit was not measured.
* **Hub kernels disabled** (`use_kernels=False`). transformers 5.27 otherwise downloads a fused rotary kernel that only
  the stock path uses, which would make the sanity comparison unfair.
* Both arms use chunked prefill (512 tokens) and `logits_to_keep=1`, with greedy decoding and thinking off (`enable_thinking=False`).

| file | what |
|---|---|
| `sgf.py` | the field: per-layer state, absorption, Ward merges, paper position frame, recalled pool, attention patch |
| `orbital.py` | orbital memory: statement units, surprisal write gate, rarity-ranked recall, rehydration |
| `runner.py` | model loading; generation for baseline / SGF / SGF+orbital, with measurements |
| `sanity.py` | no-merge SGF vs stock full-KV equivalence test |
| `niah.py` | needle-in-a-haystack (magic number and key-value), resumable JSONL |
| `field_eval.py` | field-only language-modelling quality vs full KV and equal-memory streaming |
| `ablate.sh`, `run_all.sh`, `run_step2.sh` | the exact runs behind the tables |
| `make_report.py` → `results/REPORT_TABLES.md` | all tables |

Run order: `python sanity.py`, then `python niah.py --n 20 --tag niah --methods baseline` (baseline arm), then `./run_all.sh`
(SGF arm plus ablations), then `./run_step2.sh`, then
`python niah.py --n 10 --lengths 8192,16384 --methods baseline,sgf,sgf_orbital --seed_offset 1000 --tag heldout`,
then `python make_report.py`. Baseline needle rows come from the first run (`results/niah_v1_linearframe.jsonl`); the stock path does not touch SGF code.

## Implementation

The stock `LlamaAttention.forward` of every layer is wrapped (MiniCPM5-2B is a Llama architecture: 42 layers, all full
attention, 2 KV heads, head_dim 128, rope_theta 5e6). With no SGF cache active, the stock forward and `DynamicCache`
run unchanged; that is the baseline. With SGF active, the wrapper computes q/k/v, passes the **pre-RoPE** keys to `SGFCache.attend`, and
`o_proj` runs on the result. Attention is one SDPA call over
`[anchor | wells | pool | bridge+window | current]`. Every stored key is rotated at read time to its frame position,
`log(mass)` is added as a float mask on the wells, and the layer is causal within the current chunk.

### What follows the paper exactly

* **Layout and roles** (§3.1). The anchor is the first tokens, exact and never merged. The window holds recent tokens exact. The bridge holds tokens that
  just left the window; they are still attended to and are absorbed as a batch when the bridge is full. During prefill, each chunk's overflow is absorbed before the
  next chunk.
* **Keys stored pre-RoPE** (rotate-half, the model's own `inv_freq`), merged pre-RoPE and rotated at every read.
* **Absorption.** Sinks are filtered and every other token becomes its own well (mass 1). Nothing merges until the layer is over budget, so the field is
  **lossless up to its budget**.
* **Merge update** M' = Mi+Mj; key, value and position are mass-weighted means.
* **Position frame** (§3.2), exact arithmetic (`SGFCache._paper_frame`). The map is the identity while L ≤ A+S. Otherwise:
  - the anchor sits at 0..A-1;
  - the gist band runs g_far=A..g_near=A+S-W-B-1, with age a=max(L-p, W+B), D=max(L-p_old-W-B, 1), u=clamp((a-(W+B))/D, 0, 1) and x=g_near-u(g_near-g_far);
  - min-gap spacing: sort, clamp rank i into [g_far+i·gap, g_near-(n-1-i)·gap], then one upward cummax pass;
  - bridge and window sit contiguously behind the query, which is **pinned at A+S**;
  - window and bridge keys are re-rotated from pre-RoPE, which is equivalent to the paper's composed rotation.

  Unit-tested: the band is respected, the gap is ≥ 1 and age order is preserved.
* **Orbital memory** (§3.3–3.5, single long input).
  - The prompt is split into body (document) and tail (question).
  - The body is fed in chunks while the **model's own surprisal** of every token is recorded.
  - The body is split into statement units, and units that pass the gate are stored as **text** with true position and the preceding span.
  - Recall runs **on the tail before it is fed**. Candidates share content words with the prompt and are ranked by **word rarity in the store**.
  - **Rehydration:** a second context on the same weights re-prefills `[anchor][preceding span][record]` from position 0, and only the record's K/V are kept.
  - Those K/V go into the **recalled pool, placed in the frame just behind bridge+window**, for this turn only. **Nothing is added to the prompt.**
  - A record still in the exact window is not recalled.

### Our choices for what the paper does not publish

| item | our choice | why |
|---|---|---|
| anchor A | 32 tokens | no system prompt in this test; covers BOS, chat markup and the instruction line |
| window W / bridge B | 512 / 256 | the window matches E2B's 512 sliding ring; the bridge amortizes merge cost (absorb 256 at a time) |
| well budget | 512 per KV head per layer | 1312 entries max with anchor+bridge+window: about 54 MiB at every length (paper: ~19 MB on E2B's 3 global layers) |
| gist band | 512 positions; frame A+S = 1312 (decode), +511 while prefilling a 512 chunk, +256 with the pool | all inside the trained 131,072 range |
| merge cost | Ward: m_i m_j/(m_i+m_j) · ‖k_i−k_j‖² on pre-RoPE keys, per KV head | main term is key distance (paper). Ward is our stand-in for a mass-aware cost: it only penalizes merging **two** heavy wells, and a heavy well still absorbs nearby singletons almost freely (cost ≈ d² vs 0.5·d² for two singletons). So the paper's "merge heavy wells last / no runaway centroid" protection is **not** implemented. Merges run in batches: disjoint mutual-nearest-neighbour pairs, cheapest first, until back under budget. This is an approximation of greedy closest-pair merging, done for speed |
| mass bias | + log(M) on the well's logit | a well of mass M acts like M identical tokens |
| sink list | special/added tokens plus every vocab token that decodes to whitespace-only or punctuation-only (2,774 of 130,560) | paper: punctuation, chat-template markup, special tokens |
| skipped sinks | dropped when they leave the bridge | the paper "filters them out" |
| statement units | sentence ends / newlines, cut at 64 tokens, min 4 | |
| write gate | mean token surprisal in the top 75% of the document's units (so most sentences are stored) | loosely calibrated to the paper's store size (~10 B per input token: 0.04 MB @4K ... 0.4 MB @32K). Ours: 43 / 88 / 179 KiB at 4K/8K/16K, about half of it the 64-token preceding span stored as token ids |
| recall score | Σ IDF over the store of shared content words (generic English stop list); keep ≥ 50% of the best score; top 4; ≤ 256 pool tokens | "rarity of those words in the store". Model-attention, link, time and update-history terms are not implemented |
| preceding span | 64 tokens | |
| not implemented | read-frequency protection, topic codebook, stale-topic coarsening, well release, multi-turn pool clearing, disk paging | thresholds not given. A "keep the young well's content" rule is implemented (`keep_young_ratio`) and ablated |

## Results

### 1. Sanity check: no merges means SGF equals full KV
3,000 wikitext tokens, teacher forced, 512-token chunks, compared with the stock model (`results/sanity.json`):

| comparison | top-1 agreement | max abs Δlogit | mean abs Δlogit |
|---|---|---|---|
| SGF, everything in the window (identity frame) | 98.40% | 0.594 | 0.043 |
| SGF, tokens absorbed as 2,712 unmerged wells (113,904 absorptions, no merges) | 98.40% | 0.594 | 0.043 |
| *noise floor:* stock eager vs stock SDPA attention | 98.47% | 0.581 | 0.047 |
| stock vs stock (determinism) | 100% | 0 | 0 |
| informational: unmerged wells with sinks dropped | 95.0% | 10.9 | 0.211 |
| informational: default compressed SGF | 95.9% | 10.3 | 0.145 |

No-merge SGF matches the stock model **within kernel noise**: the same deviation as switching the stock model from SDPA to
eager attention. The wells path gives statistics identical to the reported precision as keeping the tokens exact. Dropping sinks is lossy, and at 3K
tokens it costs more agreement than all of the merging.

### 2. Needle-in-a-haystack (main set)
Haystack: wikitext-103 test text. Needles: "The special magic number is NNNNNNN." or 4 key-value pairs
("The value for the key 'word-word' is 'XXXXXX'.") with one queried. Depth runs evenly from 0.05 to 0.95 over 20 samples per task
per length; exact-string scoring; 16 new tokens.

| length | method | magic | kv | all | KV/field MiB | peak GPU MiB | prefill tok/s | decode tok/s |
|---|---|---|---|---|---|---|---|---|
| 4K | full KV | 0.95 | 1.00 | 0.975 | 168 | 2221 | 1789 | 24.5 |
| 4K | SGF field | 0.20 | 0.10 | 0.15 | 44 | 2159 | 975 | 11.2 |
| 4K | SGF + orbital | **1.00** | 0.95 | **0.975** | 45 (+1.7 pool) | 2955 | 878 | 10.1 |
| 8K | full KV | 0.95 | 0.90 | 0.925 | 336 | 2422 | 1466 | 24.5 |
| 8K | SGF field | 0.05 | 0.05 | 0.05 | 44 | 2159 | 797 | 11.2 |
| 8K | SGF + orbital | **1.00** | **1.00** | **1.00** | 45 (+1.5 pool) | 2955 | 757 | 10.3 |
| 16K | full KV | 1.00 | 0.80 | 0.90 | 672 | 2837 | 1080 | 24.5 |
| 16K | SGF field | 0.00 | 0.00 | 0.00 | 44 | 2160 | 681 | 11.2 |
| 16K | SGF + orbital | **1.00** | **1.00** | **1.00** | 45 (+1.1 pool) | 2955 | 643 | 10.0 |

Plain SGF succeeds only when the needle is in the last ~10–20% of the prompt, inside window or bridge (depth ≥ 0.81 at 4K, 0.95 at 8K).
**Why SGF+orbital can score above full KV:** lexical recall with the 50% relative cut usually keeps only the queried record
(~1.1 picks per question). That drops the three distractor KV pairs and places the needle right behind the question. Retrieval
and placement are doing the work, which is also why full KV, with all distractors in view, loses some KV answers at 16K. Note that
the 75% write gate stores most sentences; selectivity comes from recall, not from the gate.
Orbital diagnostics: the needle passed the write gate in 95% / 100% / 100% of samples, it was recalled in 87.5% / 95% / 100% (the rest
sat inside the exact window), and about 1.1 records were recalled per question. The write and recall step costs about 0.16 s per sample.

**Held-out check** (fresh seeds: new haystack offsets, needles and keys; configuration frozen beforehand; 10 per task per length):

| length | full KV | SGF field | SGF + orbital |
|---|---|---|---|
| 8K | 16/20 (magic 0.9, kv 0.7) | 2/20 | **20/20** |
| 16K | 19/20 (magic 1.0, kv 0.9) | 0/20 | **19/20** (one magic needle failed the write gate) |

The held-out run reproduces the main result, so v2b's gains are not an artifact of tuning on the main samples.

### 3. Ablations: what matters in the field (4K/8K, 10 per task per length, field only)

| variant | 4K | 8K | field MiB |
|---|---|---|---|
| default (512 wells, paper frame) | 2/20 | 2/20 | 43.8 |
| keep sinks (no skipping) | 2/20 | 2/20 | 43.8 |
| no mass bias | 2/20 | 2/20 | 43.8 |
| keep-young rule (mass ratio ≥ 8) | 2/20 | 2/20 | 43.8 |
| v1 linear position frame | 2/20 | 2/20 | 43.8 |
| no wells (anchor + window only) | 2/20 | 2/20 | 22.5 |
| **2048 wells** | **18/20** | **6/20** | 107.8 |

This test is at its floor for every variant except the well budget. The 2/20 successes are needles still inside the window, so it
**cannot distinguish** sink skipping, mass bias, keep-young or the position frame. Only the well budget moved it. With 512 wells
the wells add nothing to exact recall: the same score as no wells at all. With 2048 wells a 4K prompt
needs only ~650 merges, and the needle survives (Ward merges redundant content first). At 8K (~5,000 merges) it is lost again.
The field is lossless up to its budget and then degrades for exact strings. That is why the paper needs orbital memory.
The field-quality test (section 4) is the one that can tell field variants apart.

### 4. Field quality on long natural text (field only, no orbital)
Perplexity on the last 1,024 tokens of 5 wikitext windows per length. "Streaming" is the paper's equal-memory arm:
anchor 32 + 1,280 recent tokens, the same 1,312 maximum entries as SGF.

| length | full KV ppl | SGF ppl | streaming ppl | SGF top-1 vs full | streaming top-1 | SGF KL | streaming KL |
|---|---|---|---|---|---|---|---|
| 4K | 17.02 | **18.89** | 19.10 | **85.1%** | 82.8% | **0.111** | 0.154 |
| 8K | 16.63 | 19.40 | **18.03** | 80.5% | **80.8%** | 0.231 | **0.218** |
| 16K | 12.58 | 14.56 | **13.63** | 81.7% | **83.0%** | 0.192 | **0.158** |

SGF beats equal-memory streaming at 4K but not at 8K/16K: past ~4× compression, our wells add slightly more noise than
signal. (Concatenated wikitext crosses article boundaries, which weakens long-range dependence; 5 windows is a small sample.)

### 5. Iteration log for orbital memory (honest record)
* **v2a** (first attempt): gate kept the top 15% of units by surprisal; recall had no relative cut; the chat markup of the tail leaked
  into the query words. Result: **47.5% / 70% / 60%** at 4K / 8K / 16K. Two failure modes:
  1. Random-digit needles have low *mean* surprisal (~2.3 nats per digit, against wikitext's rare names), so they failed a 15% gate.
  2. Common words ("value", "key") pulled all four KV pairs into the pool, and the model then copied the record nearest the query.
* **v2b** (reported): the gate calibrated to the paper's published store size (top 75%); recall keeps records scoring ≥ 50% of the best;
  markup stripped from the query; anchor records excluded. Result: **97.5% / 100% / 100%**.
* v2b was tuned after looking at v2a's failures **on the same samples**. The held-out run above uses fresh seeds to check this.

### Memory and speed summary
* **Field:** ≤ 1,312 entries × 43,008 B (42 layers × 2 KV heads × 128 × 2 B × K,V) ≈ **54 MiB at any length**; 44–45 MiB measured.
  Full KV costs 42 KiB per token: 168 / 336 / 672 MiB at 4K / 8K / 16K, about 5.25 GiB at 128K.
* **Pool:** ≤ 256 entries (≤ 10.5 MiB); 1.1–1.7 MiB measured. **Orbital store:** 43 / 88 / 179 KiB, kept outside the resident state, as in the paper.
* **Speed:** SGF prefills at 640–980 tok/s against 1,080–1,790 for full KV, and decodes at about 10–11 tok/s against 24.5. All 42 layers re-rotate and
  attend over about 1.3K entries in Python per token. The full-KV gap shrinks with length; SGF's per-token cost does not grow.

## Limitations and threats to validity
* **The needle test suits our recall.** The question shares rare words with the needle (magic / key names), so IDF recall
  works well. Tasks without lexical overlap, such as variable tracking, aggregation or paraphrased questions, would need the paper's
  undisclosed recall terms (model attention to candidates, record links). RULER has not been run yet.
* **Single turn only.** The multi-turn behaviour (pool cleared each turn, follow-up detection, record updates, disk paging) is not exercised.
* **Small samples:** 40 per length (main), 20 per length (held-out), 5 windows (field quality).
* **The reported config came from a second iteration on the same samples.** The held-out check (39/40) mitigates this, but it is the same task family.
* **Peak GPU memory is higher for SGF+orbital** (2.96 GB) because of the surprisal logits. Computing log-softmax in slices would remove most of it.
* The field-only gap to streaming beyond 4K suggests our merge rules lack the paper's undisclosed protections.

## Newer small MiniCPM text model?
Checked the `openbmb` Hugging Face org on 2026-12-16. The newest text model is **MiniCPM5-15B-A2.5B** (MoE, 15B total,
2.5B active, 2026-11-18), with GGUF, GPTQ, MLX and similar variants. It is not a small dense model and would not fit 4 GB as fp16 weights. MiniCPM-V-4.7-1B (2026-10) is
vision-language. **No newer small dense text model than MiniCPM5-2B (2026-09) exists**, so MiniCPM5-2B was used as asked.

## Ideas for improvement (for discussion)
1. **Done: is the mass bias making heavy wells grab attention? No.** (`results/field_eval_massbias_8k*`,
   `results/field_eval_wells_on_stream*`, 5 texts per length.) Wells receive ~10% of attention probability at 8K, *less* than
   the 14% the same old tokens get under full attention, and the top well gets about as much as the top old token. Turning the
   bias off or halving it changes perplexity by under 0.4 (not consistently in one direction) and worsens KL to full KV.
   Adding the 512 wells *on top of* equal-memory streaming lowers KL to full KV (8K 0.218→0.166, 16K 0.158→0.147) and raises
   top-1 agreement, but not perplexity (8K 18.03→18.09, 16K 13.63→13.91). So the wells do carry information, but less than the
   exact recent tokens they displace at equal memory.
1b. **Done: variance (Jensen) correction for merged wells** (not in the SGF paper; derived independently in this
   work. The same second-order formula, log n + q·k̄/√d + qᵀΣq/(2d), also appears as Proposition 2 in Rai, *What Learned
   KV-Cache Compensation Actually Repairs*, arXiv 2612.11620, and MomentKV, arXiv 2606.01563, derives the related
   covariance gap. Rai reports it is accurate only when the summarized scores vary little, and harmful for a single
   summary of thousands of evicted tokens. Here it is applied per well, to small clusters formed by Ward merges, where
   the unit test below shows the scalar form is nearly unbiased; `var_corr` in `sgf.py`, `var_unittest.py`,
   `results/var_unittest*`, `results/field_eval_varcorr*`). A well scores with its mean key, but
   exp(s·q·mean k) < mean exp(s·q·k) (Jensen's inequality), so log(mass) alone under-weights every merged well. Each well
   also stores the centered sum of squares of its members' pre-RoPE keys (merged exactly, Chan/Ward update), and its
   logit gets +½·s²·qᵀΣq. "scalar" stores one number per well (per-dimension variance S/(D·m), ~0 extra memory); "pair"
   stores one isotropic variance per RoPE pair (d, d+64), which is rotation-invariant (+25% well memory).
   * Unit test on real keys/queries (8K text, 5 layers, 512 wells from SGF's own merges, exact member logsumexp as truth):
     tracked statistics match recomputation (relative error 6e-8). The wells' total attention mass is underestimated by
     −0.29 nats with log(mass) alone (≈ 75% of the true attention, matching the 10% vs 14% share seen in `field_eval`);
     scalar correction −0.003 (mean |error| 0.32 → 0.17); per-pair overshoots (+0.15), half per-pair −0.07.
   * End to end (5 texts per length): wells' attention share 0.103 → 0.121 at 8K (target 0.144), KL to full KV
     0.231 → 0.219 (scalar) / 0.214 (half pair) at 8K and 0.192 → 0.183 / 0.180 at 16K, lower in 8–9 of 10 texts; with
     wells on top of streaming, KL 0.166 → 0.152 (8K), lower in 10 of 10. Perplexity unchanged within noise (±0.2), so
     SGF at equal memory still trails streaming on perplexity (19.4 vs 18.0 at 8K).
1c. **Done: hybrid layer allocation** (`layer_cfg` in `sgf.py`, `results/field_eval_hybrid*`). At equal memory (43.8 MiB),
   wells only on the 8 layers that put the most attention on old tokens (0, 1, 4, 11, 13, 15, 19, 28; 1600 wells each,
   other layers a 768+256 recent window) beat SGF on all layers on perplexity (8K 19.46 → 18.70, 16K 14.73 → 14.07) and
   KL (0.219 → 0.211, 0.183 → 0.164); the same budget on the 8 *least* far-looking layers gives no gain over no wells.
   Perplexity still trails streaming (18.03 / 13.63) and tracks the size of the exact recent window. But see 1d: the
   hybrid loses the long-range gist.
1d. **Done: field-only gist test** (`gist_test.py`, `results/gist*`; orbital memory off). A document built from WikiText
   article bodies (titles and headings removed) contains one ~1200-token target article segment that ends 3.8K–6.6K
   (8K) or 8.0K–14.4K (16K) tokens before the question: "which subject is discussed: A–D" (target title vs 3 absent
   articles), scored by the letter probabilities. 30 samples per length.

   | | 8K acc | 16K acc |
   |---|---|---|
   | no document (prior) | 23% | 37% |
   | full KV | 100% | 100% |
   | streaming, equal memory | 23% | 30% |
   | SGF (paper form) | 90% | 60% |
   | **SGF + variance correction (scalar)** | **93%** | **87%** |
   | hybrid (8 layers, best perplexity) | 37% | 33% |

   The field keeps long-range gist that streaming loses entirely, and perplexity hides it (the hybrid has the best
   perplexity but loses the gist). At 16K the variance correction is decisive: 9 samples flip to correct, 1 to wrong
   (exact McNemar p ≈ 0.02). Layers were chosen and the test was designed by us; small samples.
   **Caveat (checked afterwards): the test is largely lexical.** In 59 of 60 samples every word of the correct title
   appears verbatim in the target segment (WikiText bodies name their subject), so it measures whether the cache still
   remembers that a name occurred far back rather than topic-level understanding. That is still lost entirely by
   streaming, but it favours methods that keep exact tokens (H2O) and should not be read as evidence of semantic gist.
1e. **Done: eviction baselines, sinks, and merge + protect combinations** (`results/field_eval_*`, `results/gist*`).
   All at equal memory (43.6–44.2 MiB measured), field only. Baselines: H2O (accumulated attention), TOVA (current-query
   attention), StreamingLLM (4 sinks + window), all keeping original positions.

   | | 8K ppl / KL | 16K ppl / KL | gist 8K | gist 16K |
   |---|---|---|---|---|
   | full KV | 16.63 / 0 | 12.58 / 0 | 100% | 100% |
   | H2O | 18.10 / 0.184 | 13.53 / 0.130 | 90% | 93% |
   | TOVA | 17.80 / 0.161 | 13.28 / 0.129 | 30% | 30% |
   | StreamingLLM (4 sinks) | 18.33 / 0.250 | 13.67 / 0.178 | 20% | 23% |
   | SGF + var, paper form (sinks dropped, paper frame) | 19.46 / 0.219 | 14.73 / 0.183 | 93% | 87% |
   | **SGF + var, sinks kept, true positions** | 18.40 / 0.165 | 13.87 / 0.117 | 97% | 83% |
   | same + paper position frame | 18.66 / 0.178 | 14.12 / 0.143 | 100% | 93% |
   | same + 128 top-attention tokens kept exact | 18.47 / 0.162 | 13.87 / 0.113 | 93% | 97% |
   | same + 256 kept exact | 18.66 / 0.170 | 13.98 / 0.119 | 97% | 93% |
   | same + attention-weighted merge cost | 18.46 / 0.168 | 14.01 / 0.125 | 97% | 83% |

   - **Discarding sinks (our reading of the paper's "filtered out") caused most of the gap to the eviction baselines**
     (sinks alone recover ~70–75% of the KL gap to TOVA). In a single-text 4K diagnostic, keeping sinks and true positions brings SGF + var to
     ppl 21.57 / KL 0.046, level with H2O (21.51 / 0.045). With sinks kept, SGF has the lowest KL of all arms at 16K
     (0.117, or 0.113 with protection) and is level with TOVA at 8K (0.165 vs 0.161); TOVA has the lowest perplexity.
   - TOVA has good perplexity but loses the far-back content (gist 30%), the same pattern as the hybrid in 1c.
   - Protecting high-attention tokens from merging (as D2O, EMS and KeepKV do) and the paper position frame do not
     change perplexity meaningfully. Their gist differences against the plain variant are within noise at n = 30
     (best: 4 vs 0 flips at 16K, exact McNemar p = 0.125).
   - Configuration carried forward: SGF + var with sinks kept and true positions, with and without 128 protected tokens.
     Results above were obtained on dev data and must be confirmed on the frozen test splits.
2. **Field protections the paper names but does not specify:** release wells that monopolize a head's attention; cap
   the mass bias, e.g. log(1+M) or a temperature; protect wells the model is actively reading. Target: beat equal-memory streaming at 8K and 16K.
3. **Value-aware merge cost:** add ‖v_i−v_j‖² so tokens with similar keys but different content (digits, names) stay apart.
4. **Keep sinks in one pooled "sink well"** per head instead of dropping them (dropping was the largest sanity-check loss).
5. **Recall without word overlap:** score candidates by the model's own attention from the prompt to the record, as the paper does.
6. **Run RULER (13 tasks) and multi-turn tests,** and move the per-token loop onto the GPU (CUDA graphs) to close the speed gap.

## Citation

This work reimplements:

```bibtex
@misc{siemens2026sgf,
  title         = {Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models},
  author        = {Siemens, Curtis},
  year          = {2026},
  eprint        = {2612.17084},
  archivePrefix = {arXiv},
  note          = {SemGrav Inc.}
}
```

## License

Code in this repository: MIT (see `LICENSE`). The paper is the author's work and is not included; read it on arXiv.
Model weights (MiniCPM5-2B) and data (WikiText-103) are downloaded separately under their own licenses.

