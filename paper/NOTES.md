# Notes on the paper (read in full, 27 pages)

"Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models",
Curtis Siemens, SemGrav Inc., arXiv 2612.17084 (https://arxiv.org/abs/2612.17084). Patent pending, no code released. Everything below is paraphrased from the PDF; section numbers refer to it.

## Two tiers (§3)
1. **Field** (resident state): per managed attention layer
   `[anchor][gist wells][recalled pool][bridge][window][current token]`, fixed upper size per tier.
2. **Orbital memory + orbital recall**: exact statements (as *text*) written to RAM/disk per user turn,
   selected per prompt and rehydrated as K/V (re-prefilled in a second context from position 0 behind
   [system prompt][preceding text]) into the *recalled pool*, for the current turn only.

**Implication for our step 1:** the paper's needle scores (100 at every length) are field + orbital
recall. The paper says the field "cannot keep every exact detail ... Orbital memory holds those" (§3.3)
and does *not* ablate the field alone on RULER (§10 "No component ablations"). Field-only depth runs
(§7) test coherence/flat memory, not exact recall. A field-only NIAH result is therefore not reported
by the paper and is not expected to match it. Step 1 (this folder) is field-only; orbital memory = step 2.

## Field details that ARE published
- Anchor: leading block, normally the system prompt, exact, never merged/evicted.
- Keys stored pre-RoPE (rotate-half, model's own frequencies); inverse rotation exact. All merging on k_pre.
- Absorption: when bridge holds a batch, absorb it; sinks filtered (punctuation, chat-template markup,
  special tokens). Each other token becomes its own well (exact de-rotated key). No merging until over
  budget -> lossless up to the budget. During long input each chunk's overflow is absorbed before the next chunk.
- Merge: lowest-cost pair; main term = distance between pre-RoPE key centroids. M'=Mi+Mj, kappa', nu', p'
  mass-weighted means.
- Mass bias: additive logit bias that grows with mass (form not given).
- Position frame (§3.2), exact arithmetic:
  - frame [0, A+S]; identity while L <= A+S.
  - anchor 0..A-1; gist band g_far=A .. g_near=A+S-W-B-1; bridge+window contiguous behind query; query pinned at A+S.
  - age a=max(L-p, W+B); D=max(L-p_old-W-B, 1); u=clamp((a-(W+B))/D, 0, 1); x = g_near - u (g_near-g_far).
  - spacing: gap=min(1,(g_near-g_far)/max(n-1,1)); sort; clamp rank i into [g_far+i gap, g_near-(n-1-i) gap];
    one upward pass x_i = max_{j<=i}(x'_j - j gap) + i gap.
  - gist keys re-rotated from pre-RoPE when the frame moves; window/bridge keys moved by composed rotation.
  - E2B: frame 0..1071 at every length (trained range 131072).

## NOT published (we must choose)
Full merge-cost terms/weights (protect actively-read wells, merge heavy wells last, keep topics apart),
mass-bias form, anchor/window/bridge/pool sizes, well budget per head, sink list, maintenance thresholds
(stale-topic coarsening, keep-young rule, releasing wells that monopolize a head), topic codebook,
orbital write gates (one uses model surprisal), recall scoring weights, RAM/disk budgets.

## Maintenance (described only qualitatively)
No recency eviction; wells near current focus protected; stale topics coarsen first; when a merge would
average a long-lived blurred well with a sharp young one, the young one's content is kept; a well
monopolizing a head's attention too long is released; online topic codebook from the model's keys.

## Paper's setup and results (Gemma 4 E2B Q8_0, llama.cpp, RTX 5070 Ti 16 GB)
- Only E2B's 3 global layers are managed (12 sliding-window keep a 512 ring; 20 shared-KV need nothing).
- RULER 13 tasks, 5 samples/task/length, greedy, thinking off, 128-token answers.
  Full KV 90.3/86.8/85.3/82.2/78.2/72.5 (4K..128K); SGF 91.4/83.4/88.3/86.2/85.4/87.1, then
  83.0/84.6/86.3/80.7/82.4 at 256K..4M; streaming at equal memory (4 sinks + ~1K recent) 33.7 -> 10.6.
- Resident state ~18.4-18.7 MB at all lengths (full KV 31 MB at 4K, 810 MB at 128K).
- Speed: SGF ~51-53 tok/s decode, 720-1,000 tok/s prefill vs full KV 131-190 tok/s decode.
- Full KV wins on counting (frequent words); SGF wins on variable tracking.
- Depth runs (field only, orbital off): 8-9M-token conversations with flat memory/speed/failure rate.
- deep4y: 71% (thinking on) / 54% (off) of 424 questions; recall delivered the right value for 333.
  10 correct answers came from the field alone (values 2.4K-240K tokens back).

## How this maps onto our MiniCPM5-2B step-1 implementation
- MiniCPM5-2B: 42 full-attention layers, 2 KV heads, head_dim 128 -> all 42 layers are managed.
- Implemented as published: pre-RoPE storage, bridge batch absorption, sink filtering, mass-weighted
  merges on key distance, additive mass bias, the exact age-map + spacing frame (`frame="paper"`).
- Our choices for unpublished parts: see the README ("Design choices").
- Not implemented (step 2): recalled pool, orbital memory/recall, topic codebook, read-frequency protection.
