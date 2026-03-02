# Orion Sparse Attention Architecture

Orion Sparse Attention is a **causal sparse self-attention** mechanism designed to scale to long sequences by limiting each query token to attend to a fixed-size neighborhood of keys. It combines **strong local modeling** with **structured long-range connectivity**, while keeping attention computation proportional to `T · d` rather than `T²`.

---

## 1) High-level Concept

For a sequence of length `T`, standard attention lets each query attend to **all** keys (`T` keys per query), leading to quadratic cost.

Orion Sparse Attention instead defines, for each query position `q`, a **deterministic neighbor set** of size:

**degree `d = W + E`**

- `W`: local window size (short-range neighbors)
- `E`: expander degree (long-range neighbors)

Each query attends only to these `d` keys, producing complexity closer to `O(T · d)`.

---

## 2) Neighbor Set Design

Each query token at position `q` attends to the union of:

### 2.1 Local Window (Short-range)
A dense local context around the query:

- keys from the most recent `W` positions, ending at `q`
- ensures strong modeling of short dependencies and stable training

This window always respects causality: only positions `≤ q` are included.

### 2.2 Expander Edges (Long-range)
A deterministic set of `E` long-range connections that provide reachability across the sequence:

- computed via a structured rule that produces backward jumps (causal)
- optionally varies per attention head to diversify connectivity patterns

The goal is to provide **non-local paths** that allow information to travel across far distances without dense attention.

### 2.3 Determinism and Reproducibility
Neighbor selection is fully deterministic given:
- sequence length `T`
- head index
- configured `W` and `E`

This makes sparsity patterns reproducible across runs and consistent across batches.

---

## 3) Attention Computation Flow

For each layer/head:

1. **Select neighbors**
   - For every query position `q`, retrieve its neighbor key indices (size `d`).

2. **Gather keys and values**
   - Keys/values are gathered only at those selected positions.
   - This forms compact tensors shaped like “neighbors per query” rather than full `T × T`.

3. **Compute scores**
   - Compute dot-product similarity between each query and its gathered keys.
   - Score tensor size is `[B, H, T, d]` instead of `[B, H, T, T]`.

4. **Apply masking**
   - Invalid neighbors (if any) are masked out.
   - Padding masks and optional full attention masks are applied *on the gathered neighbor set*.
   - Causality is enforced by construction: neighbor indices never include future tokens.

5. **Softmax over neighbors**
   - Softmax is performed only across the `d` neighbors of each query.

6. **Weighted sum**
   - Values at the neighbor positions are aggregated using the attention weights.
   - Output shape matches standard attention: `[B, H, T, Dh]`.

---

## 4) Masking Semantics

Orion Sparse Attention supports masking without reverting to dense attention:

- **Validity masking**: handles missing/invalid neighbor slots safely.
- **Key padding masking**: prevents attending to padded tokens.
- **Full masking (optional)**: supports structured blocking (e.g., segments) by applying the mask to the gathered neighbors.

Key rule: masks are applied **after neighbor selection**, on the compact neighbor dimension `d`.

---

## 5) Metrics Visibility (Attention Health)

Orion Sparse Attention exposes its internal attention distribution at the neighbor level, enabling metrics such as:

- **attention entropy** over the sparse neighbor distribution

This provides a direct signal of whether attention is collapsing onto a small subset of neighbors or maintaining spread.

---

## 6) Complexity Characteristics

Let `d = W + E` and head dimension `Dh`.

- **Compute:** `O(B · H · T · d · Dh)`
- **Memory (intermediates):** proportional to gathered K/V and scores, also `O(B · H · T · d · Dh)`

Compared to dense causal attention:

- dense: `O(B · H · T² · Dh)`
- Orion sparse: `O(B · H · T · d · Dh)` with `d << T`

---

## 7) Behavioral Intuition

- The **window** preserves local coherence and typical language modeling behavior.
- The **expander edges** add long-range shortcuts so distant information can influence a token without requiring dense attention.
- Per-head variation yields multiple sparse “views” of the sequence, improving coverage.

---

## 8) Invariants

Orion Sparse Attention maintains:

- **Causality:** no attention to future tokens
- **Fixed degree per token (target):** each query aims for `d` neighbors (subject to sequence boundary constraints)
- **Determinism:** same configuration produces the same connectivity pattern
- **Drop-in output shape:** output is identical in shape to standard attention outputs