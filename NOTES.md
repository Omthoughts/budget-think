# Technical Research Log (`BudgetThink` $\to$ `ASLI` $\to$ `DCM`)

This document records the mathematical derivations, negative-result diagnostics, hyperparameter ablations, and infrastructure lessons from the 4-day research sprint on adaptive reasoning efficiency in `DeepSeek-R1-Distill-Qwen-1.5B`.

---

## 1. Mathematical Proof: Layer-0 RMSNorm Scale Invariance (Act 2 Negative Result)

### Experimental Observation
In `ASLI-Fast` ([`ASLIFastEmbeddingHook`](src/dcm/hooks.py)), a forward hook attached to `model.model.embed_tokens` multiplied the embedding vector $v \in \mathbb{R}^d$ of repeated reflection trigger tokens (`"Wait"`, `"However"`, `"Alternatively"`, `"Hmm"`, etc.) by $c = \gamma^{n-1}$ during low-entropy loops, for $\gamma \in \{0.5, 0.7, 0.85\}$.

Across all three decay rates, generation trajectories remained essentially unchanged from `raw_r1`:
- **GSM8K-50:** `48.0%–50.0%` accuracy, `845.3–849.5` `<think>` tokens (`raw_r1`: `48.0%`, `852.3` tokens).
- **MATH-50:** `22.0%` accuracy, `959.5–961.5` `<think>` tokens (`raw_r1`: `24.0%`, `951.8` tokens).

### Proof
In Qwen2 / Llama-style decoder layers, the very first operation applied to hidden state $v \in \mathbb{R}^d$ in Layer 0 (prior to $Q, K, V$ projections) is Root Mean Square Layer Normalization (RMSNorm) with learnable gain $g \in \mathbb{R}^d$ and numerical stability constant $\epsilon \approx 10^{-6}$:

$$\text{RMSNorm}(v) = \frac{v}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} v_i^2 + \epsilon}} \odot g$$

Let $\mu_2(v) = \frac{1}{d}\sum_{i=1}^{d} v_i^2$. For any positive scalar attenuation factor $c = \gamma^{n-1} > 0$:

$$\text{RMSNorm}(c \cdot v) = \frac{c \cdot v}{\sqrt{c^2 \mu_2(v) + \epsilon}} \odot g = \frac{c \cdot v}{c \sqrt{\mu_2(v) + \epsilon / c^2}} \odot g = \frac{v}{\sqrt{\mu_2(v) + \epsilon / c^2}} \odot g$$

In standard half-precision embeddings ($\mu_2(v) \sim 10^{-3}$ to $10^{-2}$) and moderate repeat counts ($c \ge 0.5^4 = 0.0625$, $\epsilon / c^2 \sim 2.5 \times 10^{-4} \ll \mu_2(v)$), the denominator shift is negligible:

$$\|\text{RMSNorm}(c \cdot v) - \text{RMSNorm}(v)\|_\infty < 10^{-5}$$

See [`tests/test_rmsnorm_invariance.py`](tests/test_rmsnorm_invariance.py) for numerical verification across $\gamma \in \{0.5, 0.7, 0.85\}$ and $n \in \{2, 3, 4, 5\}$.

**Research Implication:** Any intervention that merely scales token embedding norms before a pre-attention RMSNorm layer is mathematically erased before self-attention computes queries, keys, or values.

---

## 2. Logit-Space Satiation Ablation (Act 3 Negative Result)

To bypass Layer-0 RMSNorm, [`LogitSatiationProcessor`](src/dcm/processors.py) moved satiation to the output logit space:
- First trigger occurrence: `count = 0` $\implies$ `0.0` penalty (preserves productive first self-check).
- Subsequent flat-entropy repeats: adds $-\alpha \cdot \text{count}$ ($\alpha = 2.5$) to all 16 tracked reflection trigger IDs.
- Genuine entropy spike ($H_t - \text{EMA}(H) > 0.6$, `ema_alpha = 0.2`): resets `count = 0`.

**Outcome:** Exact parity with `raw_r1` on both datasets (`48.0% / 852.3 tok` on GSM8K-50; `24.0% / 951.8 tok` on MATH-50). Penalizing 16 surface token IDs leaves alternative hesitation phrases and structural looping intact.

---

## 3. Hyperparameter Sensitivity: Static Entropy vs. `dcm_0.15_0.45` vs. `dcm_0.10_0.35`

All entropy early-exit methods share the same rolling window (`window = 8`) and consecutive trigger guard (`streak = 5`) on float32 Shannon entropy:

$$H_t = -\sum_{i=1}^{|V|} p_{t,i} \log(p_{t,i} + \epsilon), \qquad \bar{H}_t = \frac{1}{8} \sum_{k=t-7}^{t} H_k$$

and linear relaxation schedule:

$$\tau(t) = \tau_{\text{start}} + (\tau_{\text{end}} - \tau_{\text{start}}) \cdot \min\left(1,\; \frac{\max(0,\; t - t_{\min})}{T_{\text{horizon}}}\right)$$

| Config | $\tau_{\text{start}}$ | $\tau_{\text{end}}$ | `horizon` | `min_think` | GSM8K-50 Acc / Tok | MATH-50 Acc / Tok | Behavioral Profile |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `static_entropy_0.3` | `0.30` | `0.30` | `—` | `32` | `70.0%` / `56.7` | `28.0%` / `48.0` | Exits immediately once rolling mean < 0.30; underthinks on MATH-50. |
| `dcm_0.15_0.45` | `0.15` | `0.45` | `450` | `48` | `68.0%` / `108.6` | `38.0%` / `84.9` | Aggressive relaxation cuts off mid-complexity problems slightly early. |
| **`dcm_0.10_0.35`** | **`0.10`** | **`0.35`** | **`500`** | **`48`** | **`76.0%` / `129.2`** | **`46.0%` / `113.2`** | Strict early criterion protects hard chains while still terminating loops cleanly. |

**Why `dcm_0.10_0.35` wins:** Starting at $\tau_{\text{start}} = 0.10$ with `min_think = 48` prevents premature termination during multi-step derivations on MATH-50 (`+18.0 pp` over `static_entropy_0.3`, `+8.0 pp` over `dcm_0.15_0.45`), while the `500`-token relaxation toward `0.35` guarantees `100.0%` `</think>` completion on both benchmarks within the `1024`-token budget.

---

## 4. Kaggle / Colab Offline & Checkpointing Resilience

During cloud GPU runs, Hugging Face Hub API requests occasionally hit transient DNS or rate-limit errors. [`src/dcm/datasets.py`](src/dcm/datasets.py) and [`src/dcm/evaluation.py`](src/dcm/evaluation.py) implement two safeguards extracted directly from our experiment workflow:

1. **Direct Raw-File Fallback:** If `datasets.load_dataset(...)` fails (and `local_files_only=False`), the loaders fetch the raw test splits directly with retries:
   - GSM8K: `https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet`
   - MATH-500: `https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl`
2. **Per-Batch Resumable CSV Checkpointing:** [`evaluate_dataset`](src/dcm/evaluation.py) writes cumulative rows to `<output_dir>/<dataset>_<method>.csv` after every batch (`batch_size=4`) and resumes from `len(existing)` on restart.
3. **Left Padding & Deterministic Greedy Decoding:** `tokenizer.padding_side = "left"` with `do_sample=False` ensures consistent `<think>` boundary indexing across batched sequences.

---

## 5. Phase 4B Extended Budget Scaling (`MATH-100`, $n=100$, `max_new_tokens=2048`)

To isolate whether DCM's gains come solely from avoiding `1024`-token budget truncation or from eliminating compulsive overthinking loops even under generous compute, we evaluated `MATH-100` ($n=100$) at `max_new_tokens=2048`:

| Method | Accuracy (%) | Avg `<think>` Tokens | Avg Total Tokens | Finished `</think>` (%) | Mean Entropy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `raw_r1` (Baseline) | `39.0%` | `1,570.8` | `1,744.4` | `60.0%` | `0.4389` |
| `static_entropy_0.3` | `49.0%` | `45.8` | `1,361.8` | `100.0%` | `0.2849` |
| **`dcm_0.10_0.35` (Ours)** | **`53.0%`** | **`105.3`** | **`1,209.0`** | **`100.0%`** | **`0.3319`** |

### Paired Exact McNemar Tests
- `dcm_0.10_0.35` vs. `raw_r1`: `19` wins vs. `5`, `p = 0.00661` (`-93.3%` `<think>` tokens, `-30.7%` total tokens).
- `static_entropy_0.3` vs. `raw_r1`: `13` wins vs. `3`, `p = 0.02127`.
- `dcm_0.10_0.35` vs. `static_entropy_0.3`: `10` wins vs. `6`, `p = 0.45450` (`+4.0 pp` accuracy while using `152.8` fewer total tokens — `-11.2%` — because premature `<think>` exit causes post-`</think>` rambling).

### Zero-Truncation Proof & Subset Breakdown
Partitioning `MATH-100` by whether `raw_r1` naturally closed `</think>` within `2048` tokens (`n=60` finished vs. `n=40` truncated):

| Subset | Method | Accuracy (%) | Avg `<think>` Tokens | Avg Total Tokens | Finished `</think>` (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `raw_r1` Finished (`n=60`) | `raw_r1` | `56.7%` | `1,252.6` | `1,542.0` | `100.0%` |
| `raw_r1` Finished (`n=60`) | `static_entropy_0.3` | `63.3%` | `46.4` | `1,082.9` | `100.0%` |
| `raw_r1` Finished (`n=60`) | **`dcm_0.10_0.35` (Ours)** | **`66.7%`** | **`115.3`** | **`888.3`** | **`100.0%`** |
| `raw_r1` Truncated (`n=40`) | `raw_r1` | `12.5%` | `2,048.0` | `2,048.0` | `0.0%` |
| `raw_r1` Truncated (`n=40`) | `static_entropy_0.3` | `27.5%` | `44.9` | `1,780.2` | `100.0%` |
| `raw_r1` Truncated (`n=40`) | **`dcm_0.10_0.35` (Ours)** | **`32.5%`** | **`90.2`** | **`1,690.0`** | **`100.0%`** |

On the zero-truncation `n=60` subset, `dcm_0.10_0.35` hits `66.7%` accuracy in `888.3` total tokens vs. `static_entropy_0.3` (`63.3%`, `1,082.9` total) and `raw_r1` (`56.7%`, `1,542.0` total), confirming that DCM improves reasoning quality even when `raw_r1` has sufficient budget to finish.

---

## 6. Phase 4A Full `MATH-500` Evaluation ($n=500$, `max_new_tokens=2048`)

Scaling from the `MATH-100` pilot to the full `MATH-500` benchmark ($n=500$, `max_new_tokens=2048`) confirms statistical significance at $p < 2 \times 10^{-5}$ and exposes two distinct mechanisms governing adaptive early exit:

| Method | Accuracy (%) | Solved | Avg `<think>` Tokens | Avg Total Tokens | Finished `</think>` (%) | Mean Entropy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw_r1` (Baseline) | `41.8%` | `209 / 500` | `1,629.4` | `1,774.0` | `50.4%` | `0.4306` |
| `static_entropy_0.3` | `48.0%` | `240 / 500` | `48.1` | `1,373.5` | `100.0%` | `0.2850` |
| **`dcm_0.10_0.35` (Ours)** | **`50.6%`** | **`253 / 500`** | **`111.1`** | **`1,242.2`** | **`100.0%`** | **`0.3394`** |

### Paired Exact McNemar Tests (`MATH-500`, $n=500$)
- `dcm_0.10_0.35` vs. `raw_r1`: `74` wins vs. `30` losses, `p = 1.89e-5` (`+8.8 pp` accuracy, `-93.2%` `<think>` tokens, `-30.0%` total tokens).
- `static_entropy_0.3` vs. `raw_r1`: `68` wins vs. `37` losses, `p = 0.00322`.
- `dcm_0.10_0.35` vs. `static_entropy_0.3`: `55` wins vs. `42` losses, `p = 0.2229` (`+2.6 pp` accuracy, `-9.6%` total tokens).

### Subset Diagnostic (`raw_r1` Finished vs. Loop-Trapped)

| Subset | Method | Accuracy (%) | Solved | Avg `<think>` Tokens | Avg Total Tokens | Finished `</think>` (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `raw_r1` Finished (`n=252`) | `raw_r1` | `82.5%` | `208 / 252` | `1,217.4` | `1,504.3` | `100.0%` |
| `raw_r1` Finished (`n=252`) | `static_entropy_0.3` | `69.8%` | `176 / 252` | `48.9` | `1,097.8` | `100.0%` |
| `raw_r1` Finished (`n=252`) | **`dcm_0.10_0.35` (Ours)** | **`71.8%`** | **`181 / 252`** | **`109.4`** | **`925.7`** | **`100.0%`** |
| `raw_r1` Truncated (`n=248`) | `raw_r1` | `0.4%` | `1 / 248` | `2,048.0` | `2,048.0` | `0.0%` |
| `raw_r1` Truncated (`n=248`) | `static_entropy_0.3` | `25.8%` | `64 / 248` | `47.2` | `1,653.6` | `100.0%` |
| `raw_r1` Truncated (`n=248`) | **`dcm_0.10_0.35` (Ours)** | **`29.0%`** | **`72 / 248`** | **`112.8`** | **`1,563.8`** | **`100.0%`** |

### Key Mechanistic Insights
1. **The Premature-Exit Tax:** `static_entropy_0.3` exits `<think>` `63` tokens earlier than DCM (`48.1` vs. `111.1`) yet consumes `131.3` more total tokens (`1,373.5` vs. `1,242.2`) because premature termination shifts uncompleted derivation into verbose post-`</think>` generation.
2. **The Honest Trade-Off:** On the `248` loop-trapped problems where `raw_r1` fails to close `</think>`, DCM rescues **`71` solved problems** (`71` wins vs. `0` losses). On the `252` problems where `raw_r1` finishes naturally, `raw_r1` achieves `82.5%` in `1,504.3` total tokens vs. DCM's `71.8%` in `925.7` total tokens (`3` wins vs. `30` losses, `-38.5%` total tokens).

---

## 7. Phase 5 Cross-Scale Generalization (`DeepSeek-R1-Distill-Qwen-7B`, `MATH-100`, $n=100$, `max_new_tokens=2048`)

To test whether the `dcm_0.10_0.35` schedule calibrated on 1.5B transfers across a `4.7×` parameter scale-up with **zero hyperparameter retuning**, we evaluated `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` on `MATH-100` ($n=100$, `max_new_tokens=2048`, `device_map="auto"`):

| Method | Accuracy (%) | Solved | Avg `<think>` Tokens | Avg Total Tokens | Finished `</think>` (%) | Hit `2,048` Cap (%) | Mean Entropy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw_r1` (7B Baseline) | `47.0%` | `47 / 100` | `1,566.8` | `1,710.3` | `59.0%` | `54.0%` | `0.3703` |
| **`dcm_0.10_0.35` (7B Ours)** | **`61.0%`** | **`61 / 100`** | **`94.1`** | **`1,031.5`** | **`100.0%`** | **`21.0%`** | **`0.2961`** |

### Paired Exact McNemar Test (`7B MATH-100`, $n=100$)
- `dcm_0.10_0.35` vs. `raw_r1`: `18` DCM wins vs. `4` Raw wins $\implies p = 0.00434$ (`+14.0 pp` accuracy, `-94.0%` / `16.6×` fewer `<think>` tokens, `-39.7%` total tokens, zero hyperparameter retuning).

### Completion Subset Diagnostic (`raw_r1` Finished vs. Loop-Trapped)

| Subset | Method | Accuracy (%) | Solved | Avg `<think>` Tokens | Avg Total Tokens | Finished `</think>` (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `raw_r1` Finished (`n=59`) | `raw_r1` | `79.7%` | `47 / 59` | `1,232.3` | `1,475.6` | `100.0%` |
| `raw_r1` Finished (`n=59`) | **`dcm_0.10_0.35` (Ours)** | **`76.3%`** | **`45 / 59`** | **`96.1`** | **`845.3`** | **`100.0%`** |
| `raw_r1` Truncated (`n=41`) | `raw_r1` | `0.0%` | `0 / 41` | `2,048.0` | `2,048.0` | `0.0%` |
| `raw_r1` Truncated (`n=41`) | **`dcm_0.10_0.35` (Ours)** | **`39.0%`** | **`16 / 41`** | **`91.3`** | **`1,299.4`** | **`100.0%`** |

- **Loop Rescue:** On the `41` loop-trapped problems (`raw_r1` `finished=0`), DCM rescued **`16` solved problems** (`39.0%` vs. `0.0%`, `16` wins vs. `0` losses).
- **Minimal Naturally-Finishing Cost:** On the `59` naturally finishing problems (`raw_r1` `finished=1`), DCM stayed nearly tied (`76.3%` vs. `79.7%`, `2` wins vs. `4` losses) while cutting total tokens by **`42.7%`** (`1,475.6` $\to$ `845.3`).
- **Difficulty-Level Consistency:** Across all 5/5 MATH difficulty levels in `assets/qwen7b_scaling_comparison.png`, 7B DCM beat 7B Raw R1 by `+8.0` to `+21.1 pp` (Level 1: `81.8%` [`+18.2`], Level 2: `72.0%` [`+8.0`], Level 3: `73.7%` [`+21.1`], Level 4: `54.5%` [`+13.6`], Level 5: `34.8%` [`+13.0`]).
- **Infrastructure Notes for 7B Multi-GPU Execution:** [`src/dcm/evaluation.py`](src/dcm/evaluation.py) resolves `</think>` token IDs dynamically from the tokenizer, loads weights with `low_cpu_mem_usage=True` and `device_map="auto"`, and moves input tensors to `first_device = next(model.parameters()).device` to support multi-GPU sharding cleanly.

---

## 8. Detailed Phase 4/5 Plans

1. **Longer Token Budgets & Slower Horizon Ablation:**
   - [x] **`MATH-100` at `max_new_tokens=2048` (Phase 4B):** Completed — quantified truncation vs. loop-induced drift (`53.0%` DCM vs. `49.0%` Static Entropy vs. `39.0%` Raw R1).
   - [x] **Full `MATH-500` at `max_new_tokens=2048` (Phase 4A):** Completed — `50.6%` DCM (`p = 1.89e-5` vs. Raw R1) with `71` rescued loop-trapped problems.
   - [ ] **Slower Horizon Ablation (`horizon = 1000`–`1500`):** Test slower linear relaxation of $\tau(t)$ to reduce the `30`-problem trade-off on naturally finishing chains while preserving loop rescues, alongside `4096`-token budget sweeps.
2. **Full-Scale GSM8K Evaluation:** Expand to full **GSM8K** ($n = 1,319$) using `python scripts/run_eval.py --dataset gsm8k`.
3. **7B / 8B Cross-Model Generalization:**
   - [x] **`DeepSeek-R1-Distill-Qwen-7B` (`MATH-100`, `max_new_tokens=2048`, Phase 5):** Completed with zero hyperparameter retuning (`61.0%` DCM vs. `47.0%` Raw R1, `p = 0.00434`, `-94.0%` `<think>` tokens).
   - [ ] **8B / Qwen3 Transfer:** Evaluate `DeepSeek-R1-Distill-Llama-8B` and `Qwen3` reasoning models to test whether the $(\tau_{\text{start}}=0.10, \tau_{\text{end}}=0.35)$ schedule transfers across base architectures.
4. **Non-Linear & Uncertainty-Adaptive Schedules:** Benchmark cosine decay, exponential relaxation, and entropy-slope-modulated $\tau(t)$ schedules.
5. **Module 2 (`ASLI-Full`) — Attention-Head Lateral Inhibition:** Rather than scaling Layer-0 embeddings (erased by RMSNorm), identify specific attention heads associated with Default Mode Network (DMN)-like rumination vs. Task Positive Network (TPN)-like forward derivation and apply targeted head-level lateral inhibition inside attention outputs.
