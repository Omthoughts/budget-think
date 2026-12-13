# BudgetThink / DCM: Diminishing Criterion Model for Adaptive Reasoning Early-Exit

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Training-free, bio-inspired adaptive entropy early-exit that eliminates compulsive overthinking in reasoning LLMs—delivering +28.0 pp accuracy on GSM8K-50 (`p = 0.00131`) and +22.0 pp accuracy on MATH-50 (`p = 0.00342`) while cutting `<think>` tokens by 84.8%–88.1%.**

![Pareto Frontier](assets/pareto_frontier.png)

---

## TL;DR Results (`DeepSeek-R1-Distill-Qwen-1.5B`, `max_new_tokens=1024`)

| Benchmark | Raw R1 (Baseline) | NoWait (SOTA) | Static Entropy ($\tau=0.3$) | **DCM $0.10 \to 0.35$ (Ours)** | Gain vs. Raw R1 | Exact McNemar $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GSM8K-50** | 48.0% (852.3 tok) | 64.0% (722.8 tok) | 70.0% (56.7 tok) | **76.0% (129.2 tok)** | **+28.0 pp / −84.8% tok** | **$p = 0.00131$** |
| **MATH-50** | 24.0% (951.8 tok) | 24.0% (941.5 tok) | 28.0% (48.0 tok) | **46.0% (113.2 tok)** | **+22.0 pp / −88.1% tok** | **$p = 0.00342$** |

- **GSM8K-50 Paired Exact McNemar (`dcm_0.10_0.35` vs. `raw_r1`):** `16` DCM wins vs. `2` Raw wins $\implies p = 0.00131$ ($p < 0.005$), `100.0%` `</think>` completion (`58.0%` baseline), `~6.6x` fewer `<think>` tokens.
- **MATH-50 Paired Exact McNemar (`dcm_0.10_0.35` vs. `raw_r1`):** `12` DCM wins vs. `1` Raw win $\implies p = 0.00342$ ($p < 0.005$), `100.0%` `</think>` completion (`26.0%` baseline), `~8.4x` fewer `<think>` tokens.

![Cross-Scale & Cross-Domain Summary](assets/cross_scale_cross_domain_summary.png)

---

## Phase 6: Zero-Shot Coding Transfer (HumanEval+, DeepSeek-R1-Distill-Qwen-1.5B, max_new_tokens=2048, n=164)

![HumanEval+ 4-Way Comparison](assets/humaneval_plus_4way_comparison.png)

### 4-Way Verified Scoreboard (`DeepSeek-R1-Distill-Qwen-1.5B`, `HumanEval+`, `max_new_tokens=2048`, $n=164$)

Transferred **zero-shot from math with the same frozen DCM schedule** ($\tau_{\text{start}}=0.10 \to \tau_{\text{end}}=0.35$, `horizon=500`, `window=8`, `streak=5`, `min_think=48`):

| Method | Base Pass@1 | Strict Plus Pass@1 | Avg `<think>` Tokens | Avg Total Tokens | Finished `</think>` (%) | Hit `2,048` Cap (%) | Reopened `<think>` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw_r1` (Baseline) | 29.27% (48/164) | 28.05% (46/164) | 1,718.0 | 1,872.5 | 41.5% | 70.7% | — |
| `dcm_0.10_0.35` (v1) | 52.44% (86/164, +23.17 pp) | 50.00% (82/164, +21.95 pp) | 281.0 (−83.6%) | 1,140.3 (−39.1%) | 100.0% | 19.5% | — |
| `dcm_v2_0.10_0.35` (`ban_reopen_think=True`) | 53.66% (88/164, +24.39 pp) | 48.78% (80/164, +20.73 pp) | 266.7 (−84.5%) | 1,037.0 (−44.6%, −9.1% vs. v1) | 100.0% | 15.9% | 0 / 164 |
| `fixed_cap_280` (coding-oracle cap) | 57.93% (95/164) | 51.83% (85/164) | 281.0 | 926.0 | 100.0% | 12.8% | 10 / 164 |

- **Paired Exact McNemar (`Strict Plus` vs. `raw_r1`):**
  - `dcm_0.10_0.35` (v1) vs. `raw_r1`: `44` wins vs. `8` losses $\implies$ **$p = 4.04 \times 10^{-7}$** (`+21.95 pp` Strict Plus, `+23.17 pp` Base).
  - `dcm_v2_0.10_0.35` vs. `raw_r1`: `41` wins vs. `7` losses $\implies$ **$p = 6.24 \times 10^{-7}$** (`+20.73 pp` Strict Plus, `+24.39 pp` Base).
  - `fixed_cap_280` vs. DCM: statistically tied on `Strict Plus` with both `dcm_0.10_0.35` (**`p = 0.755`**) and `dcm_v2_0.10_0.35` (**`p = 0.442`**).

### Mechanistic Takeaways

1. **Zero-shot cross-domain budget discovery:** One frozen rule (`tau`: `0.10` $\to$ `0.35`) automatically spent `94` `<think>` tokens on 7B math, `111` on 1.5B math, and `267–281` on 1.5B coding—matching a coding-oracle fixed cap statistically on Strict Plus without retuning.
2. **Post-exit overthinking is a learned habit, not just `<think>`-tag re-entry:** DCM-v2 (`ban_reopen_think=True`) eliminated tag relapses (`0/164`) and cut total tokens `9.1%` (`1,140.3` $\to$ `1,037.0`), yet `19/164` tasks still failed via untagged plain-text chain-of-thought rambling after `</think>`.

---

## Phase 5: Cross-Scale Generalization (`DeepSeek-R1-Distill-Qwen-7B`, `MATH-100`, `max_new_tokens=2048`)

![DCM Cross-Scale Generalization](assets/qwen7b_scaling_comparison.png)

### Zero-Retuning 7B Scoreboard (`DeepSeek-R1-Distill-Qwen-7B`, `MATH-100`, `max_new_tokens=2048`, $n=100$)

Transferred **directly from 1.5B with zero hyperparameter retuning** ($\tau_{\text{start}}=0.10 \to \tau_{\text{end}}=0.35$, `horizon=500`, `window=8`, `streak=5`, `min_think=48`):

| Method | Accuracy (%) | Solved | Avg `<think>` Tokens | Avg Total Tokens | Finished `</think>` (%) | Hit `2,048` Cap (%) | Mean Entropy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw_r1` (7B Baseline) | 47.0% | 47 / 100 | 1,566.8 | 1,710.3 | 59.0% | 54.0% | 0.3703 |
| **`dcm_0.10_0.35` (7B Ours)** | **61.0%** | **61 / 100** | **94.1** | **1,031.5** | **100.0%** | **21.0%** | **0.2961** |
| **Delta vs. 7B Raw R1** | **+14.0 pp** | **+14** | **−94.0% (16.6×)** | **−39.7%** | **+41.0 pp** | **−33.0 pp** | — |

- **Paired Exact McNemar (`7B dcm_0.10_0.35` vs. `7B raw_r1`):** `18` DCM wins vs. `4` Raw wins $\implies$ **$p = 0.00434$** ($p < 0.005$), with zero hyperparameter retuning.
- **Key Scaling Insight:** DCM transfers **even cleaner at 7B than at 1.5B**—outperforming `7B raw_r1` across **all 5/5 MATH difficulty levels** (`+8.0` to `+21.1 pp`), rescuing **`16/41` (`39.0%` vs. `0.0%`)** loop-trapped problems (`raw_r1` `finished=0`), and staying nearly tied (**`76.3%`** vs. **`79.7%`**, `2` wins vs. `4` losses) on the `59` naturally finishing problems (`raw_r1` `finished=1`) while cutting total tokens by **`42.7%`** (`1,475.6` $\to$ `845.3`).

---

## Phase 4A: Full `MATH-500` (`max_new_tokens=2048`, $n=500$)

![MATH-500 Full Evaluation Scoreboard](assets/math500_2048_scoreboard.png)

### 3-Way Scoreboard (`DeepSeek-R1-Distill-Qwen-1.5B`, `max_new_tokens=2048`, $n=500$)

| Method | Accuracy (%) | Solved | Avg `<think>` Tokens | Avg Total Tokens | Finished `</think>` (%) | Mean Entropy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw_r1` (Baseline) | 41.8% | 209 / 500 | 1,629.4 | 1,774.0 | 50.4% | 0.4306 |
| `static_entropy_0.3` | 48.0% | 240 / 500 | 48.1 | 1,373.5 | 100.0% | 0.2850 |
| **`dcm_0.10_0.35` (Ours)** | **50.6%** | **253 / 500** | **111.1** | **1,242.2** | **100.0%** | **0.3394** |

- **Paired Exact McNemar (`dcm_0.10_0.35` vs. `raw_r1`):** `74` DCM wins vs. `30` Raw wins $\implies$ **$p = 1.89 \times 10^{-5}$** (`+8.8 pp` accuracy, `-93.2%` `<think>` tokens, `-30.0%` total tokens).
- **Paired Exact McNemar (`static_entropy_0.3` vs. `raw_r1`):** `68` Static wins vs. `37` Raw wins $\implies p = 0.00322$.
- **Paired Exact McNemar (`dcm_0.10_0.35` vs. `static_entropy_0.3`):** `55` DCM wins vs. `42` Static wins $\implies p = 0.2229$ (`+2.6 pp` accuracy with `-9.6%` fewer total tokens).

### Mechanistic Takeaways

1. **The Premature-Exit Tax:** Static Entropy exits `<think>` `63` tokens earlier than DCM (`48.1` vs. `111.1`) yet uses `131.3` more total tokens (`1,373.5` vs. `1,242.2`) because unfinished reasoning spills into the final answer.
2. **The Honest Trade-Off:** On the `248` loop-trapped problems where `raw_r1` fails to close `</think>` (`0.4%` acc), DCM rescues **`71` solved problems** (`71` vs. `0`, `29.0%` acc in `1,563.8` total tokens). On the `252` naturally finishing cases, `raw_r1` scores `82.5%` (`1,504.3` total tokens) vs. DCM's `71.8%` (`925.7` total tokens; `3` vs. `30`), trading off `30` problems in exchange for `38.5%` fewer total tokens.

---

## The 5-Act Research Story

A core contribution of this repository is documenting the **complete hypothesis-driven progression**, including two negative results that ruled out dead ends and directly isolated the winning mechanism.

### Prologue — Origin (`BudgetThink` $\to$ `ASLI`)
Compact reasoning models such as `DeepSeek-R1-Distill-Qwen-1.5B` suffer from **compulsive overthinking loops** under practical inference budgets (`1024` tokens). Even after finding the right answer, the unsteered model repeatedly emits self-doubt tokens (`"Wait"`, `"However"`, `"Alternatively"`, `"Hmm"`), exhausting the token budget before closing `</think>` (only `58.0%` completion on GSM8K-50 and `26.0%` on MATH-50).

Hard-banning reflection tokens (**NoWait**, Wang et al., 2025) is too blunt because it suppresses legitimate self-correction along with compulsive looping. This motivated **ASLI (Adaptive Satiation & Lateral Inhibition)**: distinguishing *productive reflection* (high token entropy) from *compulsive looping* (low, flat entropy).

### Act 1 — The Biological Satiation Hypothesis (`ASLI-Fast`)
Inspired by **semantic satiation** in cognitive neuroscience (repeated exposure dulls neural response), [`ASLIFastEmbeddingHook`](src/dcm/hooks.py) attached a PyTorch forward hook to `model.model.embed_tokens`. When a tracked reflection trigger appeared under flat Shannon entropy, its embedding vector was scaled down by $\gamma^{n-1}$ ($\gamma \in \{0.5, 0.7, 0.85\}$), resetting on genuine entropy spikes ($H_t - \text{EMA}(H) > \delta$).

### Act 2 — Negative Result #1: Layer-0 RMSNorm Scale Invariance
Across all decay rates ($\gamma \in \{0.5, 0.7, 0.85\}$), `ASLI-Fast` behaved identically to `Raw R1` (`48.0%–50.0%` accuracy / `845.3–849.5` tokens on GSM8K-50; `22.0%` accuracy / `959.5–961.5` tokens on MATH-50).

**Why it failed:** Qwen2 transformer blocks immediately pass embeddings $v \in \mathbb{R}^d$ through **RMSNorm** before Layer-0 self-attention:

$$\text{RMSNorm}(c \cdot v) = \frac{c \cdot v}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} (c v_i)^2 + \epsilon}} \odot g \approx \text{RMSNorm}(v) \quad (c = \gamma^{n-1} > 0)$$

Because RMSNorm is **scale-invariant**, scalar attenuation at the embedding layer is erased before attention ever reads the token (verified numerically in [`test_rmsnorm_invariance.py`](tests/test_rmsnorm_invariance.py) and derived in full in [`NOTES.md`](NOTES.md)).

### Act 3 — Negative Result #2: Logit-Space Satiation Ablation
To bypass RMSNorm completely, [`LogitSatiationProcessor`](src/dcm/processors.py) moved satiation to the output logit space, applying an entropy-gated progressive penalty ($-\alpha \cdot \text{count}$, $\alpha = 2.5$) to the 16 reflection trigger token IDs after the first occurrence.

**Result:** Exact parity with `Raw R1` (`48.0% / 852.3 tok` on GSM8K-50; `24.0% / 951.8 tok` on MATH-50).
**Takeaway:** Mild logit suppression of 16 surface keywords cannot stop compulsive overthinking—the model routes around banned phrasing or continues looping until truncation.

### Act 4 — The Static Entropy Diagnostic (Overthinking vs. Underthinking)
Testing a fixed entropy early-exit threshold ([`StaticEntropyEarlyExitProcessor`](src/dcm/processors.py), $\tau = 0.30$, `window=8`, `streak=5`, `min_think=32`) exposed a sharp benchmark split:
- **GSM8K-50:** Accuracy jumped to **70.0%** with `100.0%` completion in `56.7` `<think>` tokens.
- **MATH-50:** It terminated reasoning too early (`48.0` tokens), stalling at **28.0%** accuracy.

A fixed threshold cannot separate easy arithmetic from hard multi-step competition problems.

### Act 5 — The Bio-Inspired Breakthrough: Diminishing Criterion Model (DCM)
Drawing on **Ackerman's Diminishing Criterion Model (2014)** of human metacognition—where problem-solvers hold a strict confidence criterion early on and gradually relax their stopping threshold as cognitive time accumulates—[`DiminishingCriterionProcessor`](src/dcm/processors.py) replaces the constant threshold with a time-dependent linear schedule $\tau(t)$:

$$\tau(t) = \tau_{\text{start}} + (\tau_{\text{end}} - \tau_{\text{start}}) \cdot \min\left(1,\; \frac{\max(0,\; t - t_{\min})}{T_{\text{horizon}}}\right)$$

- **Early steps ($t$ small):** $\tau(t)$ starts strict ($\tau_{\text{start}} = 0.10$, `min_think = 48`), forcing continued exploration on hard competition problems (`MATH-50`).
- **Extended reasoning ($t$ large):** $\tau(t)$ relaxes linearly toward $\tau_{\text{end}} = 0.35$ over `horizon = 500` steps. Once the 8-token rolling Shannon entropy $\bar{H}_t < \tau(t)$ for `streak = 5` consecutive steps, DCM cleanly injects `</think>` (`151649`) so the model emits its final `\boxed{}` answer.

---

## Complete Verified Scoreboards

### GSM8K-50 ($n = 50$, `max_new_tokens=1024`)

| Method | Accuracy (%) | Avg `<think>` Tokens | Finished `</think>` (%) | Mean Entropy |
| :--- | :---: | :---: | :---: | :---: |
| `raw_r1` (Baseline) | 48.0% | 852.3 | 58.0% | 0.5112 |
| `asli_fast_g0.85` (Embed Hook) | 48.0% | 846.8 | 60.0% | 0.5098 |
| `asli_fast_g0.7` (Embed Hook) | 50.0% | 849.5 | 58.0% | 0.5096 |
| `asli_fast_g0.5` (Embed Hook) | 50.0% | 845.3 | 60.0% | 0.5084 |
| `logit_satiation_a2.5` (Logit Hook) | 48.0% | 852.3 | 58.0% | 0.5112 |
| `nowait` (SOTA Ban) | 64.0% | 722.8 | 80.0% | 0.4514 |
| `static_entropy_0.3` | 70.0% | 56.7 | 100.0% | 0.3844 |
| `dcm_0.15_0.45` (Ours) | 68.0% | 108.6 | 100.0% | 0.4157 |
| **`dcm_0.10_0.35` (Ours — Best)** | **76.0%** | **129.2** | **100.0%** | **0.4193** |

### MATH-50 ($n = 50$, `max_new_tokens=1024`)

| Method | Accuracy (%) | Avg `<think>` Tokens | Finished `</think>` (%) | Mean Entropy |
| :--- | :---: | :---: | :---: | :---: |
| `raw_r1` (Baseline) | 24.0% | 951.8 | 26.0% | 0.4297 |
| `asli_fast_g0.85` (Embed Hook) | 22.0% | 961.5 | 26.0% | 0.4382 |
| `asli_fast_g0.7` (Embed Hook) | 22.0% | 961.0 | 26.0% | 0.4391 |
| `asli_fast_g0.5` (Embed Hook) | 22.0% | 959.5 | 26.0% | 0.4354 |
| `logit_satiation_a2.5` (Logit Hook) | 24.0% | 951.8 | 26.0% | 0.4297 |
| `nowait` (SOTA Ban) | 24.0% | 941.5 | 32.0% | 0.3938 |
| `static_entropy_0.3` | 28.0% | 48.0 | 100.0% | 0.2915 |
| `dcm_0.15_0.45` (Ours) | 38.0% | 84.9 | 100.0% | 0.3388 |
| **`dcm_0.10_0.35` (Ours — Best)** | **46.0%** | **113.2** | **100.0%** | **0.3428** |

### Phase 4B Extended Budget Scaling (`MATH-100`, $n=100$, `max_new_tokens=2048`)

| Method | Accuracy (%) | Avg `<think>` Tokens | Avg Total Tokens | Finished `</think>` (%) | Mean Entropy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `raw_r1` (Baseline) | 39.0% | 1,570.8 | 1,744.4 | 60.0% | 0.4389 |
| `static_entropy_0.3` | 49.0% | 45.8 | 1,361.8 | 100.0% | 0.2849 |
| **`dcm_0.10_0.35` (Ours)** | **53.0%** | **105.3** | **1,209.0** | **100.0%** | **0.3319** |

- **Paired Exact McNemar Tests (`MATH-100`, $n=100$):**
  - `dcm_0.10_0.35` vs. `raw_r1`: `19` wins vs. `5`, `p = 0.00661` (`-93.3%` `<think>` tokens, `-30.7%` total tokens).
  - `static_entropy_0.3` vs. `raw_r1`: `13` wins vs. `3`, `p = 0.02127`.
  - `dcm_0.10_0.35` vs. `static_entropy_0.3`: `10` wins vs. `6`, `p = 0.45450` (`+4.0 pp` accuracy while using `152.8` fewer total tokens — `-11.2%` — because premature `<think>` exit causes post-`</think>` rambling).
- **Zero-Truncation Proof (`raw_r1` Finished Subset, $n=60$):** Even when restricting to the `60` problems where `raw_r1` closed `</think>` naturally without hitting the `2048`-token cap, `dcm_0.10_0.35` reaches **`66.7%`** accuracy in **`888.3`** total tokens vs. `static_entropy_0.3` (`63.3%`, `1,082.9` total) and `raw_r1` (`56.7%`, `1,542.0` total). On the remaining `n=40` truncated subset (`raw_r1`: `12.5%` acc, `2,048.0` total), `dcm_0.10_0.35` achieves `32.5%` accuracy in `1,690.0` total tokens vs. `static_entropy_0.3` (`27.5%`, `1,780.2` total).

> *Phase 0 Sanity Check (`gsm8k_sanity5 | raw_r1`, $n=5$): `60.0%` accuracy, `731.6` avg `<think>` tokens, `80.0%` finished, `0.5414` mean entropy.*
>
> *Note: [`results/`](results) archives the 6 Phase 3 CSVs (`dcm_0.10_0.35`, `dcm_0.15_0.45`, and `logit_satiation_a2.5` on both GSM8K-50 and MATH-50), the 3 Phase 4B `MATH-100` (`max_new_tokens=2048`) CSVs, the 3 Phase 4A `MATH-500` (`max_new_tokens=2048`, $n=500$) CSVs (`raw_r1`, `static_entropy_0.3`, and `dcm_0.10_0.35`), and the 2 Phase 5 7B cross-scale `MATH-100` (`max_new_tokens=2048`, $n=100$) CSVs (`qwen7b_math100_2048_raw_r1.csv` and `qwen7b_math100_2048_dcm_0.10_0.35.csv`). [`scripts/compute_stats.py`](scripts/compute_stats.py) uses `logit_satiation_a2.5.csv`—which produced bit-for-bit identical trajectories and scores to `raw_r1`—for 1024-token paired McNemar verification, and `math100_2048_raw_r1.csv`, `math500_2048_raw_r1.csv`, and `qwen7b_math100_2048_raw_r1.csv` for 2048-token verification and subset diagnostics.*

---

## Quickstart

### Installation

```bash
git clone https://github.com/Omthoughts/budget-think.git
cd budget-think
pip install -e ".[dev]"
```

### CLI Usage

```bash
# 1. Recompute verified scoreboards and exact paired McNemar p-values from results/*.csv
python scripts/compute_stats.py

# 2. Run DCM evaluation on GSM8K-50, MATH-50, or full MATH-500 (requires GPU for 1.5B inference)
python scripts/run_eval.py --dataset gsm8k50 --method dcm_0.10_0.35 --batch-size 4 --max-new-tokens 1024
python scripts/run_eval.py --dataset math50 --method dcm_0.10_0.35 --batch-size 4 --max-new-tokens 1024
python scripts/run_eval.py --dataset math500 --method dcm_0.10_0.35 --batch-size 4 --max-new-tokens 2048

# 3. Regenerate the Pareto frontier figure cleanly
python scripts/plot_pareto.py --output assets/pareto_frontier.png

# 4. Run CPU-only unit tests (no model download required)
pytest -v tests/
```

### Python API Example

```python
from transformers import LogitsProcessorList
from dcm import (
    THINK_END_ID,
    DiminishingCriterionProcessor,
    evaluate_dataset,
    load_benchmark,
    load_model_and_tokenizer,
)

model, tokenizer = load_model_and_tokenizer("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
dataset = load_benchmark("gsm8k50")

df = evaluate_dataset(
    model=model,
    tokenizer=tokenizer,
    dataset=dataset,
    dataset_name="gsm8k50",
    method_name="dcm_0.10_0.35",
    logits_processor_fn=lambda bs: LogitsProcessorList([
        DiminishingCriterionProcessor(
            think_end_id=THINK_END_ID,
            tau_start=0.10,
            tau_end=0.35,
            horizon=500,
            window=8,
            streak=5,
            min_think=48,
            batch_size=bs,
        )
    ]),
    batch_size=4,
    max_new_tokens=1024,
)
```

---

## Repository Structure

```text
budget-think/
├── README.md
├── NOTES.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── assets/
│   ├── cross_scale_cross_domain_summary.png
│   ├── humaneval_plus_4way_comparison.png
│   ├── math500_2048_scoreboard.png
│   ├── pareto_frontier.png
│   └── qwen7b_scaling_comparison.png
├── notebooks/
│   └── asli_dcm_experiments.ipynb
├── results/
│   ├── gsm8k50_dcm_0.10_0.35.csv
│   ├── gsm8k50_dcm_0.15_0.45.csv
│   ├── gsm8k50_logit_satiation_a2.5.csv
│   ├── math50_dcm_0.10_0.35.csv
│   ├── math50_dcm_0.15_0.45.csv
│   ├── math50_logit_satiation_a2.5.csv
│   ├── math100_2048_dcm_0.10_0.35.csv
│   ├── math100_2048_raw_r1.csv
│   ├── math100_2048_static_entropy_0.3.csv
│   ├── math500_2048_dcm_0.10_0.35.csv
│   ├── math500_2048_raw_r1.csv
│   ├── math500_2048_static_entropy_0.3.csv
│   ├── qwen1.5b_humaneval_plus_2048_dcm_0.10_0.35.csv
│   ├── qwen1.5b_humaneval_plus_2048_dcm_0.10_0.35_eval_results.json
│   ├── qwen1.5b_humaneval_plus_2048_dcm_v2_0.10_0.35.csv
│   ├── qwen1.5b_humaneval_plus_2048_dcm_v2_0.10_0.35_eval_results.json
│   ├── qwen1.5b_humaneval_plus_2048_fixed_cap_280.csv
│   ├── qwen1.5b_humaneval_plus_2048_fixed_cap_280_eval_results.json
│   ├── qwen1.5b_humaneval_plus_2048_raw_r1.csv
│   ├── qwen1.5b_humaneval_plus_2048_raw_r1_eval_results.json
│   ├── qwen7b_math100_2048_dcm_0.10_0.35.csv
│   └── qwen7b_math100_2048_raw_r1.csv
├── scripts/
│   ├── compute_stats.py
│   ├── plot_pareto.py
│   └── run_eval.py
├── src/dcm/
│   ├── __init__.py
│   ├── datasets.py
│   ├── evaluation.py
│   ├── hooks.py
│   ├── processors.py
│   └── stats.py
└── tests/
    ├── test_metrics.py
    ├── test_processors.py
    └── test_rmsnorm_invariance.py
```

---

## Phase 4–6 Roadmap

- [x] **Extended Token Budget (`2048` on `MATH-100`, Phase 4B):** Completed — `dcm_0.10_0.35` reaches `53.0%` acc (`19` vs `5` McNemar wins over `raw_r1`, `p = 0.00661`), beating both `raw_r1` (`39.0%`) and `static_entropy_0.3` (`49.0%`) while using `152.8` fewer total tokens than `static_entropy_0.3` (`1,209.0` vs `1,361.8`).
- [x] **Full `MATH-500` (`max_new_tokens=2048`, $n=500$, Phase 4A):** Completed — `dcm_0.10_0.35` reaches `50.6%` acc (`74` vs `30` McNemar wins over `raw_r1`, `p = 1.89e-5`), cutting `<think>` tokens by `93.2%` (`111.1` vs `1,629.4`) and total tokens by `30.0%` (`1,242.2` vs `1,774.0`) vs. `raw_r1` (`41.8%`), and `-9.6%` fewer total tokens than `static_entropy_0.3` (`1,373.5`, `48.0%`).
- [x] **Cross-Model Generalization (7B Transfer, Phase 5):** Completed on `DeepSeek-R1-Distill-Qwen-7B` (`MATH-100`, `max_new_tokens=2048`, zero retuning) — `61.0%` vs `47.0%` (`+14.0 pp`, `p = 0.00434`, `-94.0%` `<think>` tokens, `-39.7%` total tokens). Remaining targets: `DeepSeek-R1-Distill-Llama-8B` and `Qwen3` reasoning models.
- [x] **Zero-Shot Coding Transfer (`HumanEval+`, Phase 6):** Completed on `DeepSeek-R1-Distill-Qwen-1.5B` (`n=164`, `max_new_tokens=2048`, zero retuning) — `dcm_0.10_0.35` reaches `50.00%` Strict Plus (`+21.95 pp`, `p = 4.04e-7`, `281.0` `<think>` tokens), `dcm_v2_0.10_0.35` (`ban_reopen_think=True`) eliminates tag relapses (`0/164`) and cuts total tokens `9.1%` vs. v1 (`48.78%` Strict Plus / `53.66%` Base, `p = 6.24e-7`), statistically matching the `fixed_cap_280` coding-oracle cap (`51.83%` Strict Plus; `p = 0.755` / `p = 0.442`).
- [ ] **Slower Horizon Ablation & Full GSM8K:** Test slower DCM relaxation horizons (`horizon=1000`–`1500`) to preserve accuracy on naturally finishing chains, plus full **GSM8K** ($n = 1,319$) and `4096`-token budget sweeps.
- [ ] **Non-Linear Schedules:** Compare linear $\tau(t)$ against cosine, exponential, and uncertainty-adaptive schedules.
- [ ] **Module 2 (`ASLI-Full`):** Investigate Default Mode Network (DMN) vs. Task Positive Network (TPN) **lateral attention-head inhibition**—mechanistically targeting rumination heads inside transformer attention layers rather than scalar embedding norms.

---

## References

- **DeepSeek-R1:** DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.* [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
- **NoWait:** Wang et al. (2025). *Wait, We Don't Need to "Wait"! Removing Thinking Tokens Improves Reasoning Efficiency.* [arXiv:2506.08343](https://arxiv.org/abs/2506.08343)
- **EAT (Entropy-based Early Exit):** [arXiv:2509.26522](https://arxiv.org/html/2509.26522v1)
- **STU-PID:** [arXiv:2506.18831](https://arxiv.org/html/2506.18831v2)
- **VERS:** [arXiv:2611.03040](https://arxiv.org/html/2611.03040v1)
- **REBALANCE (ICLR 2026):** [ICLR 2026 Conference Paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/21c426323068204f4199c490d730e88e-Paper-Conference.pdf)
- **Cognitive Psychology Inspiration:** Ackerman, R. (2014). *The Diminishing Criterion Model for Metacognitive Regulation of Time Investment.* Journal of Experimental Psychology: General.

---

## Citation

```bibtex
@misc{maske2026dcm,
  author       = {Om Maske},
  title        = {BudgetThink: Diminishing Criterion Model for Adaptive Early-Exit in Reasoning LLMs},
  year         = {2026},
  howpublished = {\url{https://github.com/Omthoughts/budget-think}},
  note         = {MIT License}
}
```
