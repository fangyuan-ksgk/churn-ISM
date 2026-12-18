# Experiments: SAM variants vs prediction churn in LLM fine-tuning

**Question:** during SFT, a test question's answer often flips between right and wrong from one checkpoint to the next.
Do the SAM-type methods in [`../method`](../method) make that churn smaller, without costing accuracy?

## Setup

- **Model:** Qwen3-0.6B, full fine-tuning on the answer tokens, without thinking mode. Qwen3-1.7B is in progress.
- **Tasks:**
  - GSM8K: score is the number after `####`.
  - APIGen function calling (xlam-60k): score is an exact match on the set of calls.
  - CRUXEval: input and output prediction, scored by running the assert.
- **Training:**
  - AdamW, batch 32, 3% warmup, then a **constant** lr, so a decaying lr can't explain any late-training effect.
  - Grad clip 1.0, full fp32.
  - Length: GSM8K 3 epochs, CRUXEval 10 epochs, APIGen 1 epoch.
- **Tuning:** lr, then ρ for each method, tuned on a held-out val split (mean accuracy over the last 4 checkpoints). Everything below is measured on the test split.
- **Schedules:** each method runs either on every step, from T/2, or from the point where val loss plateaus. Before the switch, training is plain SFT.
- **Step-size controls:** SFT at the next lower lr, and SFT with the lr halved from T/2. Any method that only shrinks the
  effective step should do no better than these.
- **Churn** (`flip_late`): the mean, over consecutive checkpoints at steps ≥ T/2, of the fraction of test questions whose
  correctness flips. `c2i` (correct → wrong) and `i2c` (wrong → correct) are its two directions.

**Single seed:** accuracy differences of about ±0.01 are probably noise. All numbers are in [`results.csv`](results.csv).

## Results (Qwen3-0.6B)

![churn vs accuracy](figures/churn_vs_accuracy.png)

![churn by method](figures/churn_by_method.png)

| arm | CRUXEval acc / churn | GSM8K acc / churn | APIGen acc / churn |
|---|---|---|---|
| SFT, tuned lr | 0.300 / 0.148 | 0.481 / 0.156 | 0.857 / 0.053 |
| SFT, lower lr | 0.330 / 0.101 | 0.484 / 0.118 | 0.860 / 0.041 |
| SFT, lr halved from T/2 | 0.302 / 0.100 | 0.504 / 0.125 | **0.869 / 0.036** |
| MSAM, every step | 0.310 / 0.057 | 0.509 / 0.093 | 0.853 / 0.046 |
| MSAM from T/2 | 0.312 / 0.053 | 0.506 / **0.083** | 0.848 / 0.046 |
| MSAM from val-loss plateau | 0.312 / **0.041** | 0.493 / 0.085 | 0.854 / 0.046 |
| SAM / ISM / SSAM / PSAM / RepSAM (any schedule) | 0.28–0.35 / 0.11–0.16 | 0.47–0.51 / 0.14–0.17 | 0.84–0.86 / 0.044–0.053 |
| Muon, SFT | 0.323 / 0.081 | 0.462 / 0.181 | 0.868 / 0.046 |
| Muon + SSAM | 0.31–0.32 / 0.088 | 0.48–0.50 / 0.154–0.164 | 0.865 / 0.036 |

### Findings

1. **MSAM is the only method that clearly cuts churn,** on CRUXEval and GSM8K. Its churn is about half that of the
   step-size controls, and accuracy is the same or higher. A smaller effective step doesn't explain it.
2. **The uphill SAM variants are no better than a lower lr.** SAM, ISM, SSAM, PSAM and RepSAM all land between plain SFT and
   the step-size controls, whatever the schedule.
3. **On APIGen, halving the lr from T/2 beats every method.** It gives the lowest churn and the highest accuracy.
4. **For MSAM the switch time matters little.** Every step, from 25% of training, from T/2 and from the val-loss plateau all
   give about the same churn. Switching at 75% keeps much less of the gain, partly because churn is counted from T/2.
5. **Muon is inconsistent.** It lowers churn on CRUXEval and raises it on GSM8K. SSAM on top of Muon (the same norm for the
   perturbation and the update) helps on GSM8K and APIGen, but not on CRUXEval.
6. **A hypothesis for MSAM:** it is the only method that perturbs **downhill**. Its look-ahead along −m points in the
   direction of the next update (Becker et al.), while every other method perturbs uphill.

## In progress (full plan: [`plan.md`](plan.md))

- **Sign ablation:** every method run with its perturbation flipped (`flip=True`), so SAM, SSAM, PSAM and RepSAM go
  downhill and MSAM goes uphill. ρ is re-tuned for each flipped arm. This tests whether the direction is what helps.
- **Training-loss plateau switch:** the method switches on once the drop in training loss between windows falls below
  half of the largest drop so far, twice in a row. On the SFT curves this fires at about 40% of training on CRUXEval and
  about 20% on GSM8K and APIGen. It runs for every arm, both signs.
- **APIGen length:** the APIGen ablation runs use 460 steps, with their own baselines.
- **Qwen3-1.7B:** lr is tuned (APIGen 5e-6, CRUXEval 1e-5, GSM8K 2e-6). ρ tuning is next, using the 0.6B ρ and its better neighbour on the grid.

## ρ used (0.6B, tuned on val)

| | SAM | MSAM | ISM | SSAM | PSAM | RepSAM |
|---|---|---|---|---|---|---|
| CRUXEval | 0.05 | 0.2 | 0.05 | 2e-5 | 1e-6 | 0.01 |
| GSM8K | 0.01 | 0.2 | 0.01 | 1e-4 | 4e-6 | 0.01 |
| APIGen | 0.01 | 0.05 | 0.01 | 2e-5 | 1e-6 | 0.01 |

lr: CRUXEval 5e-6, GSM8K 2e-6, APIGen 5e-6. Muon lr 5e-5.
