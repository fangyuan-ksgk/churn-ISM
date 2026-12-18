# Next experiments

Two questions, both on Qwen3-0.6B with a single seed (seed 0), then a 1.7B check.

1. **Is the direction what helps?** MSAM is the only method that perturbs downhill, and the only one that clearly cuts churn.
2. **Does it help to switch on only after the training loss plateaus?**

## 1. Sign ablation

- Every method runs with its perturbation flipped (`flip=True` in [`../method`](../method)):
  - SAM, SSAM, PSAM and RepSAM go downhill.
  - MSAM goes uphill.
  - ISM is skipped: it perturbs along ±v, so it has no sign.
- ρ is re-tuned for each flipped arm on the val split, with the same grid as the original sign:

  | | SAM | MSAM | SSAM | PSAM | RepSAM |
  |---|---|---|---|---|---|
  | grid | .01 .05 .2 | .05 .2 .5 | 2e-5 1e-4 5e-4 2e-3 | 1e-6 4e-6 1.6e-5 6.4e-5 | .01 .05 .2 1 |

  That is 18 tuning runs per dataset.
- **Expected outcome, if direction is the cause:** downhill SAM/SSAM/PSAM/RepSAM cut churn like MSAM does, and uphill MSAM loses its gain.

## 2. Training-loss plateau switch (`tplateau`)

- Training is plain SFT until the training loss plateaus, then the method switches on.
- **Rule:**
  1. Average the training loss over windows of one epoch, or T/20 steps if an epoch is longer than T/8.
  2. Switch once the drop between windows is below **κ = 0.5** × the largest drop so far, twice in a row.
- On the SFT curves this fires at about 40% of T on CRUXEval, and about 20% on GSM8K and APIGen.
- It is compared with the existing schedules:
  - `all`: every step.
  - `late`: from T/2.
  - `plateau`: from the point where val loss plateaus.

## Arms (test split)

| | CRUXEval (10 ep) | GSM8K (3 ep) | APIGen (460 steps) |
|---|---|---|---|
| original sign, 6 methods | tplateau (other schedules already done) | tplateau | all, late, plateau, tplateau |
| flipped sign, 5 methods | all, late, plateau, tplateau | all, late, plateau, tplateau | all, late, plateau, tplateau |
| SFT baselines | already done | already done | SFT, lower lr, lr halved from T/2 |
| runs | 26 | 26 | 47 |

APIGen runs are shortened to 460 steps (the tuning length) to save time, so they get their own baselines.

**Order:** CRUXEval → GSM8K → APIGen. For each dataset: tune the flipped ρ, then run the arms.

## 3. Qwen3-1.7B

- **lr (already tuned):** APIGen 5e-6, CRUXEval 1e-5, GSM8K 2e-6.
- **ρ:** for each method and dataset, two values: the 0.6B ρ and whichever of its two grid neighbours scored better at 0.6B. That is 36 val runs.
- **Then:** the main arms (SFT, the step-size controls, each method under `all` and `late`), at the 1.7B ρ.

## Reading the results

- **Churn:** `flip_late`, the flip rate between consecutive checkpoints at steps ≥ T/2.
- **Accuracy:** mean test accuracy over the last 4 checkpoints.
- **Bar to clear:** an arm counts only if it beats both step-size controls (lower lr, and lr halved from T/2) on churn without losing accuracy.
- **Noise:** with one seed, accuracy gaps of about ±0.01 are noise. The arms that win get 2 more seeds.
