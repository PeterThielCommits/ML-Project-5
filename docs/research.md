# Fraud risk research protocol

## Research questions

- Does payment velocity improve rare-event ranking beyond payment value and cross-border status on later transactions?
- At a threshold selected under a 15% review budget, does a shallow boosted tree improve held-out average precision and reduce proxy cost relative to logistic regression?
- How do review load, recall, and probability error change across regional slices when payment traffic shifts?

## Data and timing

The experiment uses `simulated-payment-stream-v1`, a seeded synthetic transaction stream covering four home regions. The `kz` stratum represents a fictional Kazakhstan deployment with KZT among the transaction currencies. The generator’s regional weights, payment volumes, fraud incidence, and label timing are simulation parameters. The National Bank of Kazakhstan reports approximately 1.2 billion transactions on payment cards issued by Kazakhstan institutions in November 2026. These monthly aggregates can anchor exposure estimates for a future local study. An adjudicated, legally accessible transaction-level dataset with event and label timestamps would be needed to estimate local fraud performance. [National Bank of Kazakhstan, Statistics of payment cards](https://nationalbank.kz/en/news/elektronnye-bankovskie-uslugi)

The simulator injects interactions between amount, bursts, and cross-border activity. The last 20% includes higher cross-border frequency and amounts, a different regional mix, and an extra risk interaction. Simulated labels arrive 5 minutes to 6 hours after the transaction, with longer expected delays for positive outcomes. Offline replay calls the online feature-store implementation and generates the outcome only after recording the current point-in-time feature vector. A chronological fit, calibration, and threshold split discards outcomes whose availability is at or beyond the next period boundary. Test outcomes are scored as if all had matured at the evaluation horizon. The real-world motivation for separating immediate decisions and delayed labels is discussed in [Dal Pozzolo et al., *Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy*](https://doi.org/10.1109/TNNLS.2017.2736643).

For event time $t$, the velocity features count already ingested observations of the same account with timestamps in $(t-w,t]$, where $w$ is 5 minutes or one hour. The one-hour amount uses the sum over the same interval. Current amount and historical sum enter as $\log(1+x)$ in USD cents. Labels, account IDs, region, and original currency are outside the model vector. Train/serve transformations share the same feature contract and the same chronological event ordering.

## Models and operating policy

The baseline minimizes regularized logistic loss on standardized features. The candidate minimizes binary logistic loss with 90 depth-three boosted trees and shrinkage of 0.08. Both fit a monotone logistic calibrator on a later window. The `no_velocity_ablation` refits the logistic model using only transformed amount and cross-border status under the same split and operating policy.

For validation scores $p_i$ and threshold $\tau$, review action is $r_i=\mathbf{1}[p_i\ge\tau]$. The rule searches realized score groups, keeping ties together, and minimizes $\sum_i(r_i + 20y_i(1-r_i))$ subject to $\sum_i r_i\le\lfloor0.15n\rfloor$. The proxy prices a review at one unit and a missed synthetic fraud at 20 units. These illustrative coefficients require confirmation by the payment-risk owner. The selected thresholds remain fixed on held-out data. Report average precision (AP), ROC AUC, Brier score, per-slice confusion and review load, and cost per 1,000 events. Average precision directly summarizes the ability to rank rare positives across review thresholds. [Saito and Rehmsmeier, *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets*](https://doi.org/10.1371/journal.pone.0118432)

Synthetic shadow-entry gates compare candidate AP, Brier score and cost against the champion and require the candidate review rate to remain within 3 percentage points of the validation budget. The paired descriptive interval resamples nonoverlapping blocks of 100 test events in event order to account for some local dependence. It captures uncertainty for this single simulated shift, with long-range dependence and alternate shifts still unmeasured. Live promotion requires consented data, delayed-outcome monitoring, sufficient review capacity, and operational guardrails.

## Reproduction

```bash
uv run --frozen --group research python -m fraud_detection.train \
  --output-dir artifacts --events 12000 --seed 42
```

Review `artifacts/evaluation.json` for the full report. `artifacts/champion/` contains a manifest with single-row inference weights. `artifacts/candidate/` contains a manifest and a native XGBoost JSON model. Both manifests include the feature order and schema version, data fingerprint, model version, calibrated threshold, and training feature histograms. The loader validates the candidate digest, loaded feature count, objective, and tree type. Deploy artifacts from an authenticated build source and mount them read-only. Output directories are immutable to protect the identity of previously generated bundles. Add `--require-offline-gates` when the process should exit with code 2 on gate failure.

## Measured synthetic run

The reference run used seed 42 and 12,000 events on Python 3.12.14, NumPy 2.6.0, scikit-learn 1.10.0, and XGBoost CPU 3.5.0. Fit, calibration, threshold and test periods contained 7,107, 1,111, 1,102 and 2,400 usable observations. The earlier periods excluded 93, 89 and 98 delayed labels respectively. The test period contains 151 positives. [Machine-readable result](../results/synthetic-reference.json)

| Model | Test AP | ROC AUC | Brier | Review rate | Precision | Recall | Cost per 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic champion | 0.3477 | 0.8124 | 0.0529 | 27.12% | 16.59% | 71.52% | 629.58 |
| Boosted candidate | 0.3613 | 0.8346 | 0.0493 | 14.79% | 29.30% | 68.87% | 539.58 |
| Logistic without history | 0.2928 | 0.8000 | 0.0542 | 33.25% | 13.91% | 73.51% | 665.83 |

| Test slice | Events | Positives | Champion AP | Candidate AP | Champion recall | Candidate recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kazakhstan | 735 | 50 | 0.3732 | 0.3892 | 78.00% | 74.00% |
| European | 486 | 24 | 0.4503 | 0.5164 | 75.00% | 75.00% |
| Asia-Pacific | 692 | 50 | 0.3602 | 0.3565 | 72.00% | 66.00% |
| North America | 487 | 27 | 0.3077 | 0.2706 | 55.56% | 59.26% |

The velocity model increased AP by 0.0549 over the ablation in the simulated scenario. The candidate passed all configured synthetic gates. Its AP advantage of 0.0136 has a paired 95% block-bootstrap interval of [−0.0233, 0.0546] over 250 replicates. Candidate recall fell in Kazakhstan and Asia-Pacific. The champion threshold exceeded the review budget by 12.12 percentage points after the simulated shift, making review load a separate deployment guardrail even when ranking stays competitive. The candidate remains in shadow mode.
