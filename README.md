# Volee-ML

Match-outcome forecasting and an improved rating system for club tennis ladders.

[![tests](https://github.com/jdsouz07/Volee-ML/actions/workflows/tests.yml/badge.svg)](https://github.com/jdsouz07/Volee-ML/actions/workflows/tests.yml)

**[Live demo →](https://jdsouz07.github.io/Volee-ML/)** Compare forecasts for any two current professional players.

Volee-ML trains and evaluates match-outcome models on 164,000 professional matches and deploys them against
[Volee](https://apps.apple.com/us/app/volee-app/id6762168017), a production iOS app for club tennis ladders.

**Design constraint:** the models use only information Volee itself records, namely match dates, scores,
results, player ages and ratings. Professional data also includes rankings, surfaces and serve statistics.
These are deliberately excluded so that every model here runs unchanged on Volee's own match data.

## Results

<p>
  <img src="reports/figures/linkedin_1.png" width="49%" alt="Prediction error reduction versus Volee's Glicko-2 for three models">
  <img src="reports/figures/linkedin_2.png" width="49%" alt="Prediction error reduction for all players versus new players">
</p>

Held-out test set: 16,107 matches from 2023–2026. None of these matches were used during development or tuning.

| Model | Log loss ↓ | Accuracy | Log-loss reduction vs. baseline (95% CI) |
|---|---|---|---|
| Volee's Glicko-2 (baseline, exact parity with the app) | 0.6279 | 64.0% | — |
| **Margin-aware Glicko-2** (rating system only, no ML at runtime) | 0.6257 | 64.3% | **0.35%** (0.16 – 0.54) |
| **Logistic regression** (16 features) | **0.6170** | **65.2%** | **1.74%** (1.41 – 2.09) |
| Gradient boosting | 0.6207 | 64.9% | 1.15% (0.74 – 1.61) |

- **Strong baseline.** A 21-configuration search on the validation years confirmed that Volee's production
  Glicko-2 parameters are already optimal. The gains above are measured against a well-tuned system.
- **Statistically robust.** Confidence intervals come from a tournament-level cluster bootstrap and lie entirely
  above zero. The model outperforms the baseline in each of the seven validation and test years
  ([chart](reports/by_year.png)).
- **Largest gains where ladders need them most.** For players with uncertain ratings (new or returning players),
  log loss improves by 3.1% and accuracy rises from 66.1% to 68.3%. The margin-aware rating alone improves log loss by 1.0%.
- **A drop-in rating improvement.** Standard Glicko-2 only uses each match's win or loss. The margin-aware variant scores a win as
  `0.75 + 0.25 × share of games won`, so a 6-1 6-1 result carries more information than 7-6 7-6. Adopting it
  is a one-line change to Volee's rating function.

Full results, calibration and feature importance: [`reports/results.md`](reports/results.md).
Parameter search: [`reports/tuning.md`](reports/tuning.md).
Figures: [`reports/figures/`](reports/figures) (regenerate with `make figures`).

## Production deployment (shadow mode)

Since September 2026 the model has run inside Volee's production database. Every accepted singles challenge
receives three forecasts: logistic regression, Glicko-2 and margin-aware Glicko-2. Each is frozen before the match
and scored when the result is reported. The forecasts are not shown to players and do not affect matchmaking or
ratings. Shadow mode measures how well a model trained on professional matches transfers to club play before
it is exposed to users.

- **Serverless inference.** The trained model is exported as parameters (`python -m volee_ml.publish` emits a
  single SQL statement) and evaluated directly in SQL. A database check confirms the SQL output matches
  scikit-learn to within 1e-6.
- **Parallel ratings.** A shadow margin-aware rating is maintained for every player alongside the production rating.
- **Monitoring.** An admin-only scoreboard tracks log loss and accuracy for all three forecasters on real matches.

## Methodology

```
 pro match files ─► data ─► tune ─► features ─► train ─► evaluate ─► export ─► live demo
 (ATP + WTA)        Volee-   rating  replayed    logistic   bootstrap CIs,  weights +
                    shaped   params  history,    regression calibration,    player state
                    columns  (2020–  no look-    + boosting by-year         → docs/
                             2022)   ahead

 Volee export ────► volee ─► same features ─► same model ─► forecasts for Volee matches
```

- **Baseline parity.** `volee_ml/glicko2.py` ports Volee's database rating function line by line. Tests confirm
  it reproduces the app's outputs to at least six decimal places.
- **No leakage.** Features are computed from each player's state before the match result is applied. A test
  rebuilds every feature row from a truncated history to verify this.
- **Temporal splits.** Train on 2000–2019, tune and select on 2020–2022, report on 2023–2026. No random splitting.
- **Verified demo.** The browser demo runs the actual trained model. A test checks that the page's JavaScript,
  the Python export and the scikit-learn model agree to within 1e-9.

## Getting started

Requires Python 3.12.

```bash
make setup     # create a virtual environment with pinned dependencies
make all       # download data (~40 MB) → tune → features → train → evaluate → Volee demo → export (~2–3 min)
make test      # run the test suite
make demo      # serve the forecaster at http://localhost:8766
```

Run `make help` for the full list of targets.

## Project structure

```
volee_ml/
  data.py        load and normalize ATP/WTA match files into Volee-shaped records
  glicko2.py     exact port of Volee's Glicko-2 implementation
  ratings.py     rating replay, including the margin-aware variant
  tune.py        rating-parameter search on the validation years
  features.py    leakage-free pre-match feature construction
  train.py       logistic regression and gradient boosting
  evaluate.py    held-out metrics, cluster bootstrap CIs, calibration
  figures.py     report charts
  volee.py       run the pipeline on a Volee match export
  export.py      model weights and player state for the browser demo
  publish.py     SQL export for in-database inference
  pipeline.py    run every step in order
  config.py      all project settings in one place
reports/         results, tuning tables and figures
docs/            live demo (GitHub Pages)
examples/        sample Volee export (fictional seed players)
tests/           parity, leakage and export-consistency tests
```

## Data and license

Professional match results are from Jeff Sackmann's `tennis_atp` and `tennis_wta` datasets, retrieved via the archival
mirror [Aneeshers/tennis-sackmann-archive](https://github.com/Aneeshers/tennis-sackmann-archive) and pinned to a
single commit. The data is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/),
and this project is non-commercial. The Volee example file contains only fictional seed players.
