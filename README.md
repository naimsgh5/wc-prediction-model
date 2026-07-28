# World Cup 2026 Match Outcome Prediction

Predicting football match outcomes (home win / draw / away win) using a hand-implemented multiclass logistic regression, combined with Elo ratings, and simulating the full World Cup 2026 tournament via Monte Carlo.

## Context

Academic/personal project applying classic statistical learning to a domain I follow closely (football analytics). Rather than using `sklearn.LogisticRegression` directly, the classifier itself — cost function, gradient, and One-vs-All multiclass extension — is implemented from scratch with `scipy.optimize`, to demonstrate understanding of the underlying optimization rather than just calling a library.

## Approach

### 1. Feature engineering
Built from ~25,000 historical international matches (2000–present), each match is described by 8 features, all computed **causally** (using only information available before the match, to avoid data leakage):

- **Elo rating difference** — ratings updated match-by-match with a standard Elo recursion, K-factor scaled by tournament importance (World Cup matches count more than friendlies)
- **Recent form difference** — rolling win rate over each team's last 10 matches
- **Head-to-head win rate** — rolling average of past results between the two specific teams
- **Attack/defense strength difference** — rolling average goals scored/conceded
- **FIFA ranking difference**
- **Tournament weight** and **neutral venue** flag

### 2. Model: multiclass logistic regression (One-vs-All)
- Custom-implemented regularized cost function and gradient (`scipy.optimize.minimize`, TNC method)
- Three binary classifiers (home win / draw / away win) trained One-vs-All, combined via normalized softmax-like probabilities
- Validated with 10-fold stratified cross-validation
- Result: **~58.7% average validation accuracy** (baseline: predicting the majority class "home win" alone gets ~48%), with a final log-loss of ~0.90

### 3. Tournament simulation (Monte Carlo)
- The trained model's predicted probabilities feed a match simulator (draws allowed in group stage, forced win via redistributed draw probability in knockout stages)
- Full World Cup 2026 format (12 groups of 4, group stage + knockout bracket) simulated **1,000 times** to produce a probability distribution over tournament winners, rather than a single deterministic bracket

## Results

Cross-validated accuracy of ~59% on 3-class prediction (vs. ~33% random baseline, ~48% majority-class baseline) — modest but expected given the inherent unpredictability of football, and consistent with published benchmarks for similar feature sets. The Monte Carlo simulation output a full ranked probability table over all 48 qualified teams (see notebook output).

*(Optional: add a screenshot/plot of the final Monte-Carlo win-probability bar chart here for visual impact.)*

## Repository structure

```
wc-prediction-model/
├── notebooks/
│   └── wc2026_logistic_regression.ipynb   # full pipeline: features → model → simulation
├── data/
│   └── README.md                          # where to get the dataset
├── requirements.txt
└── README.md
```

## Data

The dataset (`results.csv`) is the ["International football results from 1872 to 2025"](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017) dataset (Kaggle), containing every international match with date, teams, scores, tournament, and venue. Not included in this repo (see `data/README.md`) — download it from Kaggle and place it at `data/results.csv` to reproduce the notebook.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/wc2026_logistic_regression.ipynb
```

## What I'd improve next

- Compare against `sklearn`'s built-in multiclass logistic regression as a sanity check on the custom implementation
- Add more features (injuries, squad market value, travel distance) — though these introduce their own data-availability tradeoffs
- Try a gradient-boosted model (XGBoost) as a stronger baseline for comparison
- Package the feature pipeline into reusable functions instead of notebook-global state

## Author

Naïm Sghir — Aéro4 student, IPSA (Signals & Systems track)
