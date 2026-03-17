# 🏀 2026 March Madness ML Bracket Predictor

**A multi-model ensemble machine learning system that predicts the 2026 NCAA Tournament bracket using real Barttorvik team statistics, Dean Oliver's Four Factors, historical seed performance, and champion profile analysis.**

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-orange) ![License](https://img.shields.io/badge/license-MIT-green)

## 🏆 Our Pick: Florida Gators (1-seed, South Region)

The "Kitchen Sink" balanced ensemble model predicts **Florida** to cut down the nets in Indianapolis, defeating Gonzaga 64% in the championship game.

**Final Four:** Michigan St. (3), Florida (1), Gonzaga (3), Iowa State (2)

## 📊 How It Works

### Data Sources
- **Barttorvik T-Rank** (barttorvik.com) — All 365 D-I teams' tempo-free statistics for 2026
- **Historical Tournament Data** — Seed matchup results from 1985-2025 (40 tournaments)
- **Champion Profiles** — Advanced stats for every NCAA champion from 2002-2025
- **KenPom/BPI/NET** — Cross-referenced efficiency metrics

### Feature Engineering (28 Features)

The model uses 28 features per matchup organized into research-backed tiers:

| Tier | Features | Weight |
|------|----------|--------|
| **Tier 1: Efficiency** | AdjEM, AdjOE, AdjDE, Barthag (expected win%) | Highest |
| **Tier 2: Four Factors** | eFG%, TO%, ORB%, FTR (offense & defense) | High |
| **Tier 3: Shooting** | 2P%, 3P%, shooting balance, 3PT reliance | Medium |
| **Tier 4: Context** | Seed diff, conference strength, WAB, champion similarity | Medium |
| **Tier 5: Profile** | Champion threshold flag, historical seed advancement rates | Supporting |

### Model Ensemble

Four ML models vote on each game prediction:

| Model | Role | CV Accuracy |
|-------|------|-------------|
| **Gradient Boosting** | Primary workhorse — captures feature interactions | 64.5% |
| **Random Forest** | Diversity — multiple decision paths | 66.5% |
| **Logistic Regression** | Calibration anchor — follows efficiency/seeds | 66.6% |
| **Neural Network (MLP)** | Non-linear patterns — finds hidden upset signals | 67.0% |

### 12 Bracket Variants

Each bracket uses different model weight combinations to emphasize different aspects:

| # | Name | Champion | Strategy |
|---|------|----------|----------|
| 1 | Balanced Ensemble | Michigan St. | Equal weight all models |
| 2 | Gradient Boosting Heavy | Florida | Tree-based feature interactions |
| 3 | Chalk / Favorites | Iowa St. | Conservative, follows seeds |
| 4 | Chaos / Upset Special | Arkansas | Neural net upset detection |
| 5 | Random Forest Wisdom | Duke | Variance & diversity |
| 6 | Efficiency Purist | Michigan St. | Pure efficiency metrics |
| 7 | Four Factors Focus | Michigan | Dean Oliver's framework |
| 8 | Defense Wins Championships | Illinois | Defensive pressure emphasis |
| 9 | Momentum / Hot Teams | Arizona | Non-linear momentum |
| 10 | Statistical Floor | Duke | Minimizes prediction variance |
| 11 | Cinderella Hunter | Florida | Finds non-obvious upsets |
| **12** | **Kitchen Sink (Our Pick)** | **Florida** | **Balanced with slight GB edge** |

## 🔬 Key Research Findings

Based on analysis of every NCAA champion from 2002-2025:

- **95% of champions** had a top-21 offense AND top-44 defense (KenPom AdjOE/AdjDE)
- **Barthag (expected win %)** is the single most important feature (37.4% importance)
- **All champions since 2001** ranked in the KenPom top-25 entering the tournament
- **12-seed over 5-seed** upsets occur in 36% of matchups historically
- **Free throw percentage** is more predictive of tournament success than 3-point percentage

## 🚀 Quick Start

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/marchMadnessBracketPrediction.git
cd marchMadnessBracketPrediction

# Run the model (requires Python 3.10+ with scikit-learn, pandas, numpy)
pip install scikit-learn pandas numpy
python model.py

# Open the interactive bracket visualization
open bracket_viz.html
```

## 📁 Project Structure

```
marchMadnessBracketPrediction/
├── README.md                    # This file
├── model.py                     # Main ML model & bracket simulator
├── bracket_viz.html             # Interactive bracket visualization
├── results.json                 # All 12 bracket predictions (JSON)
├── data/
│   ├── barttorvik_2026.csv      # 2026 team stats from Barttorvik
│   └── historical_tournament.py # Historical champions, seed rates, game data
```

## 📈 Top Feature Importances

```
barthag_diff              37.4% ████████████████████████
adjoe_diff                 6.3% ████
adj_em_diff                4.8% ███
shooting_balance_diff      4.4% ██
champ_similarity_diff      3.4% ██
win_pct_diff               3.3% ██
orb_diff                   3.0% ██
def_pressure_diff          3.0% ██
conf_strength_diff         2.9% █
ftrd_diff                  2.5% █
```

## 🏀 Data Sources & References

- [Barttorvik T-Rank](https://barttorvik.com) — Tempo-free college basketball statistics
- [KenPom](https://kenpom.com) — Pomeroy College Basketball Ratings
- [NCAA.com](https://www.ncaa.com) — Official tournament brackets & results
- [Sports-Reference](https://www.sports-reference.com/cbb/) — Historical stats
- Dean Oliver's *Basketball on Paper* — Four Factors framework
- [BracketOdds](https://bracketodds.cs.illinois.edu/) — Historical seed advancement rates

## License

MIT License — use this however you want. Good luck with your brackets! 🍀
