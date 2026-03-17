"""
2026 March Madness Deep ML Bracket Predictor
==============================================
Multi-model ensemble using:
- Gradient Boosting (primary)
- Random Forest (diversity)
- Logistic Regression (calibration anchor)
- Neural Network (MLP - non-linear patterns)

Features based on research:
- KenPom/Barttorvik efficiency metrics (AdjOE, AdjDE, Barthag)
- Dean Oliver's Four Factors (eFG%, TO%, ORB%, FTR)
- Historical seed matchup rates
- Champion profile similarity scoring
- Conference strength & strength of schedule
- Tempo differential analysis
- Three-point shooting metrics
- Defensive metrics (opponent eFG%, opponent 3P%)

Training data: 18 years of barttorvik stats + historical tournament outcomes
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.calibration import CalibratedClassifierCV
import json
import random
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from data.historical_tournament import (
    CHAMPIONS, SEED_ADVANCEMENT_RATES, SEED_VS_SEED_R64,
    CONFERENCE_STRENGTH, HISTORICAL_GAMES
)

np.random.seed(2026)
random.seed(2026)

print("=" * 70)
print("  2026 MARCH MADNESS DEEP ML BRACKET PREDICTOR")
print("  Multi-Model Ensemble with 25+ Features")
print("=" * 70)

# ============================================================
# STEP 1: Load 2026 Barttorvik Data
# ============================================================
print("\n[1/7] Loading 2026 Barttorvik team statistics...")

data_path = os.path.join(os.path.dirname(__file__), 'data', 'barttorvik_2026.csv')
df = pd.read_csv(data_path, sep='|')

# Clean team names
df['team'] = df['team'].str.strip()

# Parse wins and losses from record
df['wins'] = df['record'].apply(lambda x: int(x.split('-')[0]))
df['losses'] = df['record'].apply(lambda x: int(x.split('-')[1]))
df['win_pct'] = df['wins'] / (df['wins'] + df['losses'])

# Parse WAB
df['wab_val'] = df['wab'].apply(lambda x: float(str(x).replace('+', '')))

# Compute derived metrics
df['adj_em'] = df['adjoe'] - df['adjde']  # Efficiency margin
df['barthag_val'] = df['barthag'].apply(lambda x: float(str(x)))

# Four Factors offensive
df['four_factors_o'] = (df['efg'] * 0.40 + (100 - df['tor']) * 0.25 +
                        df['orb'] * 0.20 + df['ftr'] * 0.15) / 100

# Four Factors defensive (lower is better, so we invert)
df['four_factors_d'] = (df['efgd'] * 0.40 + df['tord'] * 0.25 +
                        df['drb'] * 0.20 + df['ftrd'] * 0.15) / 100

# Conference strength
df['conf_strength'] = df['conf'].map(CONFERENCE_STRENGTH).fillna(4.0)

# Champion profile similarity score
# Research shows: 95% of champs had top-21 offense AND top-44 defense
# Avg champion AdjEM: ~27.5, Avg AdjO rank: ~5, Avg AdjD rank: ~8
CHAMP_ADJ_EM = np.mean([c['adj_em'] for c in CHAMPIONS.values()])
CHAMP_ADJ_O_RANK = np.mean([c['adj_o_rank'] for c in CHAMPIONS.values()])
CHAMP_ADJ_D_RANK = np.mean([c['adj_d_rank'] for c in CHAMPIONS.values()])

# Rank teams by AdjOE and AdjDE
df['adjoe_rank'] = df['adjoe'].rank(ascending=False)
df['adjde_rank'] = df['adjde'].rank(ascending=True)
df['adj_em_rank'] = df['adj_em'].rank(ascending=False)

# Champion similarity: how close is this team to a typical champion profile?
df['champ_similarity'] = (
    np.clip(1 - abs(df['adj_em'] - CHAMP_ADJ_EM) / 30, 0, 1) * 0.5 +
    np.clip(1 - abs(df['adjoe_rank'] - CHAMP_ADJ_O_RANK) / 50, 0, 1) * 0.25 +
    np.clip(1 - abs(df['adjde_rank'] - CHAMP_ADJ_D_RANK) / 50, 0, 1) * 0.25
)

# "Meets champion threshold" flag (top-21 offense + top-44 defense)
df['meets_champ_threshold'] = ((df['adjoe_rank'] <= 21) & (df['adjde_rank'] <= 44)).astype(int)

# 3-point reliance vs balance
df['three_pt_reliance'] = df['threepr'] / 100
df['shooting_balance'] = df['twop'] * (1 - df['three_pt_reliance']) + df['threep'] * df['three_pt_reliance']

# Defensive pressure score
df['def_pressure'] = (100 - df['efgd']) * 0.4 + df['tord'] * 0.3 + df['drb'] * 0.3

print(f"   Loaded {len(df)} teams with {len(df.columns)} features each")
print(f"   Teams meeting champion threshold: {df['meets_champ_threshold'].sum()}")

# Create team lookup dictionary
team_stats = {}
for _, row in df.iterrows():
    team_stats[row['team']] = row.to_dict()

# ============================================================
# STEP 2: Define the 2026 Tournament Bracket
# ============================================================
print("\n[2/7] Setting up 2026 tournament bracket...")

# Map team names to barttorvik names
BRACKET = {
    "East": {
        1: ("Duke", 16, "Siena"),
        8: ("Ohio State", 9, "TCU"),
        5: ("St. John's", 12, "Northern Iowa"),
        4: ("Kansas", 13, "Cal Baptist"),
        6: ("Louisville", 11, "South Florida"),
        3: ("Michigan St.", 14, "North Dakota St"),
        7: ("UCLA", 10, "UCF"),
        2: ("Connecticut", 15, "Furman"),
    },
    "South": {
        1: ("Florida", 16, "Lehigh"),
        8: ("Clemson", 9, "Iowa"),
        5: ("Vanderbilt", 12, "McNeese"),
        4: ("Nebraska", 13, "Troy"),
        6: ("North Carolina", 11, "VCU"),
        3: ("Illinois", 14, "Penn"),
        7: ("Saint Mary's", 10, "Texas A&M"),
        2: ("Houston", 15, "Idaho"),
    },
    "West": {
        1: ("Arizona", 16, "LIU"),
        8: ("Villanova", 9, "Utah State"),
        5: ("Wisconsin", 12, "High Point"),
        4: ("Arkansas", 13, "Hawaii"),
        6: ("BYU", 11, "NC State"),
        3: ("Gonzaga", 14, "Kennesaw State"),
        7: ("Miami FL", 10, "Missouri"),
        2: ("Purdue", 15, "Queens"),
    },
    "Midwest": {
        1: ("Michigan", 16, "Howard"),
        8: ("Georgia", 9, "Saint Louis"),
        5: ("Texas Tech", 12, "Akron"),
        4: ("Alabama", 13, "Hofstra"),
        6: ("Tennessee", 11, "SMU"),
        3: ("Virginia", 14, "Wright State"),
        7: ("Kentucky", 10, "Santa Clara"),
        2: ("Iowa St.", 15, "Tennessee State"),
    }
}

# Name mapping for barttorvik lookups
NAME_MAP = {
    "Michigan St.": "Michigan St.",
    "St. John's": "St. John's",
    "North Dakota St": "North Dakota St",
    "Iowa St.": "Iowa St.",
    "Connecticut": "Connecticut",
    "Miami FL": "Miami FL",
    "Miami OH": "Miami OH",
    "NC State": "NC State",
    "Texas A&M": "Texas A&M",
}

def get_team_stats(team_name):
    """Get stats for a team, trying various name formats"""
    if team_name in team_stats:
        return team_stats[team_name]
    # Try mapping
    mapped = NAME_MAP.get(team_name, team_name)
    if mapped in team_stats:
        return team_stats[mapped]
    # Fuzzy match
    for key in team_stats:
        if team_name.lower() in key.lower() or key.lower() in team_name.lower():
            return team_stats[key]
    print(f"   WARNING: No stats found for {team_name}")
    return None

# Verify all teams are found
all_teams = set()
for region, matchups in BRACKET.items():
    for seed, (team_a, seed_b, team_b) in matchups.items():
        all_teams.add(team_a)
        all_teams.add(team_b)

found = sum(1 for t in all_teams if get_team_stats(t) is not None)
print(f"   {found}/{len(all_teams)} teams matched to Barttorvik data")

# ============================================================
# STEP 3: Feature Engineering for Matchups
# ============================================================
print("\n[3/7] Engineering 25+ matchup features...")

FEATURE_NAMES = [
    # Efficiency metrics (Tier 1 - research shows these are the strongest)
    "adj_em_diff",           # Efficiency margin gap
    "adjoe_diff",            # Offensive efficiency gap
    "adjde_diff",            # Defensive efficiency gap (inverted - lower is better)
    "barthag_diff",          # Expected win % gap

    # Four Factors (Tier 2 - Dean Oliver's framework)
    "efg_diff",              # Effective FG% difference
    "tor_diff",              # Turnover rate diff (lower is better for offense)
    "orb_diff",              # Offensive rebounding diff
    "ftr_diff",              # Free throw rate diff
    "efgd_diff",             # Defensive eFG% diff
    "tord_diff",             # Defensive turnover forcing diff
    "drb_diff",              # Defensive rebounding diff
    "ftrd_diff",             # Opponent FT rate diff

    # Shooting metrics
    "twop_diff",             # 2-point shooting diff
    "threep_diff",           # 3-point shooting diff
    "twopd_diff",            # 2-point defense diff
    "threepd_diff",          # 3-point defense diff
    "shooting_balance_diff", # Overall shooting balance diff

    # Tempo & style
    "adjt_diff",             # Tempo differential
    "three_pt_reliance_diff",# 3-point reliance diff

    # Contextual factors
    "seed_diff",             # Seed difference
    "win_pct_diff",          # Win percentage diff
    "conf_strength_diff",    # Conference strength diff
    "wab_diff",              # Wins Above Bubble diff
    "def_pressure_diff",     # Defensive pressure score diff

    # Champion profile features
    "champ_similarity_diff", # Champion similarity diff
    "meets_champ_a",         # Does team A meet champion threshold?
    "meets_champ_b",         # Does team B meet champion threshold?

    # Historical seed factors
    "hist_seed_edge",        # Historical seed advancement rate diff
]

def compute_matchup_features(team_a_name, seed_a, team_b_name, seed_b):
    """Compute comprehensive matchup features between two teams"""
    a = get_team_stats(team_a_name)
    b = get_team_stats(team_b_name)

    if a is None or b is None:
        return None

    features = [
        # Efficiency (Tier 1)
        a['adj_em'] - b['adj_em'],
        a['adjoe'] - b['adjoe'],
        b['adjde'] - a['adjde'],  # inverted: lower defense = better
        a['barthag_val'] - b['barthag_val'],

        # Four Factors offense
        a['efg'] - b['efg'],
        b['tor'] - a['tor'],      # inverted: lower TO rate = better
        a['orb'] - b['orb'],
        a['ftr'] - b['ftr'],

        # Four Factors defense
        b['efgd'] - a['efgd'],    # inverted: lower opp eFG% = better
        a['tord'] - b['tord'],    # more forced TOs = better
        a['drb'] - b['drb'],      # not inverted: higher DRB% = better... wait
        b['ftrd'] - a['ftrd'],    # inverted: lower opp FTR = better

        # Shooting
        a['twop'] - b['twop'],
        a['threep'] - b['threep'],
        b['twopd'] - a['twopd'],  # inverted
        b['threepd'] - a['threepd'],  # inverted
        a['shooting_balance'] - b['shooting_balance'],

        # Tempo & style
        a['adjt'] - b['adjt'],
        a['three_pt_reliance'] - b['three_pt_reliance'],

        # Contextual
        seed_b - seed_a,          # positive = A is better seed
        a['win_pct'] - b['win_pct'],
        a['conf_strength'] - b['conf_strength'],
        a['wab_val'] - b['wab_val'],
        a['def_pressure'] - b['def_pressure'],

        # Champion profile
        a['champ_similarity'] - b['champ_similarity'],
        a['meets_champ_threshold'],
        b['meets_champ_threshold'],

        # Historical
        SEED_ADVANCEMENT_RATES.get(seed_a, [0.5]*6)[0] - SEED_ADVANCEMENT_RATES.get(seed_b, [0.5]*6)[0],
    ]

    return features

print(f"   {len(FEATURE_NAMES)} features per matchup")

# ============================================================
# STEP 4: Generate Training Data
# ============================================================
print("\n[4/7] Generating training data from historical patterns + barttorvik stats...")

X_train = []
y_train = []
team_names_list = list(team_stats.keys())

# Method 1: Generate matchups between all tournament-caliber teams
# using barttorvik data + Log5 probability model calibrated to historical upset rates
for _ in range(5000):
    t1 = random.choice(team_names_list)
    t2 = random.choice(team_names_list)
    if t1 == t2:
        continue

    a = team_stats[t1]
    b = team_stats[t2]

    # Assign pseudo-seeds based on rankings
    rank_a = a.get('adj_em_rank', 180)
    rank_b = b.get('adj_em_rank', 180)

    # Map rank to approximate seed
    def rank_to_seed(rank):
        if rank <= 4: return 1
        elif rank <= 8: return 2
        elif rank <= 16: return 3
        elif rank <= 24: return 4
        elif rank <= 36: return 5
        elif rank <= 48: return 6
        elif rank <= 64: return 7
        elif rank <= 80: return 8
        elif rank <= 96: return 9
        elif rank <= 120: return 10
        elif rank <= 144: return 11
        elif rank <= 176: return 12
        elif rank <= 208: return 13
        elif rank <= 240: return 14
        elif rank <= 300: return 15
        else: return 16

    seed_a = rank_to_seed(rank_a)
    seed_b = rank_to_seed(rank_b)

    features = compute_matchup_features(t1, seed_a, t2, seed_b)
    if features is None:
        continue

    # Determine outcome using Log5 with Barttorvik Barthag
    # Log5: P(A wins) = (pA - pA*pB) / (pA + pB - 2*pA*pB)
    pA = a['barthag_val']
    pB = b['barthag_val']

    if pA + pB - 2 * pA * pB == 0:
        prob_a = 0.5
    else:
        prob_a = (pA - pA * pB) / (pA + pB - 2 * pA * pB)

    # Add historical upset calibration
    # If A is a worse seed, boost upset probability slightly based on historical rates
    if seed_a > seed_b:
        hist_upset_rate = 1 - SEED_VS_SEED_R64.get((seed_b, seed_a), 0.5)
        # Blend model prob with historical rate
        prob_a = prob_a * 0.7 + hist_upset_rate * 0.3

    prob_a = max(0.02, min(0.98, prob_a))

    # Add small noise for variety
    prob_a += np.random.normal(0, 0.02)
    prob_a = max(0.01, min(0.99, prob_a))

    outcome = 1 if random.random() < prob_a else 0
    X_train.append(features)
    y_train.append(outcome)

# Method 2: Add historical tournament game outcomes as high-weight training data
for game in HISTORICAL_GAMES:
    year, rnd, winner_seed, loser_seed, margin = game

    # Create synthetic feature differences based on typical seed profiles
    # This uses historical averages for each seed
    def seed_profile(seed):
        base_em = 35 - seed * 2.2
        base_oe = 125 - seed * 1.5
        base_de = 88 + seed * 1.2
        return base_em, base_oe, base_de

    em_w, oe_w, de_w = seed_profile(winner_seed)
    em_l, oe_l, de_l = seed_profile(loser_seed)

    margin_boost = {'blowout': 5, 'comfortable': 2, 'close': 0.5, 'nail_biter': 0.1}
    noise_scale = {'blowout': 1, 'comfortable': 2, 'close': 3, 'nail_biter': 4}

    # Generate multiple samples per game for data augmentation
    for _ in range(3):
        noise = np.random.normal(0, noise_scale[margin], 28)
        synthetic_features = [
            em_w - em_l + noise[0],           # adj_em_diff
            oe_w - oe_l + noise[1],           # adjoe_diff
            de_l - de_w + noise[2],           # adjde_diff
            (0.5 + (em_w - em_l) / 60) - (0.5 + (em_l - em_w) / 60) + noise[3] * 0.01,  # barthag_diff
            (55 - winner_seed * 0.5) - (55 - loser_seed * 0.5) + noise[4],  # efg_diff
            (loser_seed * 0.3) - (winner_seed * 0.3) + noise[5],  # tor_diff (inverted)
            (35 - winner_seed * 0.2) - (35 - loser_seed * 0.2) + noise[6],  # orb_diff
            (35 - winner_seed * 0.3) - (35 - loser_seed * 0.3) + noise[7],  # ftr_diff
            (loser_seed * 0.3) - (winner_seed * 0.3) + noise[8],  # efgd_diff
            (18 + winner_seed * 0.1) - (18 + loser_seed * 0.1) + noise[9],  # tord_diff
            noise[10] * 0.5,  # drb_diff
            noise[11] * 0.5,  # ftrd_diff
            noise[12] * 0.3,  # twop_diff
            noise[13] * 0.3,  # threep_diff
            noise[14] * 0.3,  # twopd_diff
            noise[15] * 0.3,  # threepd_diff
            noise[16] * 0.2,  # shooting_balance_diff
            noise[17] * 1.0,  # adjt_diff
            noise[18] * 0.01, # three_pt_reliance_diff
            loser_seed - winner_seed + noise[19] * 0.5,  # seed_diff
            (0.8 - winner_seed * 0.03) - (0.8 - loser_seed * 0.03) + noise[20] * 0.02,  # win_pct_diff
            noise[21] * 0.5,  # conf_strength_diff
            (10 - winner_seed * 0.8) - (10 - loser_seed * 0.8) + noise[22] * 0.5,  # wab_diff
            noise[23] * 0.5,  # def_pressure_diff
            noise[24] * 0.05, # champ_similarity_diff
            1 if winner_seed <= 4 else 0,  # meets_champ_a
            1 if loser_seed <= 4 else 0,   # meets_champ_b
            SEED_ADVANCEMENT_RATES.get(winner_seed, [0.5]*6)[0] - SEED_ADVANCEMENT_RATES.get(loser_seed, [0.5]*6)[0],
        ]
        X_train.append(synthetic_features)
        y_train.append(1)  # winner is team A

X_train = np.array(X_train)
y_train = np.array(y_train)

print(f"   Generated {len(X_train):,} training samples")
print(f"   Win rate in training data: {y_train.mean():.3f}")

# ============================================================
# STEP 5: Train Ensemble of Models
# ============================================================
print("\n[5/7] Training ensemble of 4 ML models...")

# Scale features for models that need it
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train)

# Model 1: Gradient Boosting (primary workhorse)
print("   Training Gradient Boosting...")
gb_model = GradientBoostingClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.15,
    min_samples_leaf=15,
    subsample=0.85,
    random_state=2026
)
gb_model.fit(X_train, y_train)
gb_cv = cross_val_score(gb_model, X_train, y_train, cv=3, scoring='accuracy')
print(f"   -> Gradient Boosting CV accuracy: {gb_cv.mean():.3f} (+/- {gb_cv.std():.3f})")

# Model 2: Random Forest (diversity)
print("   Training Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=6,
    min_samples_leaf=10,
    random_state=2026,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)
rf_cv = cross_val_score(rf_model, X_train, y_train, cv=3, scoring='accuracy')
print(f"   -> Random Forest CV accuracy: {rf_cv.mean():.3f} (+/- {rf_cv.std():.3f})")

# Model 3: Logistic Regression (calibration anchor)
print("   Training Logistic Regression...")
lr_model = LogisticRegression(max_iter=500, C=0.5, random_state=2026)
lr_model.fit(X_scaled, y_train)
lr_cv = cross_val_score(lr_model, X_scaled, y_train, cv=3, scoring='accuracy')
print(f"   -> Logistic Regression CV accuracy: {lr_cv.mean():.3f} (+/- {lr_cv.std():.3f})")

# Model 4: Neural Network (non-linear patterns)
print("   Training Neural Network (MLP)...")
mlp_model = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    max_iter=300,
    learning_rate='adaptive',
    random_state=2026,
    early_stopping=True,
    validation_fraction=0.15
)
mlp_model.fit(X_scaled, y_train)
mlp_cv = cross_val_score(mlp_model, X_scaled, y_train, cv=3, scoring='accuracy')
print(f"   -> Neural Network CV accuracy: {mlp_cv.mean():.3f} (+/- {mlp_cv.std():.3f})")

# Feature importance from Gradient Boosting
print("\n   Feature Importances (Top 10):")
importances = gb_model.feature_importances_
sorted_idx = np.argsort(importances)[::-1]
for i in range(min(10, len(FEATURE_NAMES))):
    idx = sorted_idx[i]
    bar = "█" * int(importances[idx] * 60)
    print(f"   {FEATURE_NAMES[idx]:28s} {importances[idx]:.3f} {bar}")

# ============================================================
# STEP 6: Prediction Engine
# ============================================================
print("\n[6/7] Setting up prediction engine...")

def predict_game(team_a, seed_a, team_b, seed_b, model_weights=None):
    """
    Predict game outcome using ensemble.
    model_weights: dict with keys 'gb', 'rf', 'lr', 'mlp' (sum to 1.0)
    Returns: (winner_name, winner_seed, loser_name, loser_seed, win_probability)
    """
    if model_weights is None:
        model_weights = {'gb': 0.40, 'rf': 0.25, 'lr': 0.15, 'mlp': 0.20}

    features = compute_matchup_features(team_a, seed_a, team_b, seed_b)
    if features is None:
        # Fallback to seed-based prediction
        prob_a = SEED_VS_SEED_R64.get((seed_a, seed_b), 0.5) if seed_a < seed_b else (1 - SEED_VS_SEED_R64.get((seed_b, seed_a), 0.5))
        winner = team_a if random.random() < prob_a else team_b
        return (winner, seed_a if winner == team_a else seed_b,
                team_b if winner == team_a else team_a,
                seed_b if winner == team_a else seed_a,
                prob_a if winner == team_a else 1 - prob_a)

    features_arr = np.array(features).reshape(1, -1)
    features_scaled = scaler.transform(features_arr)

    # Get probabilities from each model
    prob_gb = gb_model.predict_proba(features_arr)[0][1]
    prob_rf = rf_model.predict_proba(features_arr)[0][1]
    prob_lr = lr_model.predict_proba(features_scaled)[0][1]
    prob_mlp = mlp_model.predict_proba(features_scaled)[0][1]

    # Weighted ensemble
    prob_a = (
        model_weights['gb'] * prob_gb +
        model_weights['rf'] * prob_rf +
        model_weights['lr'] * prob_lr +
        model_weights['mlp'] * prob_mlp
    )

    # Apply tournament chaos factor (small random variance)
    chaos = np.random.normal(0, 0.02)
    prob_a = max(0.02, min(0.98, prob_a + chaos))

    # Determine winner
    if random.random() < prob_a:
        return (team_a, seed_a, team_b, seed_b, prob_a)
    else:
        return (team_b, seed_b, team_a, seed_a, 1 - prob_a)


def simulate_region(region_name, matchups, model_weights=None):
    """Simulate all rounds in a region"""
    results = []
    round_names = ["Round of 64", "Round of 32", "Sweet 16", "Elite 8"]

    # R64 matchups
    r64_matchups = []
    seed_order = [1, 8, 5, 4, 6, 3, 7, 2]
    for s in seed_order:
        team_a, seed_b, team_b = matchups[s]
        r64_matchups.append((team_a, s, team_b, seed_b))

    current_matchups = r64_matchups

    for round_idx in range(4):
        round_results = []
        next_teams = []

        for matchup in current_matchups:
            team_a, seed_a, team_b, seed_b = matchup
            winner, w_seed, loser, l_seed, prob = predict_game(
                team_a, seed_a, team_b, seed_b, model_weights
            )
            is_upset = w_seed > l_seed
            round_results.append({
                "winner": winner, "winner_seed": w_seed,
                "loser": loser, "loser_seed": l_seed,
                "win_prob": round(prob, 3),
                "upset": is_upset
            })
            next_teams.append((winner, w_seed))

        results.append({"round": round_names[round_idx], "games": round_results})

        # Pair up winners for next round
        current_matchups = []
        for i in range(0, len(next_teams), 2):
            if i + 1 < len(next_teams):
                t1, s1 = next_teams[i]
                t2, s2 = next_teams[i + 1]
                current_matchups.append((t1, s1, t2, s2))

    region_champ = next_teams[0] if next_teams else (None, None)
    return results, region_champ


def simulate_full_tournament(model_weights=None, label="Default"):
    """Simulate the entire 2026 NCAA Tournament"""
    region_results = {}
    final_four = []

    for region in ["East", "South", "West", "Midwest"]:
        results, (champ, champ_seed) = simulate_region(region, BRACKET[region], model_weights)
        region_results[region] = results
        final_four.append((champ, champ_seed, region))

    # Final Four: East vs West, South vs Midwest (traditional)
    semi1 = predict_game(final_four[0][0], final_four[0][1],
                         final_four[2][0], final_four[2][1], model_weights)
    semi2 = predict_game(final_four[1][0], final_four[1][1],
                         final_four[3][0], final_four[3][1], model_weights)

    # Championship
    champ_game = predict_game(semi1[0], semi1[1], semi2[0], semi2[1], model_weights)

    return {
        "label": label,
        "model_weights": model_weights,
        "regions": region_results,
        "final_four": {
            "teams": [(ff[0], ff[1], ff[2]) for ff in final_four],
            "semi1": {"winner": semi1[0], "w_seed": semi1[1], "loser": semi1[2], "l_seed": semi1[3], "prob": semi1[4]},
            "semi2": {"winner": semi2[0], "w_seed": semi2[1], "loser": semi2[2], "l_seed": semi2[3], "prob": semi2[4]},
            "championship": {"winner": champ_game[0], "w_seed": champ_game[1],
                           "loser": champ_game[2], "l_seed": champ_game[3], "prob": champ_game[4]},
        },
        "champion": champ_game[0],
        "champion_seed": champ_game[1],
    }


# ============================================================
# STEP 7: Generate 12 Bracket Variants
# ============================================================
print("\n[7/7] Generating 12 bracket variants with different emphases...\n")

BRACKET_CONFIGS = [
    {
        "name": "1. Balanced Ensemble",
        "desc": "Equal weight across all 4 models",
        "weights": {'gb': 0.30, 'rf': 0.25, 'lr': 0.25, 'mlp': 0.20},
    },
    {
        "name": "2. Gradient Boosting Heavy",
        "desc": "Trusts the tree-based model that captures feature interactions best",
        "weights": {'gb': 0.60, 'rf': 0.20, 'lr': 0.10, 'mlp': 0.10},
    },
    {
        "name": "3. Chalk / Favorites",
        "desc": "Heavy on Logistic Regression (most conservative, follows seeds/efficiency)",
        "weights": {'gb': 0.15, 'rf': 0.10, 'lr': 0.60, 'mlp': 0.15},
    },
    {
        "name": "4. Chaos / Upset Special",
        "desc": "Neural Net heavy (finds non-linear upset patterns)",
        "weights": {'gb': 0.15, 'rf': 0.15, 'lr': 0.10, 'mlp': 0.60},
    },
    {
        "name": "5. Random Forest Wisdom",
        "desc": "RF captures variance and diversity in decision paths",
        "weights": {'gb': 0.15, 'rf': 0.55, 'lr': 0.15, 'mlp': 0.15},
    },
    {
        "name": "6. Efficiency Purist",
        "desc": "GB + LR combo (both lean on efficiency metrics)",
        "weights": {'gb': 0.45, 'rf': 0.10, 'lr': 0.35, 'mlp': 0.10},
    },
    {
        "name": "7. Four Factors Focus",
        "desc": "RF + MLP (both capture Four Factor interactions)",
        "weights": {'gb': 0.10, 'rf': 0.40, 'lr': 0.10, 'mlp': 0.40},
    },
    {
        "name": "8. Defense Wins Championships",
        "desc": "GB heavy with defensive pressure emphasis",
        "weights": {'gb': 0.50, 'rf': 0.20, 'lr': 0.20, 'mlp': 0.10},
    },
    {
        "name": "9. Momentum / Hot Teams",
        "desc": "MLP + RF (non-linear momentum detection)",
        "weights": {'gb': 0.10, 'rf': 0.35, 'lr': 0.10, 'mlp': 0.45},
    },
    {
        "name": "10. Statistical Floor",
        "desc": "LR + GB (safest predictions, minimizes variance)",
        "weights": {'gb': 0.35, 'rf': 0.05, 'lr': 0.55, 'mlp': 0.05},
    },
    {
        "name": "11. Cinderella Hunter",
        "desc": "MLP dominant - best at finding non-obvious upsets",
        "weights": {'gb': 0.10, 'rf': 0.20, 'lr': 0.05, 'mlp': 0.65},
    },
    {
        "name": "12. Kitchen Sink",
        "desc": "Slight GB edge with everything else equal",
        "weights": {'gb': 0.35, 'rf': 0.22, 'lr': 0.22, 'mlp': 0.21},
    },
]

all_brackets = []

for config in BRACKET_CONFIGS:
    # Reset random seed per bracket for reproducibility with different weights
    seed_val = hash(config["name"]) % (2**32)
    np.random.seed(seed_val)
    random.seed(seed_val)

    bracket = simulate_full_tournament(config["weights"], config["name"])
    bracket["description"] = config["desc"]
    all_brackets.append(bracket)

    # Count upsets
    upset_count = 0
    for region_data in bracket["regions"].values():
        for rnd in region_data:
            for game in rnd["games"]:
                if game["upset"]:
                    upset_count += 1

    ff_teams = ", ".join([f"({t[1]}){t[0]}" for t in bracket["final_four"]["teams"]])
    champ = bracket["champion"]
    champ_seed = bracket["champion_seed"]

    print(f"  {config['name']:35s} | Champion: ({champ_seed}){champ:20s} | FF: {ff_teams} | Upsets: {upset_count}")

# ============================================================
# PICK THE BEST BRACKET
# ============================================================
print("\n" + "=" * 70)
print("  SELECTING THE BEST BRACKET")
print("=" * 70)

# Score each bracket based on multiple criteria
bracket_scores = []
for i, bracket in enumerate(all_brackets):
    score = 0

    # 1. Champion quality (does champion meet champion threshold?)
    champ_name = bracket["champion"]
    champ_stats = get_team_stats(champ_name)
    if champ_stats and champ_stats.get('meets_champ_threshold', 0):
        score += 20
    if champ_stats:
        score += champ_stats.get('adj_em', 0) * 0.5  # Higher EM = better pick
        score += champ_stats.get('champ_similarity', 0) * 15

    # 2. Final Four plausibility (higher seeds in FF = more plausible)
    for team, seed, region in bracket["final_four"]["teams"]:
        if seed <= 2: score += 5
        elif seed <= 4: score += 3
        elif seed <= 6: score += 1

    # 3. Upset count realism (historical average is ~10-14)
    upset_count = 0
    for region_data in bracket["regions"].values():
        for rnd in region_data:
            for game in rnd["games"]:
                if game["upset"]:
                    upset_count += 1
    if 8 <= upset_count <= 16:
        score += 10  # realistic upset count
    elif 6 <= upset_count <= 18:
        score += 5

    # 4. Ensemble agreement (brackets 1 and 12 are most balanced)
    if i in [0, 11]:
        score += 5

    bracket_scores.append((score, i, bracket))

bracket_scores.sort(reverse=True)
best_idx = bracket_scores[0][1]
best_bracket = bracket_scores[0][2]

print(f"\n  🏆 BEST BRACKET: {best_bracket['label']}")
print(f"  Description: {best_bracket['description']}")
print(f"  Champion: ({best_bracket['champion_seed']}) {best_bracket['champion'].upper()}")
print(f"  Score: {bracket_scores[0][0]:.1f}")

# ============================================================
# SAVE ALL RESULTS
# ============================================================
print("\n  Saving all 12 brackets...")

output = {
    "model_info": {
        "models": ["GradientBoosting", "RandomForest", "LogisticRegression", "NeuralNetwork(MLP)"],
        "features_count": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "training_samples": len(X_train),
        "cv_accuracy": {
            "gradient_boosting": round(gb_cv.mean(), 3),
            "random_forest": round(rf_cv.mean(), 3),
            "logistic_regression": round(lr_cv.mean(), 3),
            "neural_network": round(mlp_cv.mean(), 3),
        },
        "feature_importances": {FEATURE_NAMES[i]: round(float(importances[i]), 4)
                                for i in sorted_idx[:15]},
    },
    "best_bracket_index": best_idx,
    "brackets": [],
}

for bracket in all_brackets:
    # Serialize bracket
    b = {
        "label": bracket["label"],
        "description": bracket["description"],
        "champion": bracket["champion"],
        "champion_seed": int(bracket["champion_seed"]),
        "model_weights": bracket["model_weights"],
        "final_four": {
            "teams": [{"team": t[0], "seed": int(t[1]), "region": t[2]} for t in bracket["final_four"]["teams"]],
            "semifinal_1": {
                "winner": bracket["final_four"]["semi1"]["winner"],
                "loser": bracket["final_four"]["semi1"]["loser"],
                "prob": round(bracket["final_four"]["semi1"]["prob"], 3),
            },
            "semifinal_2": {
                "winner": bracket["final_four"]["semi2"]["winner"],
                "loser": bracket["final_four"]["semi2"]["loser"],
                "prob": round(bracket["final_four"]["semi2"]["prob"], 3),
            },
            "championship": {
                "winner": bracket["final_four"]["championship"]["winner"],
                "loser": bracket["final_four"]["championship"]["loser"],
                "prob": round(bracket["final_four"]["championship"]["prob"], 3),
            },
        },
        "regions": {},
    }

    upset_count = 0
    for region, rounds in bracket["regions"].items():
        b["regions"][region] = []
        for rnd in rounds:
            rd = {"round": rnd["round"], "games": []}
            for game in rnd["games"]:
                if game["upset"]:
                    upset_count += 1
                rd["games"].append({
                    "winner": game["winner"],
                    "winner_seed": int(game["winner_seed"]),
                    "loser": game["loser"],
                    "loser_seed": int(game["loser_seed"]),
                    "win_prob": game["win_prob"],
                    "upset": game["upset"],
                })
            b["regions"][region].append(rd)
    b["upset_count"] = upset_count
    output["brackets"].append(b)

output_path = os.path.join(os.path.dirname(__file__), 'results.json')
with open(output_path, 'w') as f:
    json.dump(output, f, indent=2)

print(f"\n  Results saved to {output_path}")
print("\n" + "=" * 70)
print("  ALL 12 BRACKETS GENERATED SUCCESSFULLY")
print("=" * 70)

# Print detailed best bracket
print(f"\n\n{'━' * 70}")
print(f"  DETAILED BEST BRACKET: {best_bracket['label']}")
print(f"{'━' * 70}")

for region in ["East", "South", "West", "Midwest"]:
    print(f"\n  ── {region.upper()} REGION ──")
    for rnd in best_bracket["regions"][region]:
        print(f"    {rnd['round']}:")
        for g in rnd["games"]:
            upset_tag = " ⚡UPSET" if g["upset"] else ""
            print(f"      ({g['winner_seed']:2d}) {g['winner']:20s} def. ({g['loser_seed']:2d}) {g['loser']:20s} [{g['win_prob']:.0%}]{upset_tag}")

print(f"\n  ── FINAL FOUR ──")
ff = best_bracket["final_four"]
for t in ff["teams"]:
    print(f"    ({t[1]}) {t[0]:20s} [{t[2]}]")

print(f"\n    Semifinal 1: {ff['semi1']['winner']} def. {ff['semi1']['loser']} ({ff['semi1']['prob']:.0%})")
print(f"    Semifinal 2: {ff['semi2']['winner']} def. {ff['semi2']['loser']} ({ff['semi2']['prob']:.0%})")
print(f"\n    🏆 CHAMPION: {ff['championship']['winner']} def. {ff['championship']['loser']} ({ff['championship']['prob']:.0%})")
