from pathlib import Path

# Directory Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"

# File paths
TRAINING_DATA_PATH = DATA_DIR / "full_dataset.csv"
CURRENT_STATS_PATH = DATA_DIR / "current_team_stats.csv"
MODEL_PATH = MODEL_DIR / "linear_regression.joblib"

# Model Features
FEATURES = [
    "team1_adjoe",
    "team1_adjde",
    "team1_adjt",
    "team1_homefield",
    "team2_adjoe",
    "team2_adjde",
    "team2_adjt",
    "team2_homefield"
]

# Model targets
TARGETS = [
    "team1_score",
    "team2_score"
]

# Training configuration
MIN_GAMES_PLAYED = 5
TRAINING_SEASONS = [2024, 2025]
TEST_SEASON = 2026