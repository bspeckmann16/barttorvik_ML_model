import joblib
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.config import (
    TRAINING_DATA_PATH,
    MODEL_PATH,
    FEATURES,
    TARGETS,
    MIN_GAMES_PLAYED,
    TRAINING_SEASONS,
    TEST_SEASON
)

def load_training_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, filter, and split historical game data by season."""

    df = pd.read_csv(TRAINING_DATA_PATH)
    df = df.dropna()
    df = df[
        (df["team1_games_played"] >= MIN_GAMES_PLAYED)
        & (df["team2_games_played"] >= MIN_GAMES_PLAYED)
    ]
    development = df[df["season"].isin(TRAINING_SEASONS)].copy()
    test = df[df["season"] == TEST_SEASON].copy()

    if development.empty or test.empty:
        raise ValueError("Training or testing dataset is empty.")

    return development, test

def train_model(development: pd.DataFrame) -> LinearRegression:
    """Train a linear regression model to predict both teams' scores."""
    
    model = LinearRegression()
    model.fit(development[FEATURES], development[TARGETS])

    return model

def evaluate_model(model: LinearRegression, test: pd.DataFrame) -> dict[str, float]:
    """Evaluate predicted scores and scoring margins."""

    y_true = test[TARGETS].to_numpy()
    y_pred = model.predict(test[FEATURES])
    actual_margin = y_true[:, 0] - y_true[:, 1]
    predicted_margin = y_pred[:, 0] - y_pred[:, 1]

    return {
        "team1_mae": mean_absolute_error(y_true[:, 0], y_pred[:, 0]),
        "team1_rmse": root_mean_squared_error(y_true[:, 0], y_pred[:, 0]),
        "team2_mae": mean_absolute_error(y_true[:, 1], y_pred[:, 1]),
        "team2_rmse": root_mean_squared_error(y_true[:, 1], y_pred[:, 1]),
        "margin_mae": mean_absolute_error(actual_margin, predicted_margin),
        "margin_rmse": root_mean_squared_error(actual_margin, predicted_margin)
    }

def save_model(model: LinearRegression) -> None:
    """Save the trained model to disk."""

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

def main() -> None:
    """Run the complete model training pipeline."""

    print("Loading training data...")
    development, test = load_training_data()
    
    print(f"Training games: {len(development):,}")
    print(f"Testing games: {len(test):,}")
    
    print("Training model...")
    model = train_model(development)

    print("Evaluating model...")
    results = evaluate_model(model, test)

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    print("Saving model...")
    save_model(model)

    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    main()