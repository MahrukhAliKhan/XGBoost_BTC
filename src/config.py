from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    ticker: str = "BTC-USD"
    period: str = "2y"
    interval: str = "1d"
    min_history: int = 250  # Increased for EMA200 and other long-window features
    target_horizon: int = 1  # 1 day = 24h with 1d interval
    artifacts_dir: Path = Path("artifacts")
    model_path: Path = artifacts_dir / "xgb_model.joblib"
    feature_path: Path = artifacts_dir / "feature_columns.txt"
    metrics_path: Path = artifacts_dir / "metrics.json"


settings = Settings()

