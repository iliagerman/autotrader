"""
Project-wide settings. Loaded from .env file + sensible defaults.

For Alpaca API keys:
  1. Go to https://app.alpaca.markets/
  2. Sign up for free (paper trading account)
  3. Go to API Keys → Generate New Key
  4. Copy API Key and Secret Key into .env file
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_TSV = PROJECT_ROOT / "results.tsv"


@dataclass(frozen=True)
class AlpacaSettings:
    api_key: str = field(default_factory=lambda: os.getenv("ALPACA_API_KEY", ""))
    secret_key: str = field(default_factory=lambda: os.getenv("ALPACA_SECRET_KEY", ""))
    environment: str = field(
        default_factory=lambda: os.getenv("ALPACA_ENVIRONMENT", "paper")
    )

    @property
    def base_url(self) -> str:
        if self.environment == "live":
            return "https://api.alpaca.markets"
        return "https://paper-api.alpaca.markets"

    @property
    def data_url(self) -> str:
        return "https://data.alpaca.markets"

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.secret_key)


@dataclass(frozen=True)
class PolygonSettings:
    """Polygon.io API — historical SPY option chain for realistic backtests."""
    api_key: str = field(default_factory=lambda: os.getenv("POLYGON_API_KEY", ""))

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)


@dataclass(frozen=True)
class ModelSettings:
    # Target instrument
    symbol: str = "SPY"

    # Trading session times (ET)
    entry_time: str = "10:00"  # Wait 30 min after open for noise to settle
    exit_time: str = "15:00"  # Close by 3 PM, well before market close
    hard_cutoff: str = "15:30"  # Absolute latest to close everything

    # Data parameters
    lookback_days: int = 252 * 3  # 3 years of trading days
    bar_timeframe: str = "15Min"  # 15-minute candles for feature computation
    sequence_length: int = 60  # 60 bars of context for the model

    # Walk-forward split (using yfinance 10+ year history)
    train_end: str = "2024-07-01"  # Train: 2015-01 to 2024-06 (~9.5 years)
    val_end: str = "2025-07-01"  # Validate: 2024-07 to 2025-06 (~12 months)
    # Test: 2025-07 onwards (~9 months)


@dataclass(frozen=True)
class RatchetSettings:
    # AutoResearch ratchet parameters
    time_budget_seconds: int = 300  # 5 minutes per experiment
    min_improvement: float = 5.0  # Minimum $5 improvement to keep
    max_experiments: int = 100  # Max experiments per session


@dataclass(frozen=True)
class HardwareSettings:
    # M1 Mac GPU acceleration
    device: str = "mps"  # Apple Silicon Metal Performance Shaders
    # XGBoost uses 'cpu' but benefits from M1's unified memory
    xgb_device: str = "cpu"
    n_jobs: int = -1  # Use all cores


# Singleton instances
ALPACA = AlpacaSettings()

# Intraday account (separate Alpaca credentials)
ALPACA_INTRADAY = AlpacaSettings(
    api_key=os.getenv("INTRA_ALPACA_API_KEY", ""),
    secret_key=os.getenv("INTRA_ALPACA_SECRET_KEY", ""),
)

POLYGON = PolygonSettings()

MODEL = ModelSettings()
RATCHET = RatchetSettings()
HARDWARE = HardwareSettings()
