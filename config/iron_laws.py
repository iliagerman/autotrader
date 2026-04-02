"""
Iron Laws — hard risk constraints enforced at code level.

These are NEVER overridden by the agent. They protect the bankroll.
The agent's train.py can set STRICTER limits, but never looser.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class IronLaws:
    # Position sizing
    max_position_pct: float = 0.12  # Half-Kelly for intraday (~54% win rate)
    max_deployed_pct: float = 0.36  # Max 36% of bankroll deployed at once
    max_position_dollars: float = 2400.0  # Hard cap per trade ($2400)

    # Stop loss / take profit
    stop_loss_pct: float = -0.50  # Exit if option loses 50% of value
    take_profit_pct: float = 1.00  # Exit if option gains 100% of value

    # Timing
    no_trade_before: str = "10:00"  # No trades in first 30 min (too noisy)
    close_all_by: str = "15:30"  # Close everything by 3:30 PM ET
    no_trade_on_fomc: bool = True  # Skip FOMC announcement days

    # Daily limits
    max_trades_per_day: int = 3  # Max 3 trades per day
    max_daily_loss_pct: float = -0.05  # Stop trading if down 5% for the day

    # Options-specific
    min_option_volume: int = 100  # Minimum daily volume for the option
    max_bid_ask_spread_pct: float = 0.05  # Max 5% bid-ask spread relative to mid
    min_days_to_expiry: int = 0  # 0DTE is allowed (SPY options)
    max_days_to_expiry: int = 5  # Max 5 days to expiry (short-dated)

    # Confidence
    min_confidence: float = 0.10  # Minimum model confidence to trade

    def validate_position_size(
        self, position_dollars: float, bankroll: float
    ) -> tuple[bool, str]:
        if position_dollars > self.max_position_dollars:
            return False, f"Position ${position_dollars:.0f} exceeds max ${self.max_position_dollars:.0f}"
        if position_dollars / bankroll > self.max_position_pct:
            return False, f"Position {position_dollars / bankroll:.1%} exceeds max {self.max_position_pct:.1%} of bankroll"
        return True, "OK"

    def validate_total_exposure(
        self, total_deployed: float, bankroll: float
    ) -> tuple[bool, str]:
        if total_deployed / bankroll > self.max_deployed_pct:
            return False, f"Total deployed {total_deployed / bankroll:.1%} exceeds max {self.max_deployed_pct:.1%}"
        return True, "OK"

    def validate_daily_loss(
        self, daily_pnl: float, bankroll: float
    ) -> tuple[bool, str]:
        if daily_pnl / bankroll < self.max_daily_loss_pct:
            return False, f"Daily loss {daily_pnl / bankroll:.1%} exceeds limit {self.max_daily_loss_pct:.1%}"
        return True, "OK"


IRON_LAWS = IronLaws()
