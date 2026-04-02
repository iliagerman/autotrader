"""
Live dashboard for the AutoResearch ratchet loop.

Supports both daily and intraday trading systems.
Displays:
  - Current best model metrics for each system
  - Experiment history (kept/discarded)
  - Net profit progression chart (ASCII)
  - Paper trading log (if bot is running)

Usage:
  python dashboard.py              # Auto-refresh every 5 seconds
  python dashboard.py --once       # Print once and exit
  python dashboard.py --system intraday  # Show only intraday
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

PROJECT_ROOT = Path(__file__).parent
SYSTEMS = {
    "daily": {
        "results": PROJECT_ROOT / "daily" / "results.tsv",
        "label": "Daily (10AM→3PM)",
    },
    "intraday": {
        "results": PROJECT_ROOT / "intraday" / "results.tsv",
        "label": "Intraday (1-Hour)",
    },
}
TRADE_LOG = PROJECT_ROOT / "bot" / "trade_log.csv"

console = Console()


def load_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path) as f:
        lines = f.readlines()
    if len(lines) < 2:
        return []
    headers = lines[0].strip().split("\t")
    for line in lines[1:]:
        if not line.strip():
            continue
        vals = line.strip().split("\t")
        row = {}
        for i, h in enumerate(headers):
            row[h] = vals[i] if i < len(vals) else ""
        rows.append(row)
    return rows


def load_trade_log() -> list[dict]:
    if not TRADE_LOG.exists():
        return []
    with open(TRADE_LOG) as f:
        return list(csv.DictReader(f))


def _is_kept(r: dict) -> bool:
    return r.get("status") in ("keep", "kept", "better", "baseline")


def _get_score(r: dict) -> float:
    return float(r.get("score", r.get("net_profit", 0)))


def build_system_panel(key: str, label: str, results: list[dict]) -> Panel:
    kept = [r for r in results if _is_kept(r)]
    discarded = [r for r in results if not _is_kept(r)]

    best_row = None
    best_score = -999
    for r in kept:
        s = _get_score(r)
        if s > best_score:
            best_score = s
            best_row = r

    text = Text()
    text.append(f"{label}\n", style="bold cyan")
    text.append(f"Experiments: {len(results)}  ")
    text.append(f"Kept: {len(kept)}", style="green")
    text.append("  ")
    text.append(f"Discarded: {len(discarded)}\n", style="red")
    text.append("\n")

    if best_row:
        profit = float(best_row.get("net_profit", 0))
        sharpe = float(best_row.get("sharpe", 0))
        win_rate = float(best_row.get("win_rate", 0))
        score = _get_score(best_row)
        profit_style = "bold green" if profit > 0 else "bold red"
        text.append("  Score:       ", style="dim")
        text.append(f"{score:.1f}\n", style="bold white")
        text.append("  Net Profit:  ", style="dim")
        text.append(f"${profit:,.2f}\n", style=profit_style)
        text.append(f"  Sharpe:      {sharpe:.2f}\n", style="dim")
        text.append(f"  Win Rate:    {win_rate:.1%}\n", style="dim")
        text.append(f"  Trades:      {best_row.get('num_trades', 'N/A')}\n", style="dim")
        text.append(f"  Best:        {best_row.get('description', 'N/A')}\n", style="dim")
    else:
        text.append("No successful experiments yet.\n", style="dim")

    return Panel(text, title=key.upper(), border_style="cyan")


def build_experiments_table(results: list[dict], title: str) -> Panel:
    table = Table(show_header=True, header_style="bold", expand=True, padding=(0, 1))
    table.add_column("#", width=6, justify="right")
    table.add_column("Status", width=8)
    table.add_column("Score", width=8, justify="right")
    table.add_column("Profit", width=10, justify="right")
    table.add_column("Win%", width=6, justify="right")
    table.add_column("Trades", width=6, justify="right")
    table.add_column("Description", ratio=1)

    for r in results[-20:]:
        status = r.get("status", "")
        if _is_kept(r):
            label = "📊 BASE" if status == "baseline" else "✅ KEEP"
            status_text = Text(label, style="bold green")
        else:
            status_text = Text("❌ DROP", style="red")

        score = _get_score(r)
        profit = float(r.get("net_profit", 0))
        profit_text = Text(f"${profit:,.0f}", style="green" if profit > 0 else "red")
        win_rate = float(r.get("win_rate", 0))
        win_text = Text(f"{win_rate:.0%}", style="green" if win_rate > 0.55 else "white")

        table.add_row(
            r.get("experiment", "?"),
            status_text,
            f"{score:.1f}",
            profit_text,
            win_text,
            r.get("num_trades", ""),
            Text(r.get("description", "")[:50], style="dim"),
        )

    return Panel(table, title=title, border_style="blue")


def build_profit_chart(results: list[dict], title: str) -> Panel:
    kept = [r for r in results if _is_kept(r)]
    if not kept:
        return Panel(Text("No kept experiments yet.", style="dim"), title=title, border_style="green")

    profits = [float(r.get("net_profit", 0)) for r in kept]
    if len(profits) < 2:
        return Panel(Text(f"Baseline: ${profits[0]:,.2f}", style="green"), title=title, border_style="green")

    min_p = min(profits)
    max_p = max(profits)
    chart_height = 8
    range_p = max_p - min_p if max_p != min_p else 1

    lines = []
    for row in range(chart_height - 1, -1, -1):
        threshold = min_p + (row / (chart_height - 1)) * range_p
        line = ""
        for p in profits:
            line += "█" if p >= threshold else " "
            line += " "
        price_label = f"${threshold:>8,.0f}"
        lines.append(f"{price_label} │{line}")

    x_axis = "         └" + "─" * (len(lines[0]) - 10)
    lines.append(x_axis)

    text = Text()
    for line in lines:
        text.append(line + "\n")

    return Panel(text, title=f"{title} (${min_p:,.0f} → ${max_p:,.0f})", border_style="green")


def build_trade_log_panel() -> Panel:
    trades = load_trade_log()
    if not trades:
        return Panel(
            Text("No paper trades yet. Run: python -m bot.trader", style="dim"),
            title="Paper Trading Log",
            border_style="magenta",
        )

    table = Table(show_header=True, header_style="bold", expand=True, padding=(0, 1))
    table.add_column("Date", width=12)
    table.add_column("Dir", width=5)
    table.add_column("Symbol", width=20)
    table.add_column("P&L", width=10, justify="right")

    total_pnl = 0.0
    for t in trades[-10:]:
        pnl = float(t.get("exit_pnl", 0))
        total_pnl += pnl
        pnl_style = "green" if pnl > 0 else ("red" if pnl < 0 else "dim")
        direction = t.get("direction", "?")
        dir_style = "green" if direction == "CALL" else "red"
        table.add_row(
            t.get("date", "")[:10],
            Text(direction, style=dir_style),
            t.get("symbol", ""),
            Text(f"${pnl:,.2f}", style=pnl_style),
        )

    total_style = "bold green" if total_pnl > 0 else "bold red"
    table.add_row("", "", Text("TOTAL", style="bold"), Text(f"${total_pnl:,.2f}", style=total_style))

    return Panel(table, title=f"Paper Trading ({len(trades)} trades)", border_style="magenta")


def build_dashboard(system_filter: str | None = None) -> Layout:
    active = {k: v for k, v in SYSTEMS.items() if system_filter is None or k == system_filter}

    layout = Layout()

    if len(active) == 2:
        layout.split_column(
            Layout(name="summaries", size=12),
            Layout(name="daily_exp", size=14),
            Layout(name="intraday_exp", size=14),
            Layout(name="bottom", size=14),
        )

        daily_results = load_results(active["daily"]["results"])
        intraday_results = load_results(active["intraday"]["results"])

        layout["summaries"].split_row(
            Layout(build_system_panel("daily", active["daily"]["label"], daily_results)),
            Layout(build_system_panel("intraday", active["intraday"]["label"], intraday_results)),
        )
        layout["daily_exp"].update(build_experiments_table(daily_results, "Daily Experiments"))
        layout["intraday_exp"].update(build_experiments_table(intraday_results, "Intraday Experiments"))
        layout["bottom"].update(build_trade_log_panel())
    else:
        key = list(active.keys())[0]
        results = load_results(active[key]["results"])

        layout.split_column(
            Layout(name="top", size=12),
            Layout(name="middle", size=16),
            Layout(name="bottom", size=14),
        )
        layout["top"].split_row(
            Layout(build_system_panel(key, active[key]["label"], results)),
            Layout(build_profit_chart(results, f"{key.title()} Profit")),
        )
        layout["middle"].update(build_experiments_table(results, f"{key.title()} Experiments"))
        layout["bottom"].update(build_trade_log_panel())

    return layout


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoResearch Live Dashboard")
    parser.add_argument("--once", action="store_true", help="Print once and exit")
    parser.add_argument("--interval", type=int, default=5, help="Refresh interval in seconds")
    parser.add_argument("--system", choices=["daily", "intraday"], default=None, help="Show only one system")
    args = parser.parse_args()

    if args.once:
        console.print(build_dashboard(args.system))
        return

    console.print("[bold cyan]AutoResearch Dashboard[/] — refreshing every %ds. Press Ctrl+C to stop.\n" % args.interval)

    try:
        with Live(build_dashboard(args.system), console=console, refresh_per_second=0.5, screen=True) as live:
            while True:
                time.sleep(args.interval)
                live.update(build_dashboard(args.system))
    except KeyboardInterrupt:
        console.print("\n[dim]Dashboard stopped.[/]")


if __name__ == "__main__":
    main()
