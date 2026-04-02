"""
Web dashboard for AutoResearch loop monitoring.

Supports both daily and intraday trading systems.
Auto-refreshes every 5 seconds. Shows:
  - Current best model metrics for each system
  - Experiment history with keep/discard status
  - Score progression chart
  - Paper trading log

Usage:
  python web_dashboard.py           # Start on http://localhost:5050
  python web_dashboard.py --port 8080
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from flask import Flask, Response

PROJECT_ROOT = Path(__file__).parent
SYSTEMS = {
    "daily": {
        "results": PROJECT_ROOT / "daily" / "results.tsv",
        "metrics": PROJECT_ROOT / "daily" / "latest_metrics.json",
        "label": "Daily (10AM→3PM)",
    },
    "intraday": {
        "results": PROJECT_ROOT / "intraday" / "results.tsv",
        "metrics": PROJECT_ROOT / "intraday" / "latest_metrics.json",
        "label": "Intraday (1-Hour)",
    },
}
TRADE_LOG = PROJECT_ROOT / "bot" / "trade_log.csv"

app = Flask(__name__)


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


def load_paper_trades() -> list[dict]:
    if not TRADE_LOG.exists():
        return []
    with open(TRADE_LOG) as f:
        return list(csv.DictReader(f))


def load_metrics(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def safe_float(val, default=0.0) -> float:
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


@app.route("/")
def index() -> str:
    return HTML_TEMPLATE


@app.route("/api/data")
def api_data() -> Response:
    systems = {}
    for key, cfg in SYSTEMS.items():
        results = load_results(cfg["results"])
        metrics = load_metrics(cfg["metrics"])
        kept = [r for r in results if r.get("status") in ("keep", "kept", "better", "baseline")]
        discarded = [r for r in results if r.get("status") in ("discard", "worse", "same", "reverted")]

        best_row = None
        if kept:
            best_score = -999
            for r in kept:
                s = safe_float(r.get("score", r.get("net_profit", 0)))
                if s > best_score:
                    best_score = s
                    best_row = r

        systems[key] = {
            "label": cfg["label"],
            "summary": {
                "total": len(results),
                "kept": len(kept),
                "discarded": len(discarded),
                "best": best_row or {},
            },
            "metrics": metrics,
            "experiments": results[-30:],
            "score_history": [
                {
                    "exp": r.get("experiment", ""),
                    "score": safe_float(r.get("score", r.get("net_profit", 0))),
                    "status": r.get("status", ""),
                }
                for r in results
            ],
        }

    paper = load_paper_trades()
    data = {
        "systems": systems,
        "paper_trades": paper[-20:],
    }
    return Response(json.dumps(data), mimetype="application/json")


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AutoResearch Dashboard</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, monospace; background: #0d1117; color: #c9d1d9; }
  .header { padding: 12px 16px; background: #161b22; border-bottom: 1px solid #30363d; display: flex; justify-content: space-between; align-items: center; }
  .header h1 { font-size: 18px; color: #f0f6fc; }
  .header .status { font-size: 12px; color: #8b949e; }
  .tabs { display: flex; gap: 0; padding: 0 12px; background: #161b22; border-bottom: 1px solid #30363d; }
  .tab { padding: 10px 20px; cursor: pointer; font-size: 14px; color: #8b949e; border-bottom: 2px solid transparent; }
  .tab:hover { color: #c9d1d9; }
  .tab.active { color: #f0f6fc; border-bottom-color: #f78166; }
  .tab-content { display: none; }
  .tab-content.active { display: block; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; padding: 12px; max-width: 1400px; margin: 0 auto; }
  .full-width { grid-column: 1 / -1; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; }
  .card h2 { font-size: 14px; color: #8b949e; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 12px; }
  .metric { display: inline-block; margin-right: 24px; margin-bottom: 8px; }
  .metric .value { font-size: 28px; font-weight: bold; }
  .metric .label { font-size: 11px; color: #8b949e; }
  .green { color: #3fb950; }
  .red { color: #f85149; }
  .yellow { color: #d29922; }
  .dim { color: #8b949e; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th { text-align: left; padding: 6px 8px; border-bottom: 1px solid #30363d; color: #8b949e; font-weight: 600; }
  td { padding: 5px 8px; border-bottom: 1px solid #21262d; }
  tr:hover { background: #1c2128; }
  .badge { padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 600; }
  .badge-keep { background: #238636; color: #fff; }
  .badge-drop { background: #da3633; color: #fff; }
  .badge-base { background: #1f6feb; color: #fff; }
  .chart-bar { height: 20px; border-radius: 3px; display: inline-block; min-width: 2px; }
  .pnl-pos { color: #3fb950; }
  .pnl-neg { color: #f85149; }
  .chart-container { display: flex; align-items: flex-end; gap: 3px; height: 180px; padding-top: 20px; }
  .chart-col { display: flex; flex-direction: column; align-items: center; flex: 1; }
  .chart-label { font-size: 9px; color: #8b949e; margin-top: 4px; writing-mode: vertical-rl; max-height: 60px; overflow: hidden; }
</style>
</head>
<body>
<div class="header">
  <h1>AutoResearch Dashboard</h1>
  <div class="status">Auto-refresh: 5s | <span id="last-update"></span></div>
</div>

<div class="tabs" id="tabs"></div>
<div id="tab-contents"></div>

<!-- Paper Trading (always visible) -->
<div class="grid" style="max-width:1400px;margin:0 auto;">
  <div class="card full-width">
    <h2>Paper Trading (Live)</h2>
    <div id="paper-trades"></div>
  </div>
</div>

<script>
function formatPnl(val) {
  const n = parseFloat(val);
  if (isNaN(n)) return '$0.00';
  const cls = n >= 0 ? 'pnl-pos' : 'pnl-neg';
  const sign = n >= 0 ? '+' : '';
  return `<span class="${cls}">${sign}$${n.toFixed(2)}</span>`;
}

function statusBadge(status) {
  const keepStatuses = ['keep', 'kept', 'better', 'baseline'];
  const dropStatuses = ['discard', 'worse', 'reverted'];
  if (keepStatuses.includes(status)) {
    const label = status === 'baseline' ? 'BASE' : 'KEEP';
    const cls = status === 'baseline' ? 'badge-base' : 'badge-keep';
    return `<span class="badge ${cls}">${label}</span>`;
  }
  if (dropStatuses.includes(status)) {
    return `<span class="badge badge-drop">DROP</span>`;
  }
  return `<span class="badge">${status}</span>`;
}

let activeTab = null;

function switchTab(key) {
  activeTab = key;
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.key === key));
  document.querySelectorAll('.tab-content').forEach(c => c.classList.toggle('active', c.dataset.key === key));
}

function renderSystem(key, sys) {
  const s = sys.summary;
  const b = s.best || {};
  const m = sys.metrics || {};
  const unseen = m.unseen_test || {};
  const cv = m.cross_validation || {};
  const fi = m.feature_importances || [];
  const wr = parseFloat(b.win_rate || 0);
  const wrClass = wr >= 0.7 ? 'green' : wr >= 0.5 ? 'yellow' : 'red';
  const score = parseFloat(b.score || b.net_profit || 0);
  const profit = parseFloat(b.net_profit || 0);
  const sharpe = parseFloat(b.sharpe || 0);

  // Unseen test metrics section
  let unseenHtml = '<div class="dim">Run train.py to generate metrics</div>';
  if (unseen.net_profit !== undefined) {
    const uProfit = parseFloat(unseen.net_profit || 0);
    const uWr = parseFloat(unseen.win_rate || 0);
    const uWrClass = uWr >= 0.7 ? 'green' : uWr >= 0.5 ? 'yellow' : 'red';
    const uSharpe = parseFloat(unseen.sharpe_ratio || 0);
    const uDd = parseFloat(unseen.max_drawdown || 0);
    const winDays = unseen.winning_days || '?';
    const totalDays = unseen.total_days || '?';
    const avgDaily = parseFloat(unseen.avg_daily_pnl || 0);
    unseenHtml = `
      <div class="metric"><div class="value ${uProfit >= 0 ? 'green' : 'red'}">$${uProfit.toFixed(0)}</div><div class="label">Net Profit</div></div>
      <div class="metric"><div class="value ${uWrClass}">${(uWr * 100).toFixed(0)}%</div><div class="label">Win Rate</div></div>
      <div class="metric"><div class="value">${unseen.num_trades || 0}</div><div class="label">Trades</div></div>
      <div class="metric"><div class="value">${uSharpe.toFixed(2)}</div><div class="label">Sharpe</div></div>
      <br>
      <div class="metric"><div class="value">${uDd.toFixed(1)}%</div><div class="label">Max Drawdown</div></div>
      <div class="metric"><div class="value">${winDays}/${totalDays}</div><div class="label">Winning Days</div></div>
      <div class="metric"><div class="value ${avgDaily >= 0 ? 'green' : 'red'}">$${avgDaily.toFixed(0)}</div><div class="label">Avg Daily P&L</div></div>
    `;
  }

  // CV metrics section
  let cvHtml = '';
  if (cv.avg_profit !== undefined) {
    cvHtml = `
      <div style="margin-top:8px;font-size:12px;color:#8b949e">
        CV Avg Profit: $${parseFloat(cv.avg_profit||0).toFixed(0)} |
        CV Sharpe: ${parseFloat(cv.avg_sharpe||0).toFixed(2)} |
        CV Win: ${(parseFloat(cv.avg_win_rate||0)*100).toFixed(0)}% |
        Folds: ${cv.profitable_folds || '?'} |
        Trades/day: ${parseFloat(cv.trades_per_day||0).toFixed(1)}
      </div>`;
  }

  // Feature importance
  let fiHtml = '';
  if (fi.length > 0) {
    const maxImp = fi[0].importance;
    fiHtml = fi.slice(0, 8).map(f => {
      const pct = (f.importance / maxImp * 100).toFixed(0);
      return `<div style="display:flex;align-items:center;gap:6px;margin-bottom:2px">
        <span style="width:120px;font-size:11px;color:#8b949e;text-align:right">${f.name}</span>
        <div style="flex:1;background:#21262d;border-radius:2px;height:14px">
          <div style="width:${pct}%;background:#238636;height:100%;border-radius:2px"></div>
        </div>
        <span style="font-size:11px;width:40px">${f.importance}</span>
      </div>`;
    }).join('');
  }

  let html = `<div class="grid">
    <div class="card">
      <h2>Experiment Summary</h2>
      <div class="metric"><div class="value">${score.toFixed(1)}</div><div class="label">Best Score</div></div>
      <div class="metric"><div class="value green">${s.kept}</div><div class="label">Kept</div></div>
      <div class="metric"><div class="value red">${s.discarded}</div><div class="label">Discarded</div></div>
      <div class="metric"><div class="value">${s.total}</div><div class="label">Total</div></div>
      <div style="margin-top:8px;font-size:12px;color:#8b949e">Best: ${b.description || 'N/A'}</div>
      ${cvHtml}
    </div>
    <div class="card">
      <h2>Unseen Test Performance</h2>
      ${unseenHtml}
    </div>
    <div class="card">
      <h2>Score Progression</h2>
      <div id="chart-${key}"></div>
    </div>
    <div class="card">
      <h2>Feature Importance</h2>
      ${fiHtml || '<div class="dim">Run train.py to generate</div>'}
    </div>
    <div class="card full-width">
      <h2>Experiment History</h2>
      <div style="max-height:400px;overflow-y:auto;">
        <table><thead><tr><th>#</th><th>Status</th><th>Score</th><th>Profit</th><th>Win%</th><th>Trades</th><th>Description</th></tr></thead>
        <tbody id="exp-${key}"></tbody></table>
      </div>
    </div>
  </div>`;
  return html;
}

function update() {
  fetch('/api/data')
    .then(r => r.json())
    .then(data => {
      document.getElementById('last-update').textContent = new Date().toLocaleTimeString();

      const tabsEl = document.getElementById('tabs');
      const contentsEl = document.getElementById('tab-contents');
      const keys = Object.keys(data.systems);

      // Build tabs if needed
      if (!activeTab) {
        activeTab = keys[0];
        tabsEl.innerHTML = keys.map(k =>
          `<div class="tab${k === activeTab ? ' active' : ''}" data-key="${k}" onclick="switchTab('${k}')">${data.systems[k].label}</div>`
        ).join('');
        contentsEl.innerHTML = keys.map(k =>
          `<div class="tab-content${k === activeTab ? ' active' : ''}" data-key="${k}" id="sys-${k}"></div>`
        ).join('');
      }

      // Render each system
      keys.forEach(key => {
        const sys = data.systems[key];
        document.getElementById(`sys-${key}`).innerHTML = renderSystem(key, sys);

        // Chart
        const scores = sys.score_history || [];
        if (scores.length > 0) {
          const vals = scores.map(s => s.score);
          const maxS = Math.max(...vals);
          const minS = Math.min(...vals.map(v => Math.max(0, v)));
          const range = maxS - minS || 1;
          let chartHtml = '<div class="chart-container">';
          scores.slice(-50).forEach(s => {
            const h = Math.max(4, ((s.score - minS) / range) * 160);
            const isKept = ['keep','kept','better','baseline'].includes(s.status);
            const color = isKept ? '#238636' : '#da3633';
            chartHtml += `<div class="chart-col"><div class="chart-bar" style="height:${h}px;width:100%;background:${color}" title="${s.exp}: ${s.score.toFixed(1)}"></div><div class="chart-label">${s.exp}</div></div>`;
          });
          chartHtml += '</div>';
          const chartEl = document.getElementById(`chart-${key}`);
          if (chartEl) chartEl.innerHTML = chartHtml;
        }

        // Experiments table
        const tbody = document.getElementById(`exp-${key}`);
        if (tbody) {
          tbody.innerHTML = '';
          (sys.experiments || []).slice().reverse().forEach(e => {
            const wr = parseFloat(e.win_rate || 0);
            const wrClass = wr >= 0.7 ? 'green' : wr >= 0.5 ? 'yellow' : 'red';
            const score = parseFloat(e.score || e.net_profit || 0);
            tbody.innerHTML += `<tr>
              <td>${e.experiment || ''}</td>
              <td>${statusBadge(e.status)}</td>
              <td>${score.toFixed(1)}</td>
              <td>${formatPnl(e.net_profit || 0)}</td>
              <td class="${wrClass}">${(wr * 100).toFixed(0)}%</td>
              <td>${e.num_trades || ''}</td>
              <td class="dim">${(e.description || '').slice(0, 80)}</td>
            </tr>`;
          });
        }
      });

      // Paper trades
      const paperDiv = document.getElementById('paper-trades');
      if (!data.paper_trades || data.paper_trades.length === 0) {
        paperDiv.innerHTML = '<div class="dim">No paper trades yet. Run: python -m bot.trader</div>';
      } else {
        let html = '<table><thead><tr><th>Date</th><th>Dir</th><th>Symbol</th><th>P&L</th></tr></thead><tbody>';
        data.paper_trades.forEach(t => {
          html += `<tr><td>${(t.date||'').slice(0,10)}</td><td>${t.direction}</td><td class="dim">${t.symbol||''}</td><td>${formatPnl(t.exit_pnl)}</td></tr>`;
        });
        html += '</tbody></table>';
        paperDiv.innerHTML = html;
      }
    });
}

update();
setInterval(update, 5000);
</script>
</body>
</html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5050)
    args = parser.parse_args()
    print(f"Dashboard: http://localhost:{args.port}")
    app.run(host="0.0.0.0", port=args.port, debug=False)
