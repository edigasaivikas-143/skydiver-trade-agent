(() => {
  const els = {
    modeBadge: document.getElementById("mode-badge"),
    marketStatus: document.getElementById("market-status"),
    realizedPnl: document.getElementById("realized-pnl"),
    unrealizedPnl: document.getElementById("unrealized-pnl"),
    netPnl: document.getElementById("net-pnl"),
    netPnlPill: document.getElementById("net-pnl-pill"),
    openPositions: document.getElementById("open-positions"),
    dailyLossText: document.getElementById("daily-loss-text"),
    dailyLossBar: document.getElementById("daily-loss-bar"),
    themeSelect: document.getElementById("theme-select"),
    autoAgentBtn: document.getElementById("auto-agent-btn"),
    stepBarBtn: document.getElementById("step-bar-btn"),
    resetPaperBtn: document.getElementById("reset-paper-btn"),
    agentFeedLine: document.getElementById("agent-feed-line"),
    activityFeedBox: document.getElementById("activity-feed-box"),
    agentStatusPill: document.getElementById("agent-status-pill"),
    resumeBtn: document.getElementById("resume-btn"),
    whSymbolSelect: document.getElementById("wh-symbol"),
    killSwitchBtn: document.getElementById("kill-switch-btn"),
    wsIndicator: document.getElementById("ws-indicator"),
    watchlistBody: document.getElementById("watchlist-body"),
    tradelogBody: document.getElementById("tradelog-body"),
    tradeCountLabel: document.getElementById("trade-count-label"),
    runBacktestBtn: document.getElementById("run-backtest-btn"),
    btPnl: document.getElementById("bt-pnl"),
    btWr: document.getElementById("bt-wr"),
    btPf: document.getElementById("bt-pf"),
    btDd: document.getElementById("bt-dd"),
    btSharpe: document.getElementById("bt-sharpe"),
    equityCanvas: document.getElementById("equity-canvas"),
    webhookForm: document.getElementById("webhook-form"),
    negNewsBtn: document.getElementById("neg-news-btn"),
    posNewsBtn: document.getElementById("pos-news-btn"),
    webhookOutput: document.getElementById("webhook-output"),
  };

  // Theme selector
  const savedTheme = localStorage.getItem("skydiver_theme") || "valorant";
  document.documentElement.setAttribute("data-theme", savedTheme);
  els.themeSelect.value = savedTheme;
  els.themeSelect.addEventListener("change", (e) => {
    const theme = e.target.value;
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("skydiver_theme", theme);
    if (window.__lastBacktestCurve) {
      drawEquityCurve(window.__lastBacktestCurve);
    }
  });

  function fmtMoney(val) {
    const n = Number(val || 0);
    const sign = n > 0 ? "+" : "";
    return `${sign}₹${n.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  }

  function renderState(state) {
    if (!state) return;

    // Mode badge
    els.modeBadge.textContent = state.halted ? `${state.mode} (HALTED)` : state.mode;
    els.modeBadge.className = `badge ${state.mode === "LIVE" ? "badge-live" : "badge-dry"}`;
    els.resumeBtn.classList.toggle("hidden", !state.halted);
    els.resetPaperBtn.classList.toggle("hidden", state.mode === "LIVE");

    // Keep webhook symbol dropdown synced with active watchlist
    if (Array.isArray(state.watchlist) && state.watchlist.length > 0 && els.whSymbolSelect) {
      const currentVal = els.whSymbolSelect.value;
      const wlSyms = state.watchlist.map((w) => w.symbol);
      const existingOpts = Array.from(els.whSymbolSelect.options).map((o) => o.value);
      if (existingOpts.join(",") !== wlSyms.join(",")) {
        els.whSymbolSelect.innerHTML = wlSyms
          .map((s) => `<option value="${s}">${s}</option>`)
          .join("");
        if (wlSyms.includes(currentVal)) els.whSymbolSelect.value = currentVal;
      }
    }

    const agentOn = state.auto_agent_enabled !== false;
    els.autoAgentBtn.textContent = agentOn ? "AUTO AGENT: ON" : "AUTO AGENT: OFF";
    els.autoAgentBtn.className = agentOn ? "btn btn-accent" : "btn btn-ghost";
    if (Array.isArray(state.agent_events) && state.agent_events.length > 0) {
      els.agentFeedLine.textContent = state.agent_events[state.agent_events.length - 1];
    }
    if (els.activityFeedBox) {
      const feedLines = state.activity_log && state.activity_log.length
        ? state.activity_log
        : state.agent_events || [];
      els.activityFeedBox.textContent = feedLines.length
        ? feedLines.join("\n")
        : "Waiting for next scan cycle...";
    }
    if (els.agentStatusPill) {
      els.agentStatusPill.textContent = state.halted
        ? "HALTED"
        : agentOn
        ? "AUTO SCANNING (8s)"
        : "PAUSED";
    }

    els.marketStatus.textContent = state.market_status || "--";

    const pnl = Number(state.realized_pnl || 0);
    els.realizedPnl.textContent = fmtMoney(pnl);
    els.realizedPnl.className = `value ${pnl >= 0 ? "pnl-pos" : "pnl-neg"}`;

    if (els.unrealizedPnl) {
      const upnl = Number(state.unrealized_pnl || 0);
      els.unrealizedPnl.textContent = fmtMoney(upnl);
      els.unrealizedPnl.className = `value ${upnl >= 0 ? "pnl-pos" : "pnl-neg"}`;
    }

    if (els.netPnl) {
      const net = Number(state.net_pnl_after_tax ?? state.total_pnl ?? 0);
      const gross = Number(state.total_pnl || 0);
      const fees = Number(state.estimated_charges || 0);
      els.netPnl.textContent = fmtMoney(net);
      els.netPnl.className = `value ${net >= 0 ? "pnl-pos" : "pnl-neg"}`;
      if (els.netPnlPill) {
        els.netPnlPill.title = `Gross: ${fmtMoney(gross)} | Est. Tax & Brokerage: -₹${fees.toFixed(2)} | Net: ${fmtMoney(net)}`;
      }
    }

    els.openPositions.textContent = `${state.open_positions_count} / ${state.max_open_positions}`;

    const usedPct = Number(state.daily_loss_used_pct || 0);
    const maxPct = Number(state.max_daily_loss_pct || 3.0);
    els.dailyLossText.textContent = `${usedPct.toFixed(2)}% / ${maxPct.toFixed(1)}%`;
    const fillPct = Math.min(100, (usedPct / Math.max(maxPct, 0.1)) * 100);
    els.dailyLossBar.style.width = `${fillPct}%`;

    // Watchlist table
    const rows = (state.watchlist || []).map((w) => {
      const b = w.breakdown || {};
      const peers = (w.confirming_peers || []).length ? w.confirming_peers.join(", ") : "—";
      const trendCls =
        w.trend === "UP" ? "trend-up" : w.trend === "DOWN" ? "trend-down" : "trend-chop";
      const scoreCls = w.score >= 65 ? "score-pill score-high" : "score-pill";
      return `
        <tr>
          <td><strong>${w.symbol}</strong> <span class="muted">${w.sector}</span></td>
          <td class="mono">${Number(w.ltp).toFixed(2)}</td>
          <td><span class="${scoreCls}">${w.score}</span></td>
          <td class="mono muted">${b.catalyst || 0} / ${b.breakout_vol || 0} / ${b.candle || 0} / ${b.trend || 0} / ${b.graph || 0}</td>
          <td class="${trendCls}">${w.trend}</td>
          <td>${peers}</td>
          <td class="mono">${Number(w.entry).toFixed(2)}</td>
          <td class="mono">${Number(w.stop_loss).toFixed(2)}</td>
          <td class="mono">${Number(w.target).toFixed(2)}</td>
          <td class="mono">${Number(w.rr_ratio).toFixed(2)}</td>
        </tr>
      `;
    });
    els.watchlistBody.innerHTML = rows.join("") || '<tr><td colspan="10" class="muted">No symbols</td></tr>';

    // Trade log table
    const trades = state.trade_history || [];
    els.tradeCountLabel.textContent = `${trades.length} trade(s)`;
    const tradeRows = trades.map((t) => {
      const tpnl = t.status === "OPEN" && t.unrealized_pnl !== undefined
        ? Number(t.unrealized_pnl)
        : Number(t.realized_pnl || 0);
      const pnlCls = tpnl > 0 ? "pnl-pos" : tpnl < 0 ? "pnl-neg" : "muted";
      return `
        <tr>
          <td class="mono">${t.trade_id}</td>
          <td><strong>${t.symbol}</strong></td>
          <td class="${t.direction === "LONG" ? "trend-up" : "trend-down"}">${t.direction}</td>
          <td class="mono">${t.quantity}</td>
          <td class="mono">${Number(t.entry_price).toFixed(2)}</td>
          <td class="mono">${Number(t.stop_loss).toFixed(2)}</td>
          <td class="mono">${Number(t.target).toFixed(2)}</td>
          <td class="mono">${t.confluence_score}</td>
          <td><span class="badge ${t.mode === "LIVE" ? "badge-live" : "badge-dry"}">${t.mode}</span></td>
          <td>${t.status}</td>
          <td class="mono ${pnlCls}">${fmtMoney(tpnl)}</td>
          <td class="muted">${t.close_reason || t.opened_at.slice(11, 19)}</td>
        </tr>
      `;
    });
    els.tradelogBody.innerHTML = tradeRows.join("") || '<tr><td colspan="12" class="muted">No trades logged yet. Use the Webhook Simulator to test.</td></tr>';
  }

  function drawEquityCurve(curve) {
    window.__lastBacktestCurve = curve;
    const canvas = els.equityCanvas;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (!curve || curve.length < 2) {
      ctx.fillStyle = "#8b8fa3";
      ctx.font = "12px sans-serif";
      ctx.fillText("No equity curve data", 20, 30);
      return;
    }

    const styles = getComputedStyle(document.documentElement);
    const accent1 = styles.getPropertyValue("--accent-1").trim() || "#ff4655";
    const accent2 = styles.getPropertyValue("--accent-2").trim() || "#00f5d4";

    const vals = curve.map((p) => Number(p.equity));
    const minVal = Math.min(...vals);
    const maxVal = Math.max(...vals);
    const span = Math.max(maxVal - minVal, 1);

    const padX = 16;
    const padY = 18;
    const plotW = w - padX * 2;
    const plotH = h - padY * 2;

    // Grid lines
    ctx.strokeStyle = "rgba(255,255,255,0.06)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = padY + (plotH / 4) * i;
      ctx.beginPath();
      ctx.moveTo(padX, y);
      ctx.lineTo(w - padX, y);
      ctx.stroke();
    }

    const grad = ctx.createLinearGradient(0, 0, w, 0);
    grad.addColorStop(0, accent1);
    grad.addColorStop(1, accent2);

    ctx.strokeStyle = grad;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    curve.forEach((pt, idx) => {
      const x = padX + (idx / (curve.length - 1)) * plotW;
      const y = padY + plotH - ((Number(pt.equity) - minVal) / span) * plotH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.fillStyle = "#8b8fa3";
    ctx.font = "11px monospace";
    ctx.fillText(`Min ₹${minVal.toFixed(0)}`, padX, h - 4);
    ctx.fillText(`Max ₹${maxVal.toFixed(0)}`, w - 115, 13);
  }

  async function loadBacktest() {
    try {
      const res = await fetch("/api/backtest");
      const data = await res.json();
      els.btPnl.textContent = fmtMoney(data.net_pnl);
      els.btPnl.className = data.net_pnl >= 0 ? "pnl-pos" : "pnl-neg";
      els.btWr.textContent = `${data.win_rate_pct}%`;
      els.btPf.textContent = `${data.profit_factor}`;
      els.btDd.textContent = `${data.max_drawdown_pct}%`;
      els.btSharpe.textContent = `${data.sharpe_approx}`;
      drawEquityCurve(data.equity_curve || []);
    } catch (err) {
      console.error("Backtest load failed:", err);
    }
  }

  async function fetchState() {
    try {
      const res = await fetch("/api/state");
      const data = await res.json();
      renderState(data);
    } catch (err) {
      console.error("State fetch failed:", err);
    }
  }

  function connectWebSocket() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.onopen = () => {
      els.wsIndicator.textContent = "WS: LIVE";
    };
    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data);
      if (msg.type === "STATE_UPDATE") {
        renderState(msg.data);
      }
    };
    ws.onclose = () => {
      els.wsIndicator.textContent = "WS: RECONNECTING";
      setTimeout(connectWebSocket, 2500);
    };
  }

  els.autoAgentBtn.addEventListener("click", async () => {
    await fetch("/api/agent/toggle", { method: "POST" });
    await fetchState();
  });

  els.stepBarBtn.addEventListener("click", async () => {
    const res = await fetch("/api/tick", { method: "POST" });
    renderState(await res.json());
  });

  els.resetPaperBtn.addEventListener("click", async () => {
    await fetch("/api/reset-paper", { method: "POST" });
    await fetchState();
  });

  els.killSwitchBtn.addEventListener("click", async () => {
    const res = await fetch("/api/kill-switch", { method: "POST" });
    const data = await res.json();
    els.webhookOutput.textContent = JSON.stringify(data, null, 2);
    await fetchState();
  });

  els.resumeBtn.addEventListener("click", async () => {
    await fetch("/api/resume", { method: "POST" });
    await fetchState();
  });

  els.runBacktestBtn.addEventListener("click", loadBacktest);

  els.webhookForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const fd = new FormData(els.webhookForm);
    const payload = {
      symbol: fd.get("symbol"),
      direction: fd.get("direction"),
    };
    if (fd.get("resistance")) payload.resistance = Number(fd.get("resistance"));
    if (fd.get("support")) payload.support = Number(fd.get("support"));
    if (fd.get("target")) payload.target = Number(fd.get("target"));

    const res = await fetch("/webhook/breakout", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const out = await res.json();
    els.webhookOutput.textContent = JSON.stringify(out, null, 2);
    await fetchState();
  });

  async function sendNewsSim(sentiment) {
    const symbol = document.getElementById("wh-symbol").value;
    const headline =
      sentiment === "NEGATIVE"
        ? `${symbol} faces sudden regulatory / margin warning`
        : `${symbol} announces major order win & guidance upgrade`;
    const res = await fetch("/api/news", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ symbol, headline, sentiment }),
    });
    const out = await res.json();
    els.webhookOutput.textContent = JSON.stringify(out, null, 2);
    await fetchState();
  }

  els.negNewsBtn.addEventListener("click", () => sendNewsSim("NEGATIVE"));
  els.posNewsBtn.addEventListener("click", () => sendNewsSim("POSITIVE"));

  fetchState();
  loadBacktest();
  connectWebSocket();
})();
