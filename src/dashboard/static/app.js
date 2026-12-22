// StockPred AI — Dashboard Application Logic
// Handles live data communication, 6-tab navigation, Chart.js rendering, and Viva Defense Guide.

Chart.defaults.color = '#787b86';
Chart.defaults.borderColor = '#2a2e39';
Chart.defaults.font.family = "'Inter', -apple-system, BlinkMacSystemFont, sans-serif";

const formatINR = (val) => '₹' + new Intl.NumberFormat('en-IN', { maximumFractionDigits: 2 }).format(val);
const formatPct = (val) => (val >= 0 ? '+' : '') + Number(val).toFixed(1) + '%';
const formatNum = (val, dec = 2) => Number(val).toFixed(dec);

let charts = {};

function showSpinner(show, text = "Calculating quantitative models...") {
    const el = document.getElementById('global-spinner');
    const txt = document.getElementById('spinner-text');
    if (txt) txt.textContent = text;
    if (el) {
        if (show) el.classList.remove('hidden');
        else el.classList.add('hidden');
    }
}

function showUiToast(message, level = 'error') {
    let toast = document.getElementById('qd-ui-toast');
    if (!toast) {
        toast = document.createElement('div');
        toast.id = 'qd-ui-toast';
        toast.className = 'fixed bottom-4 right-4 z-50 max-w-md px-4 py-3 rounded border font-mono text-xs shadow-lg cursor-pointer transition-opacity';
        toast.addEventListener('click', () => toast.classList.add('hidden'));
        document.body.appendChild(toast);
    }
    const colors = level === 'error'
        ? 'bg-[#2a1216] border-[#f23645] text-[#ff8a93]'
        : (level === 'warn' ? 'bg-[#2a2010] border-[#ff9800] text-[#ffd180]' : 'bg-[#122620] border-[#089981] text-[#6ee7b7]');
    toast.className = `fixed bottom-4 right-4 z-50 max-w-md px-4 py-3 rounded border font-mono text-xs shadow-lg cursor-pointer transition-opacity ${colors}`;
    toast.textContent = message;
    toast.classList.remove('hidden');
    setTimeout(() => toast.classList.add('hidden'), 6000);
}

async function fetchWithTimeout(url, options = {}, timeoutMs = 45000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
        const res = await fetch(url, { ...options, signal: controller.signal });
        clearTimeout(timer);
        return res;
    } catch (err) {
        clearTimeout(timer);
        throw err;
    }
}

const loadedTabs = { 'tab-overview': true };
let latestBenchmarkData = null;

// Tab Switching with on-demand lazy loading
function switchTab(tabId) {
    document.querySelectorAll('.tab-btn').forEach(b => {
        b.classList.remove('active', 'text-white', 'border-tvblue', 'bg-tvblue/10');
        b.classList.add('text-tvmuted', 'border-transparent');
        if (b.getAttribute('data-tab') === tabId) {
            b.classList.add('active', 'text-white', 'border-tvblue', 'bg-tvblue/10');
            b.classList.remove('text-tvmuted', 'border-transparent');
        }
    });
    document.querySelectorAll('.tab-pane').forEach(p => {
        p.classList.remove('active');
    });
    const target = document.getElementById(tabId);
    if (target) target.classList.add('active');

    // Trigger redraw for charts in active tab
    setTimeout(() => {
        Object.values(charts).forEach(c => c && c.resize && c.resize());
    }, 100);

    // Tab specific lazy loading
    if (!loadedTabs[tabId]) {
        loadedTabs[tabId] = true;
        if (tabId === 'tab-predictions') {
            const sym = document.getElementById('pred-symbol-select')?.value || 'RELIANCE';
            const mod = document.getElementById('pred-model-select')?.value || 'Multi-Input Hybrid';
            runStockPrediction(sym, mod);
        } else if (tabId === 'tab-portfolio') {
            const strat = document.getElementById('port-strategy-select')?.value || 'Hybrid AI';
            const n = parseInt(document.getElementById('port-num-stocks')?.value) || 3;
            const amt = parseFloat(document.getElementById('port-investment-amount')?.value) || 500000;
            loadPortfolio(strat, n, amt);
        } else if (tabId === 'tab-comparison') {
            const sym = document.getElementById('comp-symbol-select')?.value || 'RELIANCE';
            const splitEl = document.getElementById('comp-split-select');
            const ratio = splitEl ? parseFloat(splitEl.value) : 0.8;
            runModelComparison(sym, ratio);
        } else if (tabId === 'tab-scanner') {
            loadScanHistory();
        } else if (tabId === 'tab-why-model') {
            if (!latestBenchmarkData) {
                const sym = document.getElementById('comp-symbol-select')?.value || 'RELIANCE';
                runModelComparison(sym).then(() => renderWhyThisModel(latestBenchmarkData));
            } else {
                renderWhyThisModel(latestBenchmarkData);
            }
        } else if (tabId === 'tab-sentiment') {
            const sel = document.getElementById('sentiment-stock-select');
            const sym = sel ? sel.value : 'RELIANCE';
            loadNewsSentiment(sym);
        } else if (tabId === 'tab-backtest') {
            const sym = document.getElementById('bt-symbol-select')?.value || 'RELIANCE';
            const cap = parseFloat(document.getElementById('bt-initial-capital')?.value) || 500000;
            const fee = parseFloat(document.getElementById('bt-fee-select')?.value) || 0.001;
            const days = parseInt(document.getElementById('bt-holding-days')?.value) || 15;
            const thresh = parseFloat(document.getElementById('bt-threshold')?.value) || 0.50;
            runBacktest(sym, cap, fee, days, thresh);
        }
    }
}

document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
        const tabId = e.currentTarget.getAttribute('data-tab');
        switchTab(tabId);
    });
});

// ======================================================================
// Initialization (Fast Parallel Startup: No Eager Heavy Model Training)
// ======================================================================
async function loadHealthStatus() {
    try {
        const res = await fetchWithTimeout('/api/health', {}, 10000);
        if (!res.ok) return;
        const data = await res.json();
        const fresh = data.data_freshness || {};
        const dot = document.getElementById('quick-freshness-dot');
        const txt = document.getElementById('quick-freshness-text');
        if (txt && fresh.latest_bar_date) {
            txt.textContent = fresh.is_stale
                ? `EOD Archive: ${fresh.latest_bar_date}`
                : `EOD Fresh: ${fresh.latest_bar_date}`;
        }
        if (dot) {
            dot.className = fresh.is_stale
                ? 'w-1.5 h-1.5 rounded-full bg-tvamber'
                : 'w-1.5 h-1.5 rounded-full bg-tvgreen';
        }
    } catch (e) {
        console.warn('Health check unavailable:', e);
    }
}

document.addEventListener('DOMContentLoaded', async () => {
    try {
        await Promise.allSettled([
            loadHealthStatus(),
            loadSymbols(),
            loadOverview(),
            loadScanHistory()
        ]);
    } catch (err) {
        console.error("Initialization error:", err);
    }

    // Attach Event Listeners
    setupEventListeners();
});

function setupEventListeners() {
    // Presentation & Viva Modal Listeners
    const btnOpenViva = document.getElementById('btn-open-viva-modal');
    const modalViva = document.getElementById('viva-modal');
    const btnCloseViva1 = document.getElementById('btn-close-viva-modal');
    const btnCloseViva2 = document.getElementById('btn-close-viva-modal-2');

    if (btnOpenViva && modalViva) {
        btnOpenViva.addEventListener('click', () => {
            modalViva.classList.remove('hidden');
        });
    }
    [btnCloseViva1, btnCloseViva2].forEach(btn => {
        if (btn && modalViva) {
            btn.addEventListener('click', () => {
                modalViva.classList.add('hidden');
            });
        }
    });
    if (modalViva) {
        modalViva.addEventListener('click', (e) => {
            if (e.target === modalViva) modalViva.classList.add('hidden');
        });
    }

    // Viva Modal Tab Switching
    document.querySelectorAll('.viva-tab-btn').forEach(b => {
        b.addEventListener('click', (e) => {
            const targetTab = e.currentTarget.getAttribute('data-viva-tab');
            document.querySelectorAll('.viva-tab-btn').forEach(btn => {
                btn.classList.remove('active', 'border-primary', 'text-primary');
                btn.classList.add('border-transparent', 'text-textmuted');
            });
            e.currentTarget.classList.add('active', 'border-primary', 'text-primary');
            e.currentTarget.classList.remove('border-transparent', 'text-textmuted');

            document.querySelectorAll('.viva-pane').forEach(p => p.classList.add('hidden'));
            const pane = document.getElementById(targetTab);
            if (pane) pane.classList.remove('hidden');
        });
    });

    // Tab 2: Prediction
    const btnPred = document.getElementById('btn-run-prediction');
    if (btnPred) {
        btnPred.addEventListener('click', async () => {
            const sym = document.getElementById('pred-symbol-select').value;
            const mod = document.getElementById('pred-model-select').value;
            await runStockPrediction(sym, mod);
        });
    }

    // Tab 3: Recommendations
    const stratSelect = document.getElementById('recs-strategy-select');
    if (stratSelect) {
        stratSelect.addEventListener('change', async (e) => {
            await loadRecommendations(e.target.value);
        });
    }
    const btnRefreshRecs = document.getElementById('btn-refresh-recs');
    if (btnRefreshRecs) {
        btnRefreshRecs.addEventListener('click', async () => {
            const strat = document.getElementById('recs-strategy-select').value;
            await loadRecommendations(strat);
        });
    }

    // Tab 4: Portfolio
    const btnBuildPort = document.getElementById('btn-build-portfolio');
    if (btnBuildPort) {
        btnBuildPort.addEventListener('click', async () => {
            const strat = document.getElementById('port-strategy-select').value;
            const n = parseInt(document.getElementById('port-num-stocks').value);
            const amt = parseFloat(document.getElementById('port-investment-amount').value) || 500000;
            await loadPortfolio(strat, n, amt);
        });
    }

    // Tab 5: Comparison
    const btnComp = document.getElementById('btn-run-comparison');
    if (btnComp) {
        btnComp.addEventListener('click', async () => {
            const sym = document.getElementById('comp-symbol-select').value;
            const splitEl = document.getElementById('comp-split-select');
            const ratio = splitEl ? parseFloat(splitEl.value) : 0.8;
            await runModelComparison(sym, ratio, false);
        });
    }

    // Tab 5: Research Suites (Ablation, Walk-Forward, Robustness)
    const btnAblation = document.getElementById('btn-run-ablation');
    if (btnAblation) {
        btnAblation.addEventListener('click', async () => {
            const sym = document.getElementById('comp-symbol-select')?.value || 'RELIANCE';
            await runAblationStudy(sym);
        });
    }
    const btnWalkForward = document.getElementById('btn-run-walkforward');
    if (btnWalkForward) {
        btnWalkForward.addEventListener('click', async () => {
            const sym = document.getElementById('comp-symbol-select')?.value || 'RELIANCE';
            await runWalkForward(sym);
        });
    }
    const btnRobustness = document.getElementById('btn-run-robustness');
    if (btnRobustness) {
        btnRobustness.addEventListener('click', async () => {
            const sym = document.getElementById('comp-symbol-select')?.value || 'RELIANCE';
            await runRobustnessTest(sym);
        });
    }

    // Tab 6: Backtest
    const btnBt = document.getElementById('btn-run-backtest');
    if (btnBt) {
        btnBt.addEventListener('click', async () => {
            const sym = document.getElementById('bt-symbol-select').value;
            const cap = parseFloat(document.getElementById('bt-initial-capital').value) || 500000;
            const fee = parseFloat(document.getElementById('bt-fee-select').value) || 0.001;
            const days = parseInt(document.getElementById('bt-holding-days').value) || 15;
            const thresh = parseFloat(document.getElementById('bt-threshold').value) || 0.50;
            await runBacktest(sym, cap, fee, days, thresh);
        });
    }
}

// 1. Load Symbols into Dropdowns
async function loadSymbols() {
    try {
        const res = await fetch('/api/symbols');
        if (!res.ok) return;
        const symbols = await res.json();
        
        ['pred-symbol-select', 'comp-symbol-select', 'bt-symbol-select'].forEach(id => {
            const el = document.getElementById(id);
            if (el && symbols.length) {
                const current = el.value;
                el.innerHTML = symbols.map(s => `<option value="${s}" ${s === current ? 'selected' : ''}>${s}</option>`).join('');
            }
        });
    } catch (e) {
        console.warn('Symbols fetch error:', e);
    }
}

// 2. Load Overview Tab
async function loadOverview() {
    try {
        const res = await fetch('/api/overview');
        if (!res.ok) return;
        const data = await res.json();

        // Top bar quick badge
        const qPrice = document.getElementById('quick-nifty-price');
        const qChange = document.getElementById('quick-nifty-change');
        if (qPrice) qPrice.textContent = formatINR(data.nifty_status.price);
        if (qChange) {
            const chg = data.nifty_status['change_24h_%'];
            qChange.textContent = formatPct(chg);
            qChange.className = chg >= 0 ? 'font-mono text-green-400' : 'font-mono text-red-400';
        }

        // Overview KPI cards
        const ovPrice = document.getElementById('ov-nifty-price');
        const ovRegime = document.getElementById('ov-market-regime');
        const ovBadge = document.getElementById('ov-nifty-change-badge');
        const ovCoverage = document.getElementById('ov-stock-coverage');

        if (ovPrice) ovPrice.textContent = formatINR(data.nifty_status.price);
        if (ovRegime) ovRegime.textContent = data.nifty_status.regime;
        if (ovBadge) {
            const chg = data.nifty_status['change_24h_%'];
            ovBadge.textContent = formatPct(chg);
            ovBadge.className = chg >= 0 
                ? 'inline-block mt-1 px-2 py-0.5 text-xs font-semibold rounded bg-green-500/20 text-green-400'
                : 'inline-block mt-1 px-2 py-0.5 text-xs font-semibold rounded bg-red-500/20 text-red-400';
        }
        if (ovCoverage) ovCoverage.textContent = `${data.system_summary.total_stocks} Stocks Monitored`;

        // Render top signals
        const signalsContainer = document.getElementById('overview-top-signals');
        if (signalsContainer && data.top_signals) {
            signalsContainer.innerHTML = data.top_signals.map(s => {
                const isBuy = s.prediction === 'BUY';
                const badgeClass = isBuy ? 'badge-green' : (s.prediction === 'SELL' ? 'badge-red' : 'badge-yellow');
                return `
                    <div class="card p-4 space-y-3 hover:border-primary transition">
                        <div class="flex items-start justify-between">
                            <div>
                                <span class="font-bold text-white text-base">${s.symbol}</span>
                                <span class="text-xs text-textmuted block">${s.sector}</span>
                            </div>
                            <span class="px-2.5 py-1 text-xs font-bold rounded ${badgeClass}">${s.prediction}</span>
                        </div>
                        <div class="flex items-baseline justify-between border-t border-b border-[#2a2e39] py-2">
                            <div>
                                <span class="text-[11px] text-[#787b86] block">Current LTP</span>
                                <span class="font-mono font-semibold text-[#d1d4dc]">${formatINR(s.price)}</span>
                            </div>
                            <div class="text-right">
                                <span class="text-[11px] text-[#787b86] block">Expected 5D Return</span>
                                <span class="font-mono font-semibold ${s['expected_return_%'] >= 0 ? 'text-[#089981]' : 'text-[#f23645]'}">
                                    ${formatPct(s['expected_return_%'])}
                                </span>
                            </div>
                        </div>
                        <div class="grid grid-cols-3 gap-1 text-center text-xs">
                            <div class="p-1.5 rounded bg-[#131722] border border-[#2a2e39]">
                                <span class="text-[#787b86] text-[10px] block">Win Rate</span>
                                <span class="font-mono text-[#d1d4dc] font-semibold">${s['win_rate_%']}%</span>
                            </div>
                            <div class="p-1.5 rounded bg-[#131722] border border-[#2a2e39]">
                                <span class="text-[#787b86] text-[10px] block">Sharpe</span>
                                <span class="font-mono text-[#d1d4dc] font-semibold">${formatNum(s.sharpe_ratio)}</span>
                            </div>
                            <div class="p-1.5 rounded bg-[#131722] border border-[#2a2e39]">
                                <span class="text-[#787b86] text-[10px] block">Max Drop</span>
                                <span class="font-mono text-[#f23645] font-semibold">${s['max_drawdown_%']}%</span>
                            </div>
                        </div>
                        <button onclick="inspectStock('${s.symbol}')" class="w-full py-1.5 rounded bg-[#181b27] hover:bg-[#242936] text-[#2962ff] border border-[#2a2e39] hover:border-[#2962ff] text-xs font-semibold transition">
                            Analyze in Prediction Lab &rarr;
                        </button>
                    </div>
                `;
            }).join('');
        }
    } catch (e) {
        console.error("Error in loadOverview:", e);
    }
}

function inspectStock(symbol) {
    const sel = document.getElementById('pred-symbol-select');
    if (sel) sel.value = symbol;
    switchTab('tab-predictions');
    runStockPrediction(symbol, 'Hybrid Deep Learning Model');
}

// 3. Load Recommendations Tab
async function loadRecommendations(strategy = "Hybrid AI") {
    showSpinner(true, `Analyzing universe with ${strategy} strategy...`);
    try {
        const res = await fetch(`/api/recommendations?strategy=${encodeURIComponent(strategy)}`);
        if (!res.ok) throw new Error("Failed to fetch recommendations");
        const data = await res.json();

        // Update strategy descriptions
        const titleEl = document.getElementById('recs-strat-title');
        const descEl = document.getElementById('recs-strat-desc');
        if (titleEl) titleEl.textContent = `${strategy} Strategy`;
        if (descEl) {
            const descriptions = {
                'Hybrid AI': 'Fuses sequential BiGRU momentum with cross-market context and regime filters. Evaluates 5-day expected return, model confidence, and Sharpe efficiency.',
                'Momentum': 'Ranks stocks using 21-day and 63-day relative returns and RSI trajectory. Capitalizes on continuing upward acceleration.',
                'Trend Following': 'Identifies sustained trend health using dual EMA alignments (Price > EMA-200 and EMA-21 > EMA-50) along with NIFTY relative strength.',
                'Mean Reversion': 'Detects statistical oversold stretch conditions using Bollinger Bands and RSI reversals towards the mean.'
            };
            descEl.textContent = descriptions[strategy] || 'Quantitative model ranking based on historical factor data.';
        }

        // Render Table Rows
        const tbody = document.getElementById('recommendations-tbody');
        const countEl = document.getElementById('recs-table-count');
        if (countEl) countEl.textContent = `Showing ${data.stocks.length} ranked stocks`;

        if (tbody) {
            tbody.innerHTML = data.stocks.map((s, idx) => {
                const isBuy = s.prediction === 'BUY';
                const badgeClass = isBuy ? 'badge-green' : (s.prediction === 'SELL' ? 'badge-red' : 'badge-yellow');
                return `
                    <tr class="hover:bg-cardbg/80 transition">
                        <td class="p-3 text-textmuted">${idx + 1}</td>
                        <td class="p-3">
                            <span class="font-bold text-white text-sm">${s.symbol}</span>
                            <span class="text-xs text-textmuted block">${s.sector}</span>
                        </td>
                        <td class="p-3 font-bold text-white">${formatINR(s.price)}</td>
                        <td class="p-3">
                            <span class="px-2 py-0.5 text-xs font-bold rounded ${badgeClass}">${s.prediction}</span>
                        </td>
                        <td class="p-3 font-bold ${s['expected_return_%'] >= 0 ? 'text-green-400' : 'text-red-400'}">
                            ${formatPct(s['expected_return_%'])}
                        </td>
                        <td class="p-3 text-white">${s['accuracy_%']}%</td>
                        <td class="p-3 text-white">${s['confidence_%']}%</td>
                        <td class="p-3 text-white">${s['win_rate_%']}%</td>
                        <td class="p-3 text-white">${formatNum(s.sharpe_ratio)}</td>
                        <td class="p-3 text-white">${s.risk_reward}:1</td>
                        <td class="p-3 text-red-400">${s['max_drawdown_%']}%</td>
                        <td class="p-3 text-right">
                            <button onclick="inspectStock('${s.symbol}')" class="px-2.5 py-1 rounded bg-[#181b27] border border-[#2a2e39] hover:border-[#2962ff] text-xs text-[#2962ff] font-semibold transition">
                                Analyze
                            </button>
                        </td>
                    </tr>
                `;
            }).join('');
        }
    } catch (e) {
        console.error("Error in loadRecommendations:", e);
    } finally {
        showSpinner(false);
    }
}

// 4. Load Portfolio Tab
async function loadPortfolio(strategy = "Hybrid AI", numStocks = 3, investmentAmount = 500000) {
    showSpinner(true, `Constructing ${strategy} portfolio with ${numStocks} stocks...`);
    try {
        const res = await fetch('/api/create-portfolio', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                strategy: strategy,
                num_stocks: numStocks,
                investment_amount: investmentAmount
            })
        });
        if (!res.ok) throw new Error("Failed to construct portfolio");
        const data = await res.json();

        // Allocations Table
        const tbody = document.getElementById('portfolio-allocations-tbody');
        if (tbody) {
            tbody.innerHTML = data.portfolio_allocations.map(a => {
                const riskBadge = a.risk === 'Low' ? 'badge-green' : (a.risk === 'High' ? 'badge-red' : 'badge-yellow');
                return `
                    <tr class="hover:bg-cardbg/80 transition">
                        <td class="p-3 font-bold text-white">${a.symbol}</td>
                        <td class="p-3 text-textmuted">${a.sector}</td>
                        <td class="p-3 text-white">${a['weight_%']}%</td>
                        <td class="p-3 font-bold text-white">${formatINR(a.amount_invested)}</td>
                        <td class="p-3 text-white">${formatINR(a.price)}</td>
                        <td class="p-3 text-white">${a.shares}</td>
                        <td class="p-3 font-bold ${a['expected_return_%'] >= 0 ? 'text-green-400' : 'text-red-400'}">
                            ${formatPct(a['expected_return_%'])}
                        </td>
                        <td class="p-3 font-bold ${a.expected_pnl >= 0 ? 'text-green-400' : 'text-red-400'}">
                            ${formatINR(a.expected_pnl)}
                        </td>
                        <td class="p-3"><span class="px-2 py-0.5 text-xs font-bold rounded ${riskBadge}">${a.risk}</span></td>
                        <td class="p-3 text-textmuted">${formatINR(a.stop_loss)}</td>
                    </tr>
                `;
            }).join('');
        }

        const expPnlBadge = document.getElementById('port-expected-pnl-badge');
        if (expPnlBadge) {
            expPnlBadge.textContent = `Expected Total P&L: ${formatINR(data.expected_total_pnl)}`;
        }

        // Backtest KPIs
        const bt = data.portfolio_backtest;
        if (bt) {
            document.getElementById('port-initial-cap').textContent = formatINR(bt.initial_capital);
            document.getElementById('port-final-cap').textContent = formatINR(bt.final_capital);
            const netProfitEl = document.getElementById('port-net-profit');
            netProfitEl.textContent = formatINR(bt.net_profit);
            netProfitEl.className = bt.net_profit >= 0 ? 'font-mono font-bold text-sm text-green-400 mt-1 block' : 'font-mono font-bold text-sm text-red-400 mt-1 block';

            const retEl = document.getElementById('port-total-return');
            retEl.textContent = formatPct(bt['total_return_%']);
            retEl.className = bt['total_return_%'] >= 0 ? 'font-mono font-bold text-sm text-green-400 mt-1 block' : 'font-mono font-bold text-sm text-red-400 mt-1 block';

            document.getElementById('port-win-rate').textContent = `${bt['win_rate_%']}%`;
            document.getElementById('port-sharpe').textContent = formatNum(bt.sharpe_ratio);
            document.getElementById('port-max-dd').textContent = `${bt['max_drawdown_%']}%`;
            document.getElementById('port-profit-factor').textContent = formatNum(bt.profit_factor);

            // Render Chart
            renderPortfolioEquityChart(bt.equity_curve);
        }
    } catch (e) {
        console.error("Error in loadPortfolio:", e);
    } finally {
        showSpinner(false);
    }
}

function renderPortfolioEquityChart(curveData) {
    const ctx = document.getElementById('portfolio-equity-chart');
    if (!ctx) return;
    if (charts.portfolio) charts.portfolio.destroy();

    const labels = curveData.map(d => d.date);
    const portValues = curveData.map(d => d.portfolio_equity);
    const benchValues = curveData.map(d => d.benchmark_equity);

    charts.portfolio = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Portfolio Simulated Value (₹)',
                    data: portValues,
                    borderColor: '#2962ff',
                    backgroundColor: 'rgba(41, 98, 255, 0.08)',
                    fill: true,
                    tension: 0.1,
                    borderWidth: 2,
                    pointRadius: 0
                },
                {
                    label: 'Equal Capital Benchmark (₹)',
                    data: benchValues,
                    borderColor: '#787b86',
                    borderDash: [4, 4],
                    fill: false,
                    tension: 0.1,
                    borderWidth: 1.5,
                    pointRadius: 0
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            scales: {
                x: { grid: { color: '#222631' }, ticks: { color: '#787b86', maxTicksLimit: 12 } },
                y: {
                    grid: { color: '#222631' },
                    ticks: { color: '#787b86', callback: (val) => formatINR(val) }
                }
            },
            plugins: {
                legend: { labels: { color: '#d1d4dc', font: { size: 11 } } },
                tooltip: {
                    backgroundColor: '#1e222d',
                    borderColor: '#2a2e39',
                    borderWidth: 1,
                    titleColor: '#d1d4dc',
                    bodyColor: '#d1d4dc',
                    callbacks: {
                        label: (ctx) => `${ctx.dataset.label}: ${formatINR(ctx.raw)}`
                    }
                }
            }
        }
    });
}

// 5. Run Stock Prediction (Tab 2)
let isPredicting = false;

async function runStockPrediction(symbol = "RELIANCE", model = "Hybrid Deep Learning Model") {
    if (isPredicting) {
        console.warn("Prediction already in progress, ignoring duplicate trigger.");
        return;
    }
    isPredicting = true;

    const btnPred = document.getElementById('btn-run-prediction');
    const originalBtnText = btnPred ? btnPred.textContent : 'Run Analysis';
    if (btnPred) {
        btnPred.disabled = true;
        btnPred.classList.add('opacity-60', 'cursor-not-allowed');
        btnPred.textContent = 'Running...';
    }

    showSpinner(true, `Running inference on ${symbol} with ${model}...`);

    // Staged progress updates for transparent UX
    const stage1 = setTimeout(() => {
        showSpinner(true, `Evaluating features and market indicators for ${symbol}...`);
    }, 1200);
    const stage2 = setTimeout(() => {
        showSpinner(true, `Executing neural network forward pass...`);
    }, 3000);

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 40000); // 40-second safety timeout

    try {
        const res = await fetch('/api/stock-prediction', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ symbol: symbol, model: model }),
            signal: controller.signal
        });
        clearTimeout(timeoutId);
        clearTimeout(stage1);
        clearTimeout(stage2);

        if (!res.ok) {
            const errData = await res.json().catch(() => ({}));
            throw new Error(errData.error || errData.detail || `Server returned status ${res.status}`);
        }
        const data = await res.json();

        document.getElementById('pred-live-price').textContent = formatINR(data.price);
        const barDateStr = data.last_bar_date ? ` • Last Bar: ${data.last_bar_date}` : '';
        document.getElementById('pred-live-sector').textContent = `Sector: ${data.sector}${barDateStr}`;

        const freshBanner = document.getElementById('pred-freshness-banner');
        const freshText = document.getElementById('pred-freshness-text');
        if (freshBanner && freshText) {
            const dfInfo = data.data_freshness || {};
            if (dfInfo.is_stale) {
                freshText.textContent = `ARCHIVE SIMULATION NOTICE: Dataset ends on ${data.last_bar_date || dfInfo.latest_bar_date}. This output evaluates the latest archived EOD close (${data.prediction_scope || 'HISTORICAL_ARCHIVE_SIMULATION'}) — not a live current-session quote.`;
                freshBanner.classList.remove('hidden');
            } else {
                freshBanner.classList.add('hidden');
            }
        }

        const sigEl = document.getElementById('pred-live-signal');
        sigEl.textContent = data.prediction;
        sigEl.className = data.prediction === 'BUY' ? 'inline-block px-3 py-1 text-base font-bold rounded badge-green'
            : (data.prediction === 'SELL' ? 'inline-block px-3 py-1 text-base font-bold rounded badge-red' : 'inline-block px-3 py-1 text-base font-bold rounded badge-yellow');

        let modelDesc = `Model: ${data.selected_model || model}${data.recommended_model === (data.selected_model || model) ? ' ★ Optimal' : ''}`;
        if (data.performance_timings && data.performance_timings.total_elapsed_ms) {
            modelDesc += ` • ${Math.round(data.performance_timings.total_elapsed_ms)}ms`;
        }
        document.getElementById('pred-model-used').textContent = modelDesc;

        const retEl = document.getElementById('pred-live-return');
        retEl.textContent = formatPct(data['expected_return_%']);
        retEl.className = data['expected_return_%'] >= 0 ? 'text-2xl font-bold text-green-400 mt-1 font-mono' : 'text-2xl font-bold text-red-400 mt-1 font-mono';

        document.getElementById('pred-live-conf').textContent = `${data['confidence_%']}%`;
        document.getElementById('pred-live-conf-bar').style.width = `${data['confidence_%']}%`;
        document.getElementById('pred-live-winrate').textContent = `${data['win_rate_%']}%`;
        document.getElementById('pred-live-sharpe').textContent = formatNum(data.sharpe_ratio);

        // Core 5 Technical Indicators
        const ti = data.technical_indicators;
        if (ti) {
            const elRsi = document.getElementById('ti-rsi');
            const elMacd = document.getElementById('ti-macd');
            const elEma21 = document.getElementById('ti-ema21');
            const elEma50 = document.getElementById('ti-ema50');
            const elVol = document.getElementById('ti-vol');

            if (elRsi) elRsi.textContent = ti.rsi_14;
            if (elMacd) elMacd.textContent = ti.macd;
            if (elEma21) elEma21.textContent = formatINR(ti.ema_21);
            if (elEma50) elEma50.textContent = formatINR(ti.ema_50);
            if (elVol) elVol.textContent = `${ti.vol_ratio}x`;
        }

        // Render Curve Chart
        renderPredictionCurveChart(data.curve_data);
    } catch (e) {
        clearTimeout(timeoutId);
        clearTimeout(stage1);
        clearTimeout(stage2);
        console.error("Error in runStockPrediction:", e);
        showUiToast(
            e.name === 'AbortError'
                ? 'Inference timed out after 40 seconds. Please check server status.'
                : `Prediction failed: ${e.message}`,
            'error'
        );
    } finally {
        if (btnPred) {
            btnPred.disabled = false;
            btnPred.classList.remove('opacity-60', 'cursor-not-allowed');
            btnPred.textContent = originalBtnText;
        }
        isPredicting = false;
        showSpinner(false);
    }
}

function renderPredictionCurveChart(curveData) {
    const ctx = document.getElementById('prediction-curve-chart');
    if (!ctx) return;
    if (charts.prediction) charts.prediction.destroy();

    const labels = curveData.map(d => d.date);
    const predRet = curveData.map(d => d.predicted_return_pct !== undefined ? d.predicted_return_pct : d['predicted_return_%']);
    const actRet = curveData.map(d => d.actual_return_pct !== undefined ? d.actual_return_pct : d['actual_return_%']);

    charts.prediction = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Predicted Return %',
                    data: predRet,
                    borderColor: '#2962ff',
                    backgroundColor: 'rgba(41, 98, 255, 0.08)',
                    borderWidth: 2,
                    pointRadius: 0,
                    tension: 0.1
                },
                {
                    label: 'Actual Return %',
                    data: actRet,
                    borderColor: '#089981',
                    borderWidth: 1.5,
                    pointRadius: 0,
                    tension: 0.1
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { grid: { color: '#222631' }, ticks: { color: '#787b86', maxTicksLimit: 12 } },
                y: { grid: { color: '#222631' }, ticks: { color: '#787b86', callback: (v) => v + '%' } }
            },
            plugins: {
                legend: { labels: { color: '#d1d4dc', font: { size: 11 } } },
                tooltip: {
                    backgroundColor: '#1e222d',
                    borderColor: '#2a2e39',
                    borderWidth: 1,
                    titleColor: '#d1d4dc',
                    bodyColor: '#d1d4dc'
                }
            }
        }
    });
}

// 6. Run Model Comparison (Tab 5)
async function runModelComparison(symbol = "RELIANCE", trainRatio = 0.8, refresh = false) {
    showSpinner(true, `Evaluating 7 Deep Learning architectures on ${symbol} (${Math.round(trainRatio * 100)}% train split)...`);
    try {
        const refreshParam = refresh ? '&refresh=true' : '';
        const res = await fetch(`/api/model-comparison?symbol=${encodeURIComponent(symbol)}&train_ratio=${trainRatio}${refreshParam}`);
        if (!res.ok) throw new Error("Failed to fetch model comparison");
        const data = await res.json();

        // Cache for use in other tabs
        latestBenchmarkData = data;

        const winner = data.winner;
        const why = data.why_selected_model;

        // "Why Selected Model?" Section
        document.getElementById('why-winner-headline').textContent = why.headline;
        document.getElementById('why-winner-score').textContent = `${winner.composite_score} / 100`;
        document.getElementById('why-winner-summary').textContent = why.summary;

        // KPI cards
        const kpisContainer = document.getElementById('why-winner-kpis');
        if (kpisContainer) {
            kpisContainer.innerHTML = `
                <div class="p-2.5 rounded bg-[#131722] border border-[#2a2e39]">
                    <span class="text-[#787b86] block text-xs">Sharpe Ratio</span>
                    <span class="font-mono font-bold text-[#d1d4dc] text-base">${formatNum(winner.sharpe_ratio)}</span>
                </div>
                <div class="p-2.5 rounded bg-[#131722] border border-[#2a2e39]">
                    <span class="text-[#787b86] block text-xs">Directional Accuracy</span>
                    <span class="font-mono font-bold text-[#d1d4dc] text-base">${winner['directional_accuracy_%']}%</span>
                </div>
                <div class="p-2.5 rounded bg-[#131722] border border-[#2a2e39]">
                    <span class="text-[#787b86] block text-xs">Simulated Return</span>
                    <span class="font-mono font-bold text-[#089981] text-base">${formatPct(winner['total_return_%'])}</span>
                </div>
                <div class="p-2.5 rounded bg-[#131722] border border-[#2a2e39]">
                    <span class="text-[#787b86] block text-xs">Max Drawdown</span>
                    <span class="font-mono font-bold text-[#f23645] text-base">${winner['max_drawdown_%']}%</span>
                </div>
            `;
        }

        // Advantages
        const reasonsContainer = document.getElementById('why-winner-reasons');
        if (reasonsContainer && why.key_advantages) {
            reasonsContainer.innerHTML = why.key_advantages.map(adv => `
                <div class="p-3 rounded bg-[#131722] border border-[#2a2e39]">
                    <strong class="text-[#d1d4dc] block mb-1">${adv.title}</strong>
                    <p class="text-xs text-[#787b86] leading-relaxed">${adv.detail}</p>
                </div>
            `).join('');
        }

        // Comparison Table
        const tbody = document.getElementById('comparison-tbody');
        if (tbody) {
            tbody.innerHTML = data.comparison_table.map((m) => {
                const isWinner = m.model_name === winner.model_name;
                return `
                    <tr class="${isWinner ? 'bg-[#181b27] border-l-2 border-l-[#089981] font-semibold' : 'hover:bg-[#1e222d]'} transition">
                        <td class="p-3">
                            <span class="text-[#d1d4dc] font-bold">${m.model_name}</span>
                            ${isWinner ? '<span class="ml-2 badge-green text-[10px]">SELECTED</span>' : ''}
                        </td>
                        <td class="p-3 text-textmuted">${m.model_type}</td>
                        <td class="p-3 text-white">${m['accuracy_%']}%</td>
                        <td class="p-3 text-textmuted">${formatNum(m.rmse, 4)}</td>
                        <td class="p-3 text-textmuted">${formatNum(m.mae, 4)}</td>
                        <td class="p-3 text-white">${m['directional_accuracy_%']}%</td>
                        <td class="p-3 ${m['total_return_%'] >= 0 ? 'text-green-400' : 'text-red-400'}">${formatPct(m['total_return_%'])}</td>
                        <td class="p-3 text-white">${m['win_rate_%']}%</td>
                        <td class="p-3 text-white font-bold">${formatNum(m.sharpe_ratio)}</td>
                        <td class="p-3 text-red-400">${m['max_drawdown_%']}%</td>
                        <td class="p-3 text-primary font-bold text-sm">${m.composite_score} / 100</td>
                    </tr>
                `;
            }).join('');
        }

        // Render Bar Charts
        renderModelComparisonCharts(data.comparison_table);

        // Populate Research Comparison card (Individual vs Hybrid)
        if (data.research_comparison) {
            const rc = data.research_comparison;
            const indAcc = rc['avg_individual_accuracy_%'] ?? rc.individual_avg?.directional_accuracy ?? null;
            const hybAcc = rc['avg_hybrid_accuracy_%'] ?? rc.hybrid_avg?.directional_accuracy ?? null;
            const indSharpe = rc['avg_individual_sharpe'] ?? rc.individual_avg?.sharpe ?? null;
            const hybSharpe = rc['avg_hybrid_sharpe'] ?? rc.hybrid_avg?.sharpe ?? null;
            const hypSupported = rc.hybrid_outperforms ?? rc.hypothesis_supported ?? ((hybSharpe || 0) > (indSharpe || 0));

            const el = (id) => document.getElementById(id);
            if (el('res-ind-acc')) el('res-ind-acc').textContent = indAcc !== null ? `${Number(indAcc).toFixed(1)}%` : '--';
            if (el('res-hyb-acc')) el('res-hyb-acc').textContent = hybAcc !== null ? `${Number(hybAcc).toFixed(1)}%` : '--';
            if (el('res-acc-delta') && indAcc !== null && hybAcc !== null) {
                const d = (hybAcc - indAcc).toFixed(1);
                el('res-acc-delta').textContent = (d >= 0 ? '+' : '') + d + '%';
                el('res-acc-delta').className = `font-mono font-bold text-xs mt-0.5 block ${d >= 0 ? 'text-tvgreen' : 'text-tvred'}`;
            }
            if (el('res-sharpe-delta') && indSharpe !== null && hybSharpe !== null) {
                const d = (hybSharpe - indSharpe).toFixed(2);
                el('res-sharpe-delta').textContent = (d >= 0 ? '+' : '') + d;
                el('res-sharpe-delta').className = `font-mono font-bold text-xs mt-0.5 block ${d >= 0 ? 'text-tvgreen' : 'text-tvred'}`;
            }
            const verdict = el('research-comparison-verdict');
            if (verdict && rc.verdict) verdict.textContent = rc.verdict;
            const badge = el('research-hypothesis-badge');
            if (badge) {
                badge.textContent = hypSupported ? 'Hybrid Edge Confirmed ✓' : 'Individual Edge Noted';
                badge.className = `px-2 py-0.5 rounded text-xs font-mono font-bold ${hypSupported ? 'bg-tvgreen/20 text-tvgreen' : 'bg-tvamber/20 text-tvamber'}`;
            }
        }

        // Populate "Why This Model?" Tab
        renderWhyThisModel(data);

        // Populate Sentiment Experiment
        renderSentimentExperiment(data);
    } catch (e) {
        console.error("Error in runModelComparison:", e);
        showUiToast(`Model comparison failed: ${e.message}`, 'error');
    } finally {
        showSpinner(false);
    }
}

function renderModelComparisonCharts(models) {
    const labels = models.map(m => m.model_name);
    const sharpeVals = models.map(m => m.sharpe_ratio);
    const dirAccVals = models.map(m => m['directional_accuracy_%']);
    const winRateVals = models.map(m => m['win_rate_%']);

    // Sharpe Chart
    const ctxSharpe = document.getElementById('model-sharpe-chart');
    if (ctxSharpe) {
        if (charts.sharpe) charts.sharpe.destroy();
        charts.sharpe = new Chart(ctxSharpe, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Sharpe Ratio',
                    data: sharpeVals,
                    backgroundColor: ['#2962ff', '#089981', '#8b5cf6', '#d29922'],
                    borderRadius: 2
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: { grid: { display: false }, ticks: { color: '#d1d4dc', font: { size: 11 } } },
                    y: { grid: { color: '#222631' }, ticks: { color: '#787b86' } }
                },
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        backgroundColor: '#1e222d',
                        borderColor: '#2a2e39',
                        borderWidth: 1,
                        titleColor: '#d1d4dc',
                        bodyColor: '#d1d4dc'
                    }
                }
            }
        });
    }

    // Accuracy Chart
    const ctxAcc = document.getElementById('model-accuracy-chart');
    if (ctxAcc) {
        if (charts.accuracy) charts.accuracy.destroy();
        charts.accuracy = new Chart(ctxAcc, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Directional Accuracy %',
                        data: dirAccVals,
                        backgroundColor: '#2962ff',
                        borderRadius: 2
                    },
                    {
                        label: 'Win Rate %',
                        data: winRateVals,
                        backgroundColor: '#089981',
                        borderRadius: 2
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: { grid: { display: false }, ticks: { color: '#d1d4dc', font: { size: 11 } } },
                    y: { grid: { color: '#222631' }, ticks: { color: '#787b86' }, min: 30, max: 70 }
                },
                plugins: {
                    legend: { labels: { color: '#d1d4dc', font: { size: 11 } } },
                    tooltip: {
                        backgroundColor: '#1e222d',
                        borderColor: '#2a2e39',
                        borderWidth: 1,
                        titleColor: '#d1d4dc',
                        bodyColor: '#d1d4dc'
                    }
                }
            }
        });
    }
}

// 7. Run Backtest (Tab 6)
async function runBacktest(symbol = "RELIANCE", capital = 500000, fee = 0.001, days = 15, thresh = 0.50) {
    showSpinner(true, `Running backtest simulation on ${symbol}...`);
    try {
        const res = await fetch('/api/backtest', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                symbol: symbol,
                initial_capital: capital,
                transaction_cost_pct: fee,
                holding_days: days,
                threshold: thresh
            })
        });
        if (!res.ok) throw new Error("Failed to run backtest");
        const data = await res.json();

        // Update KPIs
        document.getElementById('bt-kpi-initial').textContent = formatINR(data.initial_capital);
        document.getElementById('bt-kpi-final').textContent = formatINR(data.final_capital);
        
        const pEl = document.getElementById('bt-kpi-profit');
        pEl.textContent = formatINR(data.net_profit);
        pEl.className = data.net_profit >= 0 ? 'font-mono font-bold text-sm text-green-400 mt-1 block' : 'font-mono font-bold text-sm text-red-400 mt-1 block';

        const retEl = document.getElementById('bt-kpi-return');
        retEl.textContent = formatPct(data['total_return_%']);
        retEl.className = data['total_return_%'] >= 0 ? 'font-mono font-bold text-sm text-green-400 mt-1 block' : 'font-mono font-bold text-sm text-red-400 mt-1 block';

        document.getElementById('bt-kpi-winrate').textContent = `${data['win_rate_%']}%`;
        document.getElementById('bt-kpi-sharpe').textContent = formatNum(data.sharpe_ratio);
        document.getElementById('bt-kpi-maxdd').textContent = `${data['max_drawdown_%']}%`;
        document.getElementById('bt-kpi-pf').textContent = formatNum(data.profit_factor);
        document.getElementById('bt-kpi-rr').textContent = `${data.risk_reward_ratio}:1`;
        document.getElementById('bt-kpi-trades').textContent = data.total_trades;

        // Render Backtest Equity Chart
        renderBacktestEquityChart(data.equity_curve);

        // Render Trade Log
        const tbody = document.getElementById('backtest-tradelog-tbody');
        if (tbody && data.trade_log) {
            tbody.innerHTML = data.trade_log.map(t => `
                <tr class="hover:bg-cardbg/80 transition">
                    <td class="p-3 text-textmuted">${t.entry_date}</td>
                    <td class="p-3 text-textmuted">${t.exit_date}</td>
                    <td class="p-3 text-white font-mono">${formatINR(t.entry_price)}</td>
                    <td class="p-3 text-white font-mono">${formatINR(t.exit_price)}</td>
                    <td class="p-3 text-white font-mono">${t.shares}</td>
                    <td class="p-3 font-mono font-bold ${t.profit >= 0 ? 'text-green-400' : 'text-red-400'}">${formatINR(t.profit)}</td>
                    <td class="p-3 font-mono font-bold ${t['return_%'] >= 0 ? 'text-green-400' : 'text-red-400'}">${formatPct(t['return_%'])}</td>
                    <td class="p-3 text-textmuted">${t.reason}</td>
                </tr>
            `).join('');
        }
    } catch (e) {
        console.error("Error in runBacktest:", e);
        showUiToast(`Backtest simulation failed: ${e.message}`, 'error');
    } finally {
        showSpinner(false);
    }
}

function renderBacktestEquityChart(equityCurve) {
    const ctx = document.getElementById('backtest-equity-chart');
    if (!ctx) return;
    if (charts.backtest) charts.backtest.destroy();

    const labels = equityCurve.map(d => d.date);
    const eqVals = equityCurve.map(d => d.equity);
    const benchVals = equityCurve.map(d => d.benchmark_equity);

    charts.backtest = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Strategy Simulated Equity (₹)',
                    data: eqVals,
                    borderColor: '#089981',
                    backgroundColor: 'rgba(8, 153, 129, 0.08)',
                    fill: true,
                    tension: 0.1,
                    borderWidth: 2,
                    pointRadius: 0
                },
                {
                    label: 'Buy & Hold Benchmark (₹)',
                    data: benchVals,
                    borderColor: '#787b86',
                    borderDash: [4, 4],
                    fill: false,
                    tension: 0.1,
                    borderWidth: 1.5,
                    pointRadius: 0
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            scales: {
                x: { grid: { color: '#222631' }, ticks: { color: '#787b86', maxTicksLimit: 12 } },
                y: {
                    grid: { color: '#222631' },
                    ticks: { color: '#787b86', callback: (val) => formatINR(val) }
                }
            },
            plugins: {
                legend: { labels: { color: '#d1d4dc', font: { size: 11 } } },
                tooltip: {
                    backgroundColor: '#1e222d',
                    borderColor: '#2a2e39',
                    borderWidth: 1,
                    titleColor: '#d1d4dc',
                    bodyColor: '#d1d4dc',
                    callbacks: {
                        label: (ctx) => `${ctx.dataset.label}: ${formatINR(ctx.raw)}`
                    }
                }
            }
        }
    });
}

// ======================================================================
// TAB 7: DAILY BEST STOCK SCANNER
// ======================================================================

async function loadDailyScanner() {
    const loading = document.getElementById('scanner-loading');
    const results = document.getElementById('scanner-results');
    const btn = document.getElementById('btn-run-scanner');
    if (loading) loading.classList.remove('hidden');
    if (btn) btn.disabled = true;
    if (results) results.innerHTML = '';

    try {
        const res = await fetch('/api/scan-stocks', { method: 'POST' });
        if (!res.ok) throw new Error('Scanner failed');
        const data = await res.json();

        let html = `<div class="text-xs text-tvmuted font-mono mb-3">Scan Date: <span class="text-white">${data.scan_date}</span> &bull; Stocks Analyzed: <span class="text-white">${data.total_scanned}</span> &bull; Benchmark: <span class="text-white">${data.benchmark_index}</span></div>`;

        html += '<div class="space-y-3">';
        data.ranked_stocks.forEach((s, idx) => {
            const predColor = s.prediction === 'BUY' ? 'text-[#089981] bg-[#089981]/10 border-[#089981]/30' : (s.prediction === 'SELL' ? 'text-[#f23645] bg-[#f23645]/10 border-[#f23645]/30' : 'text-[#ff9800] bg-[#ff9800]/10 border-[#ff9800]/30');
            const scoreColor = s.reliability_score >= 80 ? '#089981' : (s.reliability_score >= 65 ? '#ff9800' : '#f23645');
            const sentEmoji = s.news_sentiment.overall_score > 0.1 ? '📈' : (s.news_sentiment.overall_score < -0.1 ? '📉' : '➡️');

            html += `
            <div class="card p-4 border-l-2" style="border-left-color: ${scoreColor}">
                <div class="flex items-start justify-between mb-3">
                    <div class="flex items-center gap-3">
                        <span class="text-xl font-bold text-white font-mono">#${idx + 1}</span>
                        <div>
                            <span class="text-white font-bold font-mono text-sm">${s.symbol}</span>
                            <span class="text-tvmuted text-[10px] ml-2">${s.sector}</span>
                            <div class="text-tvmuted text-xs mt-0.5 font-mono">${formatINR(s.price)}</div>
                        </div>
                        <span class="px-2 py-0.5 rounded text-[10px] font-bold border ${predColor}">${s.prediction}</span>
                    </div>
                    <div class="text-right">
                        <div class="text-xs text-tvmuted font-mono">Reliability Score</div>
                        <div class="text-2xl font-bold font-mono" style="color: ${scoreColor}">${s.reliability_score}</div>
                        <div class="text-[10px] text-tvmuted font-mono">/ 100</div>
                    </div>
                </div>
                <div class="w-full bg-[#131722] rounded-full h-2 mb-3">
                    <div class="h-2 rounded-full transition-all" style="width: ${Math.min(100, s.reliability_score)}%; background-color: ${scoreColor}"></div>
                </div>
                <div class="grid grid-cols-3 sm:grid-cols-6 gap-2 text-[10px] font-mono mb-3">
                    <div><span class="text-tvmuted block">Expected Ret</span><span class="text-white">${formatPct(s['expected_return_%'])}</span></div>
                    <div><span class="text-tvmuted block">Confidence</span><span class="text-white">${s['confidence_%']}%</span></div>
                    <div><span class="text-tvmuted block">Win Rate</span><span class="text-white">${s['win_rate_%']}%</span></div>
                    <div><span class="text-tvmuted block">Sharpe</span><span class="text-white">${formatNum(s.sharpe_ratio)}</span></div>
                    <div><span class="text-tvmuted block">Risk/Reward</span><span class="text-white">${s.risk_reward}</span></div>
                    <div><span class="text-tvmuted block">Sentiment</span><span class="text-white">${sentEmoji} ${(s.news_sentiment.overall_score >= 0 ? '+' : '') + s.news_sentiment.overall_score.toFixed(2)}</span></div>
                </div>
                <div class="text-[11px] text-tvmuted space-y-1">
                    ${s.reasons.map(r => '<div class="flex items-start gap-1.5"><span class="text-tvblue mt-0.5">›</span><span>' + r + '</span></div>').join('')}
                </div>
            </div>`;
        });
        html += '</div>';
        if (results) results.innerHTML = html;
        loadScanHistory();
    } catch (e) {
        console.error('Scanner error:', e);
        if (results) results.innerHTML = '<p class="text-xs text-[#f23645] text-center py-4 font-mono">Scanner failed. Check server console.</p>';
    } finally {
        if (loading) loading.classList.add('hidden');
        if (btn) btn.disabled = false;
    }
}

async function loadScanHistory() {
    const container = document.getElementById('scan-history-container');
    if (!container) return;
    try {
        const res = await fetch('/api/scan-history');
        if (!res.ok) throw new Error('History fetch failed');
        const data = await res.json();

        let html = `
        <div class="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-7 gap-2 mb-4">
            <div class="card p-2.5"><span class="text-tvmuted text-[10px] block font-mono">TOTAL CALLS</span><span class="font-mono font-bold text-xs text-white">${data.total_recommendations}</span></div>
            <div class="card p-2.5"><span class="text-tvmuted text-[10px] block font-mono">WINNING</span><span class="font-mono font-bold text-xs text-[#089981]">${data.winning_picks}</span></div>
            <div class="card p-2.5"><span class="text-tvmuted text-[10px] block font-mono">LOSING</span><span class="font-mono font-bold text-xs text-[#f23645]">${data.losing_picks}</span></div>
            <div class="card p-2.5"><span class="text-tvmuted text-[10px] block font-mono">WIN RATE</span><span class="font-mono font-bold text-xs text-white">${data['realized_win_rate_%']}%</span></div>
            <div class="card p-2.5"><span class="text-tvmuted text-[10px] block font-mono">AVG RETURN</span><span class="font-mono font-bold text-xs ${data['average_return_%'] >= 0 ? 'text-[#089981]' : 'text-[#f23645]'}">${formatPct(data['average_return_%'])}</span></div>
            <div class="card p-2.5"><span class="text-tvmuted text-[10px] block font-mono">BEST PICK</span><span class="font-mono font-bold text-xs text-[#089981]">${data.best_pick.symbol} ${formatPct(data.best_pick['return_%'])}</span></div>
            <div class="card p-2.5"><span class="text-tvmuted text-[10px] block font-mono">WORST PICK</span><span class="font-mono font-bold text-xs text-[#f23645]">${data.worst_pick.symbol} ${formatPct(data.worst_pick['return_%'])}</span></div>
        </div>`;

        if (data.history && data.history.length > 0) {
            html += '<div class="overflow-x-auto max-h-60"><table class="w-full text-left"><thead class="sticky top-0"><tr><th>Date</th><th>Symbol</th><th>Signal</th><th>Expected</th><th>Realized</th><th>Score</th><th>Status</th></tr></thead><tbody class="font-mono">';
            data.history.forEach(day => {
                (day.picks || []).forEach(p => {
                    const sc = p.status === 'WIN' ? 'text-[#089981]' : 'text-[#f23645]';
                    html += '<tr class="hover:bg-[#1e222d]"><td class="p-2 text-tvmuted">' + day.date + '</td><td class="p-2 text-white font-bold">' + p.symbol + '</td><td class="p-2"><span class="px-1.5 py-0.5 rounded text-[10px] font-bold ' + (p.prediction === 'BUY' ? 'text-[#089981] bg-[#089981]/10' : (p.prediction === 'SELL' ? 'text-[#f23645] bg-[#f23645]/10' : 'text-[#ff9800] bg-[#ff9800]/10')) + '">' + p.prediction + '</span></td><td class="p-2 text-tvmuted">' + formatPct(p['expected_return_%']) + '</td><td class="p-2 ' + ((p['realized_return_%'] || 0) >= 0 ? 'text-[#089981]' : 'text-[#f23645]') + '">' + formatPct(p['realized_return_%'] || 0) + '</td><td class="p-2 text-white">' + (p.reliability_score || '--') + '</td><td class="p-2 ' + sc + ' font-bold">' + (p.status || '--') + '</td></tr>';
                });
            });
            html += '</tbody></table></div>';
        }
        container.innerHTML = html;
    } catch (e) {
        console.error('Scan history error:', e);
        container.innerHTML = '<p class="text-xs text-tvmuted text-center py-4 font-mono">Unable to load scan history.</p>';
    }
}

// ======================================================================
// TAB 8: WHY THIS MODEL?
// ======================================================================

function renderWhyThisModel(benchmarkData) {
    const container = document.getElementById('why-model-container');
    if (!container || !benchmarkData) return;
    const why = benchmarkData.why_selected_model;
    const winner = benchmarkData.winner;
    const models = benchmarkData.comparison_table;

    let html = '<div class="card p-5 border-l-2 border-l-[#089981] mb-4">';
    html += '<h2 class="text-base font-bold text-white font-mono mb-1">' + why.headline + '</h2>';
    html += '<p class="text-xs text-tvmuted leading-relaxed mb-4">' + why.summary + '</p>';
    html += '<div class="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-2 mb-4">';
    html += '<div class="p-2.5 rounded bg-[#131722] border border-[#2a2e39]"><span class="text-tvmuted text-[10px] block font-mono">COMPOSITE SCORE</span><span class="font-mono font-bold text-sm text-white">' + winner.composite_score + ' / 100</span></div>';
    html += '<div class="p-2.5 rounded bg-[#131722] border border-[#2a2e39]"><span class="text-tvmuted text-[10px] block font-mono">SHARPE</span><span class="font-mono font-bold text-sm text-white">' + formatNum(winner.sharpe_ratio) + '</span></div>';
    html += '<div class="p-2.5 rounded bg-[#131722] border border-[#2a2e39]"><span class="text-tvmuted text-[10px] block font-mono">DIR. ACCURACY</span><span class="font-mono font-bold text-sm text-white">' + winner['directional_accuracy_%'] + '%</span></div>';
    html += '<div class="p-2.5 rounded bg-[#131722] border border-[#2a2e39]"><span class="text-tvmuted text-[10px] block font-mono">RETURN</span><span class="font-mono font-bold text-sm text-[#089981]">' + formatPct(winner['total_return_%']) + '</span></div>';
    html += '<div class="p-2.5 rounded bg-[#131722] border border-[#2a2e39]"><span class="text-tvmuted text-[10px] block font-mono">WIN RATE</span><span class="font-mono font-bold text-sm text-white">' + winner['win_rate_%'] + '%</span></div>';
    html += '<div class="p-2.5 rounded bg-[#131722] border border-[#2a2e39]"><span class="text-tvmuted text-[10px] block font-mono">MAX DRAWDOWN</span><span class="font-mono font-bold text-sm text-[#f23645]">' + winner['max_drawdown_%'] + '%</span></div>';
    html += '</div>';
    html += '<h3 class="text-xs font-bold text-white uppercase tracking-wider font-mono mb-2">Key Advantages</h3><div class="space-y-2 mb-4">';
    why.key_advantages.forEach(adv => {
        html += '<div class="p-3 rounded bg-[#131722] border border-[#2a2e39]"><strong class="text-[#d1d4dc] text-xs block mb-1">' + adv.title + '</strong><p class="text-[11px] text-tvmuted leading-relaxed">' + adv.detail + '</p></div>';
    });
    html += '</div></div>';

    // Full 6-Model Comparison Table
    html += '<div class="card overflow-hidden"><div class="px-4 py-2.5 border-b border-tvborder bg-tvheader"><span class="text-xs font-bold text-white font-mono uppercase tracking-wide">All 6 Candidate Models — Ranked by Composite Score</span></div>';
    html += '<div class="overflow-x-auto"><table class="w-full text-left"><thead class="sticky top-0"><tr><th>Rank</th><th>Model</th><th>Type</th><th>Accuracy</th><th>Dir. Acc.</th><th>Return</th><th>Win Rate</th><th>Sharpe</th><th>Score</th></tr></thead><tbody class="font-mono">';
    models.forEach((m, i) => {
        const isWin = m.model_name === winner.model_name;
        html += '<tr class="' + (isWin ? 'bg-[#181b27] border-l-2 border-l-[#089981]' : 'hover:bg-[#1e222d]') + '">';
        html += '<td class="p-2.5 text-white font-bold">#' + (i + 1) + '</td>';
        html += '<td class="p-2.5 text-white font-bold">' + m.model_name + (isWin ? ' <span class="ml-1 text-[10px] text-[#089981] bg-[#089981]/10 px-1.5 py-0.5 rounded">SELECTED</span>' : '') + '</td>';
        html += '<td class="p-2.5 text-tvmuted">' + m.model_type + '</td>';
        html += '<td class="p-2.5 text-white">' + m['accuracy_%'] + '%</td>';
        html += '<td class="p-2.5 text-white">' + m['directional_accuracy_%'] + '%</td>';
        html += '<td class="p-2.5 ' + (m['total_return_%'] >= 0 ? 'text-[#089981]' : 'text-[#f23645]') + '">' + formatPct(m['total_return_%']) + '</td>';
        html += '<td class="p-2.5 text-white">' + m['win_rate_%'] + '%</td>';
        html += '<td class="p-2.5 text-white">' + formatNum(m.sharpe_ratio) + '</td>';
        html += '<td class="p-2.5 text-[#2962ff] font-bold">' + m.composite_score + '</td></tr>';
    });
    html += '</tbody></table></div></div>';
    container.innerHTML = html;
}

// ======================================================================
// TAB 9: NEWS SENTIMENT
// ======================================================================

async function loadNewsSentiment(symbol) {
    symbol = symbol || 'RELIANCE';
    try {
        const res = await fetch('/api/news-sentiment?symbol=' + symbol);
        if (!res.ok) throw new Error('Sentiment fetch failed');
        const data = await res.json();
        const s = data.sentiment_summary;

        const el = (id) => document.getElementById(id);
        const scoreEl = el('sent-overall');
        if (scoreEl) { scoreEl.textContent = (s.overall_score >= 0 ? '+' : '') + s.overall_score.toFixed(3); scoreEl.className = 'font-mono font-bold text-xs mt-0.5 block ' + (s.overall_score > 0.05 ? 'text-[#089981]' : (s.overall_score < -0.05 ? 'text-[#f23645]' : 'text-tvmuted')); }
        if (el('sent-positive')) el('sent-positive').textContent = s.positive_count;
        if (el('sent-negative')) el('sent-negative').textContent = s.negative_count;
        if (el('sent-neutral')) el('sent-neutral').textContent = s.neutral_count;
        if (el('sent-count')) el('sent-count').textContent = s.article_count;
        const trendEl = el('sent-trend');
        if (trendEl) { trendEl.textContent = s.recent_trend.charAt(0).toUpperCase() + s.recent_trend.slice(1); trendEl.className = 'font-mono font-bold text-xs mt-0.5 block ' + (s.recent_trend === 'improving' ? 'text-[#089981]' : (s.recent_trend === 'declining' ? 'text-[#f23645]' : 'text-tvblue')); }

        // Sentiment distribution chart
        const ctx = document.getElementById('sentiment-chart');
        if (ctx) {
            if (charts.sentiment) charts.sentiment.destroy();
            charts.sentiment = new Chart(ctx, {
                type: 'doughnut',
                data: { labels: ['Positive', 'Negative', 'Neutral'], datasets: [{ data: [s.positive_count, s.negative_count, s.neutral_count], backgroundColor: ['#089981', '#f23645', '#787b86'], borderColor: '#1e222d', borderWidth: 2 }] },
                options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: 'bottom', labels: { color: '#d1d4dc', font: { size: 11 } } } } }
            });
        }

        // Headlines table
        const tbody = document.getElementById('sentiment-headlines-tbody');
        if (tbody && s.scored_headlines) {
            tbody.innerHTML = s.scored_headlines.map(h => {
                const lc = h.label === 'positive' ? 'text-[#089981] bg-[#089981]/10' : (h.label === 'negative' ? 'text-[#f23645] bg-[#f23645]/10' : 'text-tvmuted bg-[#2a2e39]');
                return '<tr class="hover:bg-[#1e222d]"><td class="p-2 ' + (h.score > 0 ? 'text-[#089981]' : (h.score < 0 ? 'text-[#f23645]' : 'text-tvmuted')) + '">' + (h.score >= 0 ? '+' : '') + h.score.toFixed(3) + '</td><td class="p-2"><span class="px-1.5 py-0.5 rounded text-[10px] font-bold ' + lc + '">' + h.label.toUpperCase() + '</span></td><td class="p-2 text-tvtext text-[11px]">' + h.title + '</td><td class="p-2 text-tvmuted text-[10px]">' + h.source + '</td><td class="p-2 text-tvmuted text-[10px]">' + h.date + '</td></tr>';
            }).join('');
        }
    } catch (e) {
        console.error('News sentiment error:', e);
    }
}

function renderSentimentExperiment(benchmarkData) {
    const container = document.getElementById('sentiment-experiment-container');
    if (!container || !benchmarkData || !benchmarkData.sentiment_experiment) return;
    const exp = benchmarkData.sentiment_experiment;
    const mo = exp.market_only;
    const mn = exp.market_plus_news || mo;

    if (exp.status === 'no_historical_sentiment_corpus') {
        container.innerHTML = `
            <div class="card p-4 border-l-2 border-l-[#ff9800]">
                <div class="flex items-center justify-between mb-2">
                    <h4 class="text-xs font-bold text-[#ff9800] font-mono uppercase">Historical News Sentiment Evaluation — Honest Disclosure</h4>
                    <span class="px-2 py-0.5 rounded text-[10px] font-mono bg-[#ff9800]/15 text-[#ff9800]">NO HISTORICAL CORPUS</span>
                </div>
                <p class="text-xs text-tvmuted leading-relaxed font-mono">${exp.verdict}</p>
            </div>
        `;
        return;
    }

    const metrics = ['directional_accuracy_%', 'total_return_%', 'win_rate_%', 'sharpe_ratio', 'max_drawdown_%', 'profit_factor'];
    const labels = ['Dir. Accuracy', 'Total Return', 'Win Rate', 'Sharpe Ratio', 'Max Drawdown', 'Profit Factor'];

    let html = '<div class="grid grid-cols-1 md:grid-cols-2 gap-4 mb-4">';
    html += '<div class="card p-4 border-t-2 border-t-[#ff9800]"><h4 class="text-xs font-bold text-[#ff9800] font-mono mb-3">MODEL A — MARKET DATA ONLY</h4><div class="space-y-2">';
    metrics.forEach((m, i) => { html += '<div class="flex justify-between text-xs font-mono"><span class="text-tvmuted">' + labels[i] + '</span><span class="text-white">' + (typeof mo[m] === 'number' ? (m.includes('%') ? mo[m] + '%' : formatNum(mo[m])) : (mo[m] || '--')) + '</span></div>'; });
    html += '</div></div>';
    html += '<div class="card p-4 border-t-2 border-t-[#2962ff]"><h4 class="text-xs font-bold text-[#2962ff] font-mono mb-3">MODEL B — MARKET + NEWS SENTIMENT</h4><div class="space-y-2">';
    metrics.forEach((m, i) => { html += '<div class="flex justify-between text-xs font-mono"><span class="text-tvmuted">' + labels[i] + '</span><span class="text-white">' + (typeof mn[m] === 'number' ? (m.includes('%') ? mn[m] + '%' : formatNum(mn[m])) : (mn[m] || '--')) + '</span></div>'; });
    html += '</div></div></div>';

    html += '<div class="card p-4 border-l-2 ' + (exp['delta_directional_accuracy_%'] > 0 ? 'border-l-[#089981]' : 'border-l-[#f23645]') + '">';
    html += '<div class="grid grid-cols-3 gap-3 mb-3">';
    html += '<div class="text-center"><span class="text-tvmuted text-[10px] block font-mono">Δ DIR. ACCURACY</span><span class="font-mono font-bold text-sm ' + (exp['delta_directional_accuracy_%'] > 0 ? 'text-[#089981]' : 'text-[#f23645]') + '">' + (exp['delta_directional_accuracy_%'] > 0 ? '+' : '') + exp['delta_directional_accuracy_%'] + '%</span></div>';
    html += '<div class="text-center"><span class="text-tvmuted text-[10px] block font-mono">Δ RETURN</span><span class="font-mono font-bold text-sm ' + (exp['delta_return_%'] > 0 ? 'text-[#089981]' : 'text-[#f23645]') + '">' + (exp['delta_return_%'] > 0 ? '+' : '') + exp['delta_return_%'] + '%</span></div>';
    html += '<div class="text-center"><span class="text-tvmuted text-[10px] block font-mono">Δ SHARPE</span><span class="font-mono font-bold text-sm ' + (exp.delta_sharpe > 0 ? 'text-[#089981]' : 'text-[#f23645]') + '">' + (exp.delta_sharpe > 0 ? '+' : '') + exp.delta_sharpe + '</span></div>';
    html += '</div>';
    html += '<p class="text-xs text-tvmuted leading-relaxed font-mono">' + exp.verdict + '</p></div>';
    container.innerHTML = html;
}

// ======================================================================
// RESEARCH MODULE FUNCTIONS (Ablation, Walk-Forward, Robustness)
// ======================================================================

async function runAblationStudy(symbol = 'RELIANCE') {
    const container = document.getElementById('ablation-results-container');
    if (!container) return;
    container.innerHTML = '<div class="card p-4 text-center"><div class="w-5 h-5 border-2 border-tvblue border-t-transparent rounded-full animate-spin mx-auto mb-2"></div><p class="text-xs text-tvmuted font-mono">Running 5-stage ablation analysis on ' + symbol + '...</p></div>';
    showSpinner(true, `Running Ablation Study on ${symbol} (5 feature stages)...`);
    try {
        const res = await fetch(`/api/ablation-study?symbol=${encodeURIComponent(symbol)}`);
        if (!res.ok) throw new Error('Ablation study failed');
        const data = await res.json();
        const stages = data.ablation_table || data.stages || [];

        let html = `<div class="card overflow-hidden">
            <div class="px-4 py-2.5 border-b border-tvborder bg-tvheader flex items-center justify-between">
                <div>
                    <span class="text-xs font-bold text-white font-mono uppercase tracking-wide">5-Stage Ablation Study — Feature Attribution Analysis</span>
                    <p class="text-[11px] text-tvmuted mt-0.5">Measures incremental performance delta contributed by each feature layer</p>
                </div>
                <span class="text-[11px] text-tvblue font-mono">${symbol}</span>
            </div>
            <div class="overflow-x-auto">
            <table class="w-full text-left">
            <thead><tr>
                <th>Stage</th><th>Feature Set</th>
                <th class="text-right">Dir Acc</th><th class="text-right">Total Return</th>
                <th class="text-right">Sharpe</th><th class="text-right">Δ Acc</th><th class="text-right">Δ Sharpe</th>
            </tr></thead>
            <tbody class="font-mono">`;

        stages.forEach((s, i) => {
            const deltaAcc = s['delta_acc_%'] ?? s['delta_accuracy_%'];
            const deltaSharpe = s.delta_sharpe;
            const name = s.experiment_name || s.stage_name || `Stage ${i + 1}`;
            html += `<tr class="hover:bg-[#1e222d]">
                <td class="p-2.5 text-white font-bold">${i + 1}</td>
                <td class="p-2.5 text-white"><strong>${name}</strong><span class="text-[10px] text-tvmuted block">${s.features_used || ''}</span></td>
                <td class="p-2.5 text-right text-white">${s['directional_accuracy_%']}%</td>
                <td class="p-2.5 text-right ${s['total_return_%'] >= 0 ? 'text-tvgreen' : 'text-tvred'}">${formatPct(s['total_return_%'])}</td>
                <td class="p-2.5 text-right text-white">${formatNum(s.sharpe_ratio)}</td>
                <td class="p-2.5 text-right ${deltaAcc >= 0 ? 'text-tvgreen' : 'text-tvred'}">${deltaAcc != null ? (deltaAcc >= 0 ? '+' : '') + deltaAcc + '%' : '--'}</td>
                <td class="p-2.5 text-right ${deltaSharpe >= 0 ? 'text-tvgreen' : 'text-tvred'}">${deltaSharpe != null ? (deltaSharpe >= 0 ? '+' : '') + formatNum(deltaSharpe) : '--'}</td>
            </tr>`;
        });

        html += `</tbody></table></div>`;
        const finding = data.summary?.research_finding || data.conclusion || '';
        if (finding) html += `<div class="p-3 border-t border-tvborder bg-tvbase/50"><p class="text-xs text-tvmuted font-mono">${finding}</p></div>`;
        html += `</div>`;
        container.innerHTML = html;
    } catch (e) {
        container.innerHTML = `<div class="card p-4"><p class="text-xs text-tvred text-center font-mono">Ablation study failed: ${e.message}</p></div>`;
        console.error('Ablation error:', e);
    } finally {
        showSpinner(false);
    }
}

async function runWalkForward(symbol = 'RELIANCE') {
    const container = document.getElementById('walkforward-results-container');
    if (!container) return;
    container.innerHTML = '<div class="card p-4 text-center"><div class="w-5 h-5 border-2 border-tvblue border-t-transparent rounded-full animate-spin mx-auto mb-2"></div><p class="text-xs text-tvmuted font-mono">Running 3-fold walk-forward validation on ' + symbol + '...</p></div>';
    showSpinner(true, `Running Walk-Forward Validation on ${symbol} (3 chronological folds)...`);
    try {
        const res = await fetch(`/api/walk-forward?symbol=${encodeURIComponent(symbol)}`);
        if (!res.ok) throw new Error('Walk-forward validation failed');
        const data = await res.json();
        const folds = data.folds || [];
        const stabScore = data.summary?.walk_forward_stability_score ?? data.stability_score ?? '--';

        let html = `<div class="card overflow-hidden">
            <div class="px-4 py-2.5 border-b border-tvborder bg-tvheader flex items-center justify-between">
                <div>
                    <span class="text-xs font-bold text-white font-mono uppercase tracking-wide">Walk-Forward Chronological Validation — Temporal Stability Test</span>
                    <p class="text-[11px] text-tvmuted mt-0.5">Expanding-window validation across 3 sequential market regimes</p>
                </div>
                <div class="text-right font-mono">
                    <span class="text-[10px] text-tvmuted block">STABILITY SCORE</span>
                    <span class="text-sm font-bold text-tvblue">${stabScore} / 100</span>
                </div>
            </div>
            <div class="overflow-x-auto">
            <table class="w-full text-left">
            <thead><tr>
                <th>Fold</th><th>Period</th>
                <th class="text-right">Dir Acc</th><th class="text-right">Return</th>
                <th class="text-right">Sharpe</th><th class="text-right">Max DD</th>
            </tr></thead>
            <tbody class="font-mono">`;

        folds.forEach((f, i) => {
            const period = f.period || (f.start_date ? `${f.start_date} → ${f.end_date}` : `Fold ${i + 1}`);
            html += `<tr class="hover:bg-[#1e222d]">
                <td class="p-2.5 text-white font-bold">${f.fold_name || `Fold ${i + 1}`}</td>
                <td class="p-2.5 text-tvmuted">${period}</td>
                <td class="p-2.5 text-right text-white">${f['directional_accuracy_%']}%</td>
                <td class="p-2.5 text-right ${f['total_return_%'] >= 0 ? 'text-tvgreen' : 'text-tvred'}">${formatPct(f['total_return_%'])}</td>
                <td class="p-2.5 text-right text-white">${formatNum(f.sharpe_ratio)}</td>
                <td class="p-2.5 text-right text-tvred">${f['max_drawdown_%']}%</td>
            </tr>`;
        });

        html += `</tbody></table></div>`;
        const verdict = data.summary?.verdict || data.conclusion || '';
        if (verdict) html += `<div class="p-3 border-t border-tvborder bg-tvbase/50"><p class="text-xs text-tvmuted font-mono">${verdict}</p></div>`;
        html += `</div>`;
        container.innerHTML = html;
    } catch (e) {
        container.innerHTML = `<div class="card p-4"><p class="text-xs text-tvred text-center font-mono">Walk-forward validation failed: ${e.message}</p></div>`;
        console.error('Walk-forward error:', e);
    } finally {
        showSpinner(false);
    }
}

async function runRobustnessTest(symbol = 'RELIANCE') {
    const container = document.getElementById('robustness-results-container');
    if (!container) return;
    container.innerHTML = '<div class="card p-4 text-center"><div class="w-5 h-5 border-2 border-tvblue border-t-transparent rounded-full animate-spin mx-auto mb-2"></div><p class="text-xs text-tvmuted font-mono">Running robustness stress matrix on ' + symbol + '...</p></div>';
    showSpinner(true, `Running Robustness Stress Test on ${symbol}...`);
    try {
        const res = await fetch(`/api/robustness-test?symbol=${encodeURIComponent(symbol)}`);
        if (!res.ok) throw new Error('Robustness test failed');
        const data = await res.json();

        const score = data.robustness_score ?? 0;
        const scoreColor = (score >= 70) ? '#089981' : ((score >= 50) ? '#ff9800' : '#f23645');
        let html = `<div class="card overflow-hidden">
            <div class="px-4 py-2.5 border-b border-tvborder bg-tvheader flex items-center justify-between">
                <div>
                    <span class="text-xs font-bold text-white font-mono uppercase tracking-wide">Robustness Stress Test — Market Regime & Fee Sensitivity</span>
                    <p class="text-[11px] text-tvmuted mt-0.5">Evaluated across 3 fee tiers, 3 signal thresholds, and market regimes (Bull/Bear/Sideways)</p>
                </div>
                <div class="text-right font-mono">
                    <span class="text-[10px] text-tvmuted block">ROBUSTNESS SCORE</span>
                    <span class="text-sm font-bold" style="color: ${scoreColor}">${score} / 100</span>
                </div>
            </div>
            <div class="p-4 grid grid-cols-1 md:grid-cols-3 gap-4">`;

        // 1. Cost Sensitivity
        const costs = data.cost_sensitivity || [];
        if (costs.length > 0) {
            html += `<div>
                <h4 class="text-[10px] text-tvmuted font-mono uppercase tracking-wider mb-2">Fee Sensitivity Analysis</h4>
                <div class="space-y-1">`;
            costs.forEach(c => {
                html += `<div class="flex justify-between text-xs font-mono py-1 border-b border-tvborder/50">
                    <span class="text-tvmuted">${c.fee_label || `Fee ${(c.cost_pct*100).toFixed(2)}%`}</span>
                    <span class="${c['total_return_%'] >= 0 ? 'text-tvgreen' : 'text-tvred'} font-bold">${formatPct(c['total_return_%'])}</span>
                    <span class="${(c.sharpe_ratio ?? 0) >= 0.5 ? 'text-tvgreen' : 'text-tvred'}">Sharpe: ${formatNum(c.sharpe_ratio ?? 0)}</span>
                </div>`;
            });
            html += `</div></div>`;
        }

        // 2. Threshold Sensitivity
        const thresholds = data.threshold_sensitivity || [];
        if (thresholds.length > 0) {
            html += `<div>
                <h4 class="text-[10px] text-tvmuted font-mono uppercase tracking-wider mb-2">Threshold Sensitivity</h4>
                <div class="space-y-1">`;
            thresholds.forEach(t => {
                html += `<div class="flex justify-between text-xs font-mono py-1 border-b border-tvborder/50">
                    <span class="text-tvmuted">Cutoff ${t.threshold}</span>
                    <span class="${t['total_return_%'] >= 0 ? 'text-tvgreen' : 'text-tvred'} font-bold">${formatPct(t['total_return_%'])}</span>
                    <span class="text-white">Win: ${t['win_rate_%']}%</span>
                </div>`;
            });
            html += `</div></div>`;
        }

        // 3. Regime Sensitivity
        const regimes = data.regime_sensitivity || [];
        if (regimes.length > 0) {
            html += `<div>
                <h4 class="text-[10px] text-tvmuted font-mono uppercase tracking-wider mb-2">Regime Stress Test</h4>
                <div class="space-y-1">`;
            regimes.forEach(r => {
                html += `<div class="flex justify-between text-xs font-mono py-1 border-b border-tvborder/50">
                    <span class="text-tvmuted">${r.regime}</span>
                    <span class="text-white font-bold">${r['accuracy_%']}% DirAcc</span>
                    <span class="text-tvmuted text-[10px]">(${r.samples} bars)</span>
                </div>`;
            });
            html += `</div></div>`;
        }

        html += `</div>`;
        if (data.verdict) html += `<div class="px-4 pb-3 border-t border-tvborder"><p class="text-xs text-tvmuted font-mono mt-3">${data.verdict}</p></div>`;
        html += `</div>`;
        container.innerHTML = html;
    } catch (e) {
        container.innerHTML = `<div class="card p-4"><p class="text-xs text-tvred text-center font-mono">Robustness test failed: ${e.message}</p></div>`;
        console.error('Robustness error:', e);
    } finally {
        showSpinner(false);
    }
}
