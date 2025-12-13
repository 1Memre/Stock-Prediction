// Debug Logger
function log(msg) {
    console.log("[App]", msg);
}

// 1. Load Trades IMMEDIATELY (Before Chart)
async function loadTrades() {
    try {
        log("Fetching Trades...");
        const res = await fetch('/api/trades');
        const data = await res.json();
        const tbody = document.querySelector('#trade-table tbody');
        
        if (data.trades && data.trades.length > 0) {
            let html = "";
            data.trades.forEach(t => {
                const action = t.Action || t.action || "UNKNOWN";
                const color = String(action).toUpperCase().includes('BUY') ? '#10b981' : '#ef4444';
                
                const pnl = t.PnL || "-";
                // Color PnL (Value > $100 is Profit)
                let pnlColor = "#94a3b8"; // Gray
                if (pnl !== "-") {
                    const val = parseFloat(pnl.replace("$", ""));
                    if (val > 100) pnlColor = "#10b981"; // Green
                    if (val < 100) pnlColor = "#ef4444"; // Red
                }

                html += `<tr>
                    <td>${t.Timestamp.split(' ')[1] || t.Timestamp}</td>
                    <td style="color:${color}">${action}</td>
                    <td>$${parseFloat(t.Price).toFixed(2)}</td>
                    <td style="color:${pnlColor}; font-weight:bold;">${pnl}</td>
                    <td>${t.Prediction}</td>
                    <td>$${parseFloat(t.Balance).toFixed(2)}</td>
                </tr>`;
            });
            tbody.innerHTML = html;
        } else {
            tbody.innerHTML = '<tr><td colspan="5" style="text-align:center;">No trades yet.</td></tr>';
        }
    } catch(e) {
        console.error("Trade Error:", e);
    }
}
loadTrades(); // Run Now

log("Starting dashboard...");

try {
    if (typeof LightweightCharts === 'undefined') {
        throw new Error("Chart library not loaded!");
    }

    const chartContainer = document.getElementById('chart-container');
    const chart = LightweightCharts.createChart(chartContainer, {
        width: chartContainer.clientWidth,
        height: 400,
        layout: {
            background: { type: 'solid', color: '#0f172a' },
            textColor: '#94a3b8',
        },
        grid: {
            vertLines: { color: '#1e293b' },
            horzLines: { color: '#1e293b' },
        },
        crosshair: {
            mode: LightweightCharts.CrosshairMode.Normal,
        },
        rightPriceScale: {
            borderColor: '#1e293b',
        },
        timeScale: {
            borderColor: '#1e293b',
        },
    });

    const candlestickSeries = chart.addSeries(LightweightCharts.CandlestickSeries, {
        upColor: '#10b981',
        downColor: '#ef4444', 
        borderVisible: false, 
        wickUpColor: '#10b981',
        wickDownColor: '#ef4444',
    });

    window.addEventListener('resize', () => {
        chart.applyOptions({ width: chartContainer.clientWidth });
    });

    async function loadDashboard() {
        try {
            log("Fetching History...");
            const historyRes = await fetch('/api/history');
            if (!historyRes.ok) throw new Error(`History API Error: ${historyRes.status}`);
            const historyData = await historyRes.json();
            
            if (!historyData || historyData.length === 0) throw new Error("No history data received");
            
            candlestickSeries.setData(historyData);
            log("History loaded.");

            log("Fetching Forecast...");
            const forecastRes = await fetch('/api/forecast');
            if (!forecastRes.ok) throw new Error(`Forecast API Error: ${forecastRes.status}`);
            const forecastData = await forecastRes.json();
            
            log("Forecast loaded. Updating UI...");
            
            // Update Signal Card
            const card = document.getElementById('signal-card');
            const signalText = document.getElementById('signal-text');
            
            signalText.innerText = forecastData.signal;
            if (forecastData.signal === 'BUY') {
                signalText.style.color = '#10b981';
                card.style.border = '1px solid #10b981';
            } else if (forecastData.signal === 'SELL') {
                signalText.style.color = '#ef4444';
                card.style.border = '1px solid #ef4444';
            } else {
                signalText.style.color = '#f59e0b';
                card.style.border = '1px solid #f59e0b';
            }
            
            document.getElementById('current-price').innerText = '$' + forecastData.current_price.toLocaleString('en-US', {maximumFractionDigits: 2});
            document.getElementById('predicted-price').innerText = '$' + forecastData.forecast[0].toLocaleString('en-US', {maximumFractionDigits: 2});
            document.getElementById('rsi-value').innerText = forecastData.rsi.toFixed(2);
            
            // Render Risk Meter
            const riskScore = forecastData.risk_score || 0;
            const riskFill = document.getElementById('risk-fill');
            const riskText = document.getElementById('risk-text');
            
            riskFill.style.width = riskScore + "%";
            
            if (riskScore < 30) {
                riskFill.style.backgroundColor = "#10b981"; // Low Risk (Green)
                riskText.innerText = `LOW (${riskScore}%)`;
                riskText.style.color = "#10b981";
            } else if (riskScore < 70) {
                riskFill.style.backgroundColor = "#f59e0b"; // Medium Risk (Yellow)
                riskText.innerText = `MODERATE (${riskScore}%)`;
                riskText.style.color = "#f59e0b";
            } else {
                riskFill.style.backgroundColor = "#ef4444"; // High Risk (Red)
                riskText.innerText = `EXTREME (${riskScore}%)`;
                riskText.style.color = "#ef4444";
            }
            
            // Update Table
            const tableBody = document.querySelector('#forecast-table tbody');
            tableBody.innerHTML = '';
            
            forecastData.forecast.forEach((price, index) => {
                const row = document.createElement('tr');
                const prevPrice = index === 0 ? forecastData.current_price : forecastData.forecast[index - 1];
                const isUp = price > prevPrice;
                const trendIcon = isUp ? '(UP)' : '(DOWN)';
                const trendColor = isUp ? '#10b981' : '#ef4444';
                
                row.innerHTML = `
                    <td>Day ${index + 1}</td>
                    <td>$${price.toLocaleString('en-US', {maximumFractionDigits: 2})}</td>
                    <td style="color: ${trendColor}">${trendIcon}</td>
                `;
                tableBody.appendChild(row);
            });


            log("Dashboard ready.");

        } catch (error) {
            console.error(error);
            document.getElementById('signal-text').innerText = "ERROR";
            document.getElementById('signal-text').style.color = "red";
            alert("Data Error: " + error.message);
        }
    }
    
    loadDashboard();
    
    // Auto-Refresh every 10 minutes (600,000 ms)
    setInterval(() => {
        log("Auto-Refreshing...");
        loadDashboard();
        loadTrades();
    }, 600000);
    
    // --- SETTINGS LOGIC ---
    const slider = document.getElementById('risk-slider');
    const sliderVal = document.getElementById('slider-val');
    
    // 1. Load Saved Setting
    async function loadSettings() {
        try {
            const res = await fetch('/api/settings');
            const data = await res.json();
            if (data.risk_tolerance !== undefined) {
                slider.value = data.risk_tolerance;
                sliderVal.innerText = data.risk_tolerance;
            }
        } catch(e) { console.error("Settings Load Error", e); }
    }
    loadSettings();
    
    // 2. Slider UI Update (Real-time)
    slider.addEventListener('input', (e) => {
        sliderVal.innerText = e.target.value;
    });
    
    // 3. Save Setting (On Release)
    slider.addEventListener('change', async (e) => {
        try {
            const val = parseInt(e.target.value);
            await fetch('/api/settings', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({risk_tolerance: val})
            });
            log("Settings Saved: " + val);
        } catch(e) { alert("Save Failed: " + e); }
    });
    
    // --- NEWS SENTIMENT LOGIC ---
    async function loadSentiment() {
        try {
            const res = await fetch('/api/sentiment');
            const data = await res.json();
            
            const badge = document.getElementById('sentiment-status');
            const list = document.getElementById('news-list');
            
            if (data.status === "Bullish") {
                badge.innerText = "BULLISH 🚀";
                badge.style.background = "#10b981";
            } else if (data.status === "Bearish") {
                badge.innerText = "BEARISH 🩸";
                badge.style.background = "#ef4444";
            } else {
                badge.innerText = "NEUTRAL 😴";
                badge.style.background = "#64748b";
            }
            
            list.innerHTML = "";
            (data.articles || []).forEach(art => {
                const color = art.tag === "Bullish" ? "#10b981" : (art.tag === "Bearish" ? "#ef4444" : "#94a3b8");
                list.innerHTML += `
                    <div style="border-bottom: 1px solid #334155; padding: 8px 0;">
                        <span style="color:${color}; font-weight:bold; font-size:0.9em;">[${art.tag}]</span>
                        <a href="${art.link}" target="_blank" style="color:#e2e8f0; text-decoration:none;">${art.title}</a>
                    </div>
                `;
            });
            
        } catch(e) { console.error("News Error", e); }
    }
    loadSentiment();
    // Refresh news every 30 mins
    setInterval(loadSentiment, 1800000);

} catch (e) {
    alert("Init Error: " + e.message);
}
