// Initialize Chart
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

const candlestickSeries = chart.addCandlestickSeries({
    upColor: '#10b981',
    downColor: '#ef4444', 
    borderVisible: false, 
    wickUpColor: '#10b981',
    wickDownColor: '#ef4444',
});

// Resize handler
window.addEventListener('resize', () => {
    chart.applyOptions({ width: chartContainer.clientWidth });
});

async function loadDashboard() {
    try {
        // 1. Fetch History for Chart
        const historyRes = await fetch('/api/history');
        if (!historyRes.ok) throw new Error('Failed to load history');
        const historyData = await historyRes.json();
        candlestickSeries.setData(historyData);
        
        // 2. Fetch Forecast & Signal
        const forecastRes = await fetch('/api/forecast');
        if (!forecastRes.ok) throw new Error('Failed to load forecast');
        const forecastData = await forecastRes.json();
        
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
        
        // Update Table
        const tableBody = document.querySelector('#forecast-table tbody');
        tableBody.innerHTML = '';
        
        forecastData.forecast.forEach((price, index) => {
            const row = document.createElement('tr');
            const prevPrice = index === 0 ? forecastData.current_price : forecastData.forecast[index - 1];
            const isUp = price > prevPrice;
            const trendIcon = isUp ? '↗' : '↘';
            const trendColor = isUp ? '#10b981' : '#ef4444';
            
            row.innerHTML = `
                <td>Day ${index + 1}</td>
                <td>$${price.toLocaleString('en-US', {maximumFractionDigits: 2})}</td>
                <td style="color: ${trendColor}">${trendIcon}</td>
            `;
            tableBody.appendChild(row);
        });
    } catch (error) {
        console.error(error);
        alert("Dashboard Error: " + error.message);
        document.getElementById('signal-text').innerText = "ERROR";
    }
}

loadDashboard();
