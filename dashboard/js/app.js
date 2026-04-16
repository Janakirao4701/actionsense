/**
 * ActionSense — Dashboard Application Logic
 * Tab navigation, data loading, and interactive features.
 */

document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initCharts();
    loadOverviewMetrics();
    loadTrainingConfig();
    initInference();
    checkAPIHealth();
});

// ─── Navigation ────────────────────────────────────────────
function initNavigation() {
    const navItems = document.querySelectorAll('.nav-item');
    const tabs = document.querySelectorAll('.tab-content');
    const breadcrumb = document.getElementById('current-section');

    navItems.forEach(item => {
        item.addEventListener('click', () => {
            const tabId = item.dataset.tab;

            // Update nav active state
            navItems.forEach(n => n.classList.remove('active'));
            item.classList.add('active');

            // Show correct tab
            tabs.forEach(t => t.classList.remove('active'));
            const target = document.getElementById(`tab-${tabId}`);
            if (target) target.classList.add('active');

            // Update breadcrumb
            if (breadcrumb) breadcrumb.textContent = item.querySelector('span').textContent;

            // Resize charts when tab becomes visible
            setTimeout(() => {
                Object.values(charts).forEach(chart => {
                    if (chart && chart.resize) chart.resize();
                });
            }, 50);
        });
    });

    // Mobile menu toggle
    const menuToggle = document.getElementById('menu-toggle');
    const sidebar = document.getElementById('sidebar');
    if (menuToggle && sidebar) {
        menuToggle.addEventListener('click', () => sidebar.classList.toggle('open'));
    }
}

// ─── Charts Initialization ─────────────────────────────────
function initCharts() {
    initAllCharts();
}

// ─── Overview Metrics ──────────────────────────────────────
function loadOverviewMetrics() {
    // Demo metrics (replace with API data in production)
    const metrics = {
        top1: { value: '92.4%', trend: '+2.1%' },
        top5: { value: '98.7%', trend: '+0.8%' },
        f1: { value: '0.906', trend: '+0.03' },
        latency: { value: '67ms', trend: '-12ms' },
    };

    animateMetric('val-top1', metrics.top1.value);
    animateMetric('val-top5', metrics.top5.value);
    animateMetric('val-f1', metrics.f1.value);
    animateMetric('val-latency', metrics.latency.value);

    setText('trend-top1', metrics.top1.trend);
    setText('trend-top5', metrics.top5.trend);
    setText('trend-f1', metrics.f1.trend);
    setText('trend-latency', metrics.latency.trend);
}

function animateMetric(id, targetText) {
    const el = document.getElementById(id);
    if (!el) return;

    // Simple typewriter effect
    el.textContent = '';
    let i = 0;
    const interval = setInterval(() => {
        el.textContent = targetText.substring(0, i + 1);
        i++;
        if (i >= targetText.length) clearInterval(interval);
    }, 40);
}

function setText(id, text) {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
}

// ─── Training Configuration ────────────────────────────────
function loadTrainingConfig() {
    const config = {
        'Architecture': 'CNN + LSTM',
        'Backbone': 'ResNet-50',
        'Optimizer': 'AdamW',
        'Learning Rate': '1e-3',
        'Batch Size': '16',
        'Clip Length': '16 frames',
        'Resolution': '224×224',
        'Epochs': '50',
        'Scheduler': 'Cosine Annealing',
        'Warmup': '5 epochs',
        'AMP': 'Enabled',
        'Label Smoothing': '0.1',
        'MixUp α': '0.2',
        'CutMix α': '1.0',
        'Dropout': '0.3',
        'Weight Decay': '1e-4',
    };

    const grid = document.getElementById('training-config-grid');
    if (!grid) return;

    grid.innerHTML = Object.entries(config).map(([key, val]) => `
        <div class="config-item">
            <span class="config-key">${key}</span>
            <span class="config-val">${val}</span>
        </div>
    `).join('');
}

// ─── Live Inference ────────────────────────────────────────
function initInference() {
    const uploadBtn = document.getElementById('btn-upload-video');
    const webcamBtn = document.getElementById('btn-webcam');
    const fileInput = document.getElementById('video-file-input');
    const video = document.getElementById('inference-video');

    if (uploadBtn && fileInput) {
        uploadBtn.addEventListener('click', () => fileInput.click());

        fileInput.addEventListener('change', (e) => {
            const file = e.target.files?.[0];
            if (!file) return;

            const placeholder = document.querySelector('.video-placeholder');
            if (placeholder) placeholder.style.display = 'none';
            video.style.display = 'block';
            video.src = URL.createObjectURL(file);
            video.play();

            // Simulate prediction
            simulatePrediction();
        });
    }

    if (webcamBtn && video) {
        webcamBtn.addEventListener('click', async () => {
            try {
                const stream = await navigator.mediaDevices.getUserMedia({ video: true });
                const placeholder = document.querySelector('.video-placeholder');
                if (placeholder) placeholder.style.display = 'none';
                video.style.display = 'block';
                video.srcObject = stream;

                simulatePrediction();
            } catch (e) {
                console.error('Webcam error:', e);
                alert('Could not access webcam: ' + e.message);
            }
        });
    }
}

function simulatePrediction() {
    const actions = [
        { action: 'Basketball', confidence: 0.89 },
        { action: 'Running', confidence: 0.05 },
        { action: 'Jumping', confidence: 0.03 },
        { action: 'Walking', confidence: 0.02 },
        { action: 'Standing', confidence: 0.01 },
    ];

    // Update prediction label
    const label = document.querySelector('.prediction-label');
    const conf = document.getElementById('live-confidence');
    if (label) label.textContent = actions[0].action;
    if (conf) conf.textContent = `${(actions[0].confidence * 100).toFixed(1)}%`;

    // Update bars
    const barsContainer = document.getElementById('prediction-bars');
    if (barsContainer) {
        barsContainer.innerHTML = actions.map(a => `
            <div class="pred-bar-item">
                <span class="pred-bar-label">${a.action}</span>
                <div class="pred-bar-track">
                    <div class="pred-bar-fill" style="width: ${a.confidence * 100}%"></div>
                </div>
                <span class="pred-bar-value">${(a.confidence * 100).toFixed(1)}%</span>
            </div>
        `).join('');
    }

    // Animate stats
    let fps = 0;
    const fpsInterval = setInterval(() => {
        fps = 25 + Math.random() * 10;
        setText('live-fps', fps.toFixed(0));
        setText('live-latency', `${(40 + Math.random() * 30).toFixed(0)}ms`);
        setText('live-frames', String(parseInt(document.getElementById('live-frames')?.textContent || '0') + 1));
    }, 1000);
}

// ─── API Health Check ──────────────────────────────────────
async function checkAPIHealth() {
    const dot = document.getElementById('api-status-dot');
    const text = document.getElementById('api-status-text');

    try {
        const health = await api.health();
        if (dot) dot.classList.remove('offline');
        if (text) text.textContent = `Online • ${health.gpu_name || 'CPU'}`;

        // Update latency metric with real data if available
        if (health.gpu_available) {
            const memUsed = health.gpu_memory_used_gb?.toFixed(1) || '0';
            const memTotal = health.gpu_memory_total_gb?.toFixed(0) || '0';
            if (text) text.textContent = `Online • GPU ${memUsed}/${memTotal}GB`;
        }
    } catch (e) {
        if (dot) dot.classList.add('offline');
        if (text) text.textContent = 'API Offline';
    }

    // Recheck every 30 seconds
    setTimeout(checkAPIHealth, 30000);
}
