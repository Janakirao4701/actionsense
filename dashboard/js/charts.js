/**
 * ActionSense — Chart.js Visualizations
 * All chart configurations and rendering logic.
 */

// ─── Chart.js Global Defaults ──────────────────────────────
Chart.defaults.color = '#a0a0b8';
Chart.defaults.borderColor = 'rgba(255,255,255,0.06)';
Chart.defaults.font.family = "'Inter', sans-serif";
Chart.defaults.font.size = 11;
Chart.defaults.animation.duration = 800;
Chart.defaults.animation.easing = 'easeInOutQuart';
Chart.defaults.plugins.legend.display = false;

const COLORS = {
    indigo: '#6366f1',
    violet: '#8b5cf6',
    cyan: '#06b6d4',
    emerald: '#10b981',
    rose: '#f43f5e',
    amber: '#f59e0b',
    blue: '#3b82f6',
    indigoAlpha: 'rgba(99, 102, 241, 0.15)',
    violetAlpha: 'rgba(139, 92, 246, 0.15)',
    roseAlpha: 'rgba(244, 63, 94, 0.15)',
};

// ─── Demo Data ─────────────────────────────────────────────
function generateDemoData() {
    const epochs = 50;
    const trainAcc = [], valAcc = [], trainLoss = [], valLoss = [], lrSchedule = [];

    for (let i = 0; i < epochs; i++) {
        const progress = i / epochs;
        trainAcc.push(0.3 + 0.62 * (1 - Math.exp(-3 * progress)) + Math.random() * 0.02);
        valAcc.push(0.25 + 0.58 * (1 - Math.exp(-2.8 * progress)) + Math.random() * 0.03);
        trainLoss.push(2.5 * Math.exp(-3 * progress) + 0.15 + Math.random() * 0.1);
        valLoss.push(2.8 * Math.exp(-2.5 * progress) + 0.25 + Math.random() * 0.15);

        // Cosine annealing with warmup
        if (i < 5) {
            lrSchedule.push(0.001 * (i + 1) / 5);
        } else {
            lrSchedule.push(0.001 * 0.5 * (1 + Math.cos(Math.PI * (i - 5) / (epochs - 5))));
        }
    }

    const classNames = [
        'ApplyEyeMakeup', 'Archery', 'Basketball', 'BenchPress', 'Biking',
        'Bowling', 'BoxingPunchingBag', 'CliffDiving', 'CricketShot', 'Diving',
        'Drumming', 'Fencing', 'GolfSwing', 'Haircut', 'HorseRiding',
        'JugglingBalls', 'Kayaking', 'LongJump', 'PlayingGuitar', 'PlayingPiano',
        'PullUps', 'PushUps', 'RockClimbingIndoor', 'Rowing', 'Skiing',
        'SkyDiving', 'SoccerPenalty', 'Surfing', 'TennisSwing', 'YoYo',
    ];

    const perClassAcc = classNames.map(() => 0.65 + Math.random() * 0.33);
    const perClassPrec = classNames.map((_, i) => perClassAcc[i] * (0.9 + Math.random() * 0.1));
    const perClassRecall = classNames.map((_, i) => perClassAcc[i] * (0.85 + Math.random() * 0.15));

    return {
        epochs: Array.from({ length: epochs }, (_, i) => i + 1),
        trainAcc, valAcc, trainLoss, valLoss, lrSchedule,
        classNames, perClassAcc, perClassPrec, perClassRecall,
    };
}

const demoData = generateDemoData();

// ─── Chart Instances Store ─────────────────────────────────
const charts = {};

// ─── Accuracy History Chart ────────────────────────────────
function createAccuracyChart() {
    const ctx = document.getElementById('chart-accuracy-history');
    if (!ctx) return;

    charts.accuracy = new Chart(ctx, {
        type: 'line',
        data: {
            labels: demoData.epochs,
            datasets: [
                {
                    label: 'Train Accuracy',
                    data: demoData.trainAcc,
                    borderColor: COLORS.indigo,
                    backgroundColor: COLORS.indigoAlpha,
                    fill: true,
                    tension: 0.4,
                    pointRadius: 0,
                    pointHoverRadius: 5,
                    borderWidth: 2.5,
                },
                {
                    label: 'Val Accuracy',
                    data: demoData.valAcc,
                    borderColor: COLORS.rose,
                    backgroundColor: COLORS.roseAlpha,
                    fill: true,
                    tension: 0.4,
                    pointRadius: 0,
                    pointHoverRadius: 5,
                    borderWidth: 2.5,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            scales: {
                x: { title: { display: true, text: 'Epoch' }, grid: { display: false } },
                y: { title: { display: true, text: 'Accuracy' }, min: 0, max: 1, grid: { color: 'rgba(255,255,255,0.04)' } },
            },
            plugins: {
                legend: { display: true, position: 'top', labels: { usePointStyle: true, pointStyle: 'circle', padding: 16 } },
                tooltip: {
                    backgroundColor: 'rgba(16,16,28,0.95)',
                    borderColor: 'rgba(99,102,241,0.2)',
                    borderWidth: 1,
                    titleFont: { weight: '600' },
                    callbacks: { label: (ctx) => `${ctx.dataset.label}: ${(ctx.raw * 100).toFixed(1)}%` },
                },
            },
        },
    });
}

// ─── Loss History Chart ────────────────────────────────────
function createLossChart() {
    const ctx = document.getElementById('chart-loss-history');
    if (!ctx) return;

    charts.loss = new Chart(ctx, {
        type: 'line',
        data: {
            labels: demoData.epochs,
            datasets: [
                {
                    label: 'Train Loss',
                    data: demoData.trainLoss,
                    borderColor: COLORS.indigo,
                    backgroundColor: COLORS.indigoAlpha,
                    fill: true,
                    tension: 0.4,
                    pointRadius: 0,
                    borderWidth: 2.5,
                },
                {
                    label: 'Val Loss',
                    data: demoData.valLoss,
                    borderColor: COLORS.rose,
                    backgroundColor: COLORS.roseAlpha,
                    fill: true,
                    tension: 0.4,
                    pointRadius: 0,
                    borderWidth: 2.5,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            scales: {
                x: { title: { display: true, text: 'Epoch' }, grid: { display: false } },
                y: { title: { display: true, text: 'Loss' }, grid: { color: 'rgba(255,255,255,0.04)' } },
            },
            plugins: {
                legend: { display: true, position: 'top', labels: { usePointStyle: true, pointStyle: 'circle', padding: 16 } },
                tooltip: { backgroundColor: 'rgba(16,16,28,0.95)', borderColor: 'rgba(99,102,241,0.2)', borderWidth: 1 },
            },
        },
    });
}

// ─── Model Comparison Chart ────────────────────────────────
function createModelComparisonChart() {
    const ctx = document.getElementById('chart-model-comparison');
    if (!ctx) return;

    charts.comparison = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['CNN+LSTM', 'ResNet3D-18', 'R(2+1)D', 'Video Transformer'],
            datasets: [
                {
                    label: 'UCF-101 Top-1',
                    data: [86.2, 91.5, 93.1, 94.8],
                    backgroundColor: [COLORS.indigo, COLORS.violet, COLORS.cyan, COLORS.emerald],
                    borderColor: [COLORS.indigo, COLORS.violet, COLORS.cyan, COLORS.emerald],
                    borderWidth: 1,
                    borderRadius: 6,
                    borderSkipped: false,
                },
                {
                    label: 'HMDB-51 Top-1',
                    data: [62.4, 68.7, 71.2, 75.3],
                    backgroundColor: [COLORS.indigo + '66', COLORS.violet + '66', COLORS.cyan + '66', COLORS.emerald + '66'],
                    borderColor: [COLORS.indigo, COLORS.violet, COLORS.cyan, COLORS.emerald],
                    borderWidth: 1,
                    borderRadius: 6,
                    borderSkipped: false,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { grid: { display: false } },
                y: { title: { display: true, text: 'Top-1 Accuracy (%)' }, min: 0, max: 100, grid: { color: 'rgba(255,255,255,0.04)' } },
            },
            plugins: {
                legend: { display: true, position: 'top', labels: { usePointStyle: true, pointStyle: 'rect', padding: 16 } },
                tooltip: {
                    backgroundColor: 'rgba(16,16,28,0.95)',
                    callbacks: { label: (ctx) => `${ctx.dataset.label}: ${ctx.raw}%` },
                },
            },
        },
    });
}

// ─── Per-Class Accuracy Chart ──────────────────────────────
function createPerClassChart() {
    const ctx = document.getElementById('chart-per-class');
    if (!ctx) return;

    const sorted = demoData.classNames
        .map((name, i) => ({ name, acc: demoData.perClassAcc[i] }))
        .sort((a, b) => b.acc - a.acc);

    charts.perClass = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: sorted.map(d => d.name),
            datasets: [{
                data: sorted.map(d => d.acc * 100),
                backgroundColor: sorted.map(d =>
                    d.acc >= 0.9 ? COLORS.emerald + 'cc' :
                    d.acc >= 0.75 ? COLORS.cyan + 'cc' :
                    d.acc >= 0.6 ? COLORS.amber + 'cc' :
                    COLORS.rose + 'cc'
                ),
                borderRadius: 4,
                borderSkipped: false,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            indexAxis: 'y',
            scales: {
                x: { title: { display: true, text: 'Accuracy (%)' }, min: 0, max: 100, grid: { color: 'rgba(255,255,255,0.04)' } },
                y: { grid: { display: false }, ticks: { font: { size: 10 } } },
            },
            plugins: {
                tooltip: {
                    backgroundColor: 'rgba(16,16,28,0.95)',
                    callbacks: { label: (ctx) => `Accuracy: ${ctx.raw.toFixed(1)}%` },
                },
            },
        },
    });
}

// ─── Confidence Distribution ───────────────────────────────
function createConfidenceChart() {
    const ctx = document.getElementById('chart-confidence-dist');
    if (!ctx) return;

    const bins = Array.from({ length: 10 }, (_, i) => `${i * 10}-${(i + 1) * 10}%`);
    const counts = [2, 3, 5, 8, 15, 22, 35, 48, 62, 85];

    charts.confidence = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: bins,
            datasets: [{
                data: counts,
                backgroundColor: counts.map((_, i) => {
                    const alpha = 0.3 + (i / 10) * 0.7;
                    return `rgba(99, 102, 241, ${alpha})`;
                }),
                borderRadius: 4,
                borderSkipped: false,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { title: { display: true, text: 'Confidence Range' }, grid: { display: false } },
                y: { title: { display: true, text: 'Count' }, grid: { color: 'rgba(255,255,255,0.04)' } },
            },
        },
    });
}

// ─── Precision vs Recall Scatter ───────────────────────────
function createPrecisionRecallChart() {
    const ctx = document.getElementById('chart-precision-recall');
    if (!ctx) return;

    const data = demoData.classNames.map((name, i) => ({
        x: demoData.perClassPrec[i] * 100,
        y: demoData.perClassRecall[i] * 100,
        label: name,
    }));

    charts.precisionRecall = new Chart(ctx, {
        type: 'scatter',
        data: {
            datasets: [{
                data: data,
                backgroundColor: COLORS.indigo + 'aa',
                borderColor: COLORS.indigo,
                borderWidth: 1,
                pointRadius: 6,
                pointHoverRadius: 9,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { title: { display: true, text: 'Precision (%)' }, min: 50, max: 100, grid: { color: 'rgba(255,255,255,0.04)' } },
                y: { title: { display: true, text: 'Recall (%)' }, min: 50, max: 100, grid: { color: 'rgba(255,255,255,0.04)' } },
            },
            plugins: {
                tooltip: {
                    backgroundColor: 'rgba(16,16,28,0.95)',
                    callbacks: {
                        label: (ctx) => `${ctx.raw.label}: P=${ctx.raw.x.toFixed(1)}% R=${ctx.raw.y.toFixed(1)}%`,
                    },
                },
            },
        },
    });
}

// ─── LR Schedule Chart ─────────────────────────────────────
function createLRScheduleChart() {
    const ctx = document.getElementById('chart-lr-schedule');
    if (!ctx) return;

    charts.lrSchedule = new Chart(ctx, {
        type: 'line',
        data: {
            labels: demoData.epochs,
            datasets: [{
                label: 'Learning Rate',
                data: demoData.lrSchedule,
                borderColor: COLORS.cyan,
                backgroundColor: 'rgba(6, 182, 212, 0.1)',
                fill: true,
                tension: 0.3,
                pointRadius: 0,
                borderWidth: 2,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { title: { display: true, text: 'Epoch' }, grid: { display: false } },
                y: { title: { display: true, text: 'Learning Rate' }, grid: { color: 'rgba(255,255,255,0.04)' } },
            },
        },
    });
}

// ─── GPU Memory Chart ──────────────────────────────────────
function createGPUMemoryChart() {
    const ctx = document.getElementById('chart-gpu-memory');
    if (!ctx) return;

    const memoryData = demoData.epochs.map((_, i) => {
        const base = 4.2;
        const noise = Math.random() * 0.3;
        return base + noise + (i < 5 ? i * 0.3 : 0);
    });

    charts.gpuMemory = new Chart(ctx, {
        type: 'line',
        data: {
            labels: demoData.epochs,
            datasets: [{
                label: 'GPU Memory (GB)',
                data: memoryData,
                borderColor: COLORS.emerald,
                backgroundColor: 'rgba(16, 185, 129, 0.1)',
                fill: true,
                tension: 0.4,
                pointRadius: 0,
                borderWidth: 2,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { title: { display: true, text: 'Epoch' }, grid: { display: false } },
                y: { title: { display: true, text: 'Memory (GB)' }, min: 0, max: 8, grid: { color: 'rgba(255,255,255,0.04)' } },
            },
        },
    });
}

// ─── Initialize All Charts ─────────────────────────────────
function initAllCharts() {
    createAccuracyChart();
    createLossChart();
    createModelComparisonChart();
    createPerClassChart();
    createConfidenceChart();
    createPrecisionRecallChart();
    createLRScheduleChart();
    createGPUMemoryChart();
}
