/**
 * ActionSense — API Client
 * Handles all communication with the ActionSense REST API.
 */

class ActionSenseAPI {
    constructor(baseUrl = '') {
        this.baseUrl = baseUrl || window.location.origin;
        this.token = localStorage.getItem('actionsense_token') || null;
    }

    setToken(token) {
        this.token = token;
        localStorage.setItem('actionsense_token', token);
    }

    get headers() {
        const h = { 'Content-Type': 'application/json' };
        if (this.token) h['Authorization'] = `Bearer ${this.token}`;
        return h;
    }

    async request(method, endpoint, body = null) {
        const opts = { method, headers: this.headers };
        if (body) opts.body = JSON.stringify(body);
        try {
            const res = await fetch(`${this.baseUrl}/api/v1${endpoint}`, opts);
            if (!res.ok) {
                const err = await res.json().catch(() => ({ error: res.statusText }));
                throw new Error(err.detail || err.error || `HTTP ${res.status}`);
            }
            return await res.json();
        } catch (e) {
            console.error(`API Error [${method} ${endpoint}]:`, e);
            throw e;
        }
    }

    // ─── Auth ─────────────────────────────────
    async login(username, password) {
        const data = await this.request('POST', '/auth/token', { username, password });
        this.setToken(data.access_token);
        return data;
    }

    // ─── Health ───────────────────────────────
    async health() {
        return this.request('GET', '/health');
    }

    // ─── Models ───────────────────────────────
    async listModels() { return this.request('GET', '/models'); }
    async getModelMetrics(modelId) { return this.request('GET', `/models/${modelId}/metrics`); }
    async trainModel(config) { return this.request('POST', '/models/train', config); }

    // ─── Prediction ───────────────────────────
    async predictVideo(file, topK = 5) {
        const formData = new FormData();
        formData.append('file', file);

        const res = await fetch(`${this.baseUrl}/api/v1/predict?top_k=${topK}`, {
            method: 'POST',
            headers: this.token ? { 'Authorization': `Bearer ${this.token}` } : {},
            body: formData,
        });

        if (!res.ok) throw new Error(`Prediction failed: ${res.status}`);
        return res.json();
    }

    // ─── Streams ──────────────────────────────
    async startStream(sourceUrl) {
        return this.request('POST', '/stream/start', { source_url: sourceUrl });
    }
    async stopStream(streamId) {
        return this.request('DELETE', `/stream/${streamId}`);
    }
    async listStreams() { return this.request('GET', '/streams'); }
}

// Global API instance
const api = new ActionSenseAPI();
