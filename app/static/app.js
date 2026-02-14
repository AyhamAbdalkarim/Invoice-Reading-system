/* ═══════════════════════════════════════════════════════════════
   Invoice Read System — Frontend JavaScript
   AI reads invoice → JSON file → Tables
   ═══════════════════════════════════════════════════════════════ */

const API = '/api/v1';

// ── DOM Elements ───────────────────────────────────────────────
const uploadZone     = document.getElementById('upload-zone');
const fileInput      = document.getElementById('file-input');
const filePreview    = document.getElementById('file-preview');
const fileName       = document.getElementById('file-name');
const fileSize       = document.getElementById('file-size');
const removeBtn      = document.getElementById('remove-file');
const extractBtn     = document.getElementById('extract-btn');
const extractBtnText = document.getElementById('extract-btn-text');
const extractSpinner = document.getElementById('extract-spinner');
const overlay        = document.getElementById('processing-overlay');
const overlayStatus  = document.getElementById('processing-status');
const resultsPanel   = document.getElementById('results-panel');
const emptyState     = document.getElementById('empty-state');
const healthBadge    = document.getElementById('health-badge');

let selectedFile = null;
let lastResult   = null;

// ═══════════════════════════════════════════════════════════════
//  Health Check
// ═══════════════════════════════════════════════════════════════

async function checkHealth() {
    try {
        const res = await fetch(`${API}/health`);
        const data = await res.json();
        healthBadge.className = 'health-badge ok';
        let txt = `Online — v${data.version}`;
        if (data.ai_available) txt += ` · AI: ${data.ai_model} ✓`;
        if (data.tesseract_available) txt += ' · OCR ✓';
        if (!data.ai_available && !data.tesseract_available) {
            healthBadge.className = 'health-badge fail';
            txt += ' · No AI engine!';
        }
        healthBadge.innerHTML = `<span class="dot"></span> ${txt}`;
    } catch {
        healthBadge.className = 'health-badge fail';
        healthBadge.innerHTML = '<span class="dot"></span> Offline';
    }
}

// ═══════════════════════════════════════════════════════════════
//  File Upload
// ═══════════════════════════════════════════════════════════════

uploadZone.addEventListener('click', () => fileInput.click());
uploadZone.addEventListener('dragover', e => { e.preventDefault(); uploadZone.classList.add('drag-over'); });
uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'));
uploadZone.addEventListener('drop', e => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    if (e.dataTransfer.files.length) selectFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', () => { if (fileInput.files.length) selectFile(fileInput.files[0]); });
removeBtn.addEventListener('click', e => { e.stopPropagation(); clearFile(); });

function selectFile(file) {
    const allowed = ['.jpg','.jpeg','.png','.pdf','.tiff','.bmp'];
    const ext = '.' + file.name.split('.').pop().toLowerCase();
    if (!allowed.includes(ext)) { showToast(`Unsupported: ${ext}`, 'error'); return; }
    if (file.size > 50 * 1024 * 1024) { showToast('File too large (max 50 MB)', 'error'); return; }
    selectedFile = file;
    fileName.textContent = file.name;
    fileSize.textContent = formatBytes(file.size);
    filePreview.classList.add('visible');
    extractBtn.disabled = false;
}

function clearFile() {
    selectedFile = null;
    fileInput.value = '';
    filePreview.classList.remove('visible');
    extractBtn.disabled = true;
}

function formatBytes(b) {
    if (b < 1024) return b + ' B';
    if (b < 1048576) return (b / 1024).toFixed(1) + ' KB';
    return (b / 1048576).toFixed(1) + ' MB';
}

// ═══════════════════════════════════════════════════════════════
//  Extract Invoice
// ═══════════════════════════════════════════════════════════════

extractBtn.addEventListener('click', extractInvoice);

async function extractInvoice() {
    if (!selectedFile) return;

    extractBtn.disabled = true;
    extractBtnText.textContent = 'AI is reading...';
    extractSpinner.classList.add('active');
    overlay.classList.add('active');
    overlayStatus.textContent = 'AI is analyzing the invoice image...';

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
        const res = await fetch(`${API}/extract`, { method: 'POST', body: formData });
        if (!res.ok) {
            const err = await res.json().catch(() => ({ detail: res.statusText }));
            throw new Error(err.detail || `HTTP ${res.status}`);
        }

        lastResult = await res.json();
        renderResults(lastResult);
        loadHistory();
        showToast('Invoice read successfully!', 'success');

    } catch (err) {
        showToast(`Error: ${err.message}`, 'error');
        console.error('Extraction failed:', err);
    } finally {
        overlay.classList.remove('active');
        extractBtn.disabled = false;
        extractBtnText.textContent = 'Extract Invoice Data';
        extractSpinner.classList.remove('active');
    }
}

// ═══════════════════════════════════════════════════════════════
//  Render Results as Tables from JSON
// ═══════════════════════════════════════════════════════════════

function renderResults(result) {
    emptyState.classList.add('hidden');
    resultsPanel.classList.add('visible');

    const data = result.data || {};
    const status = result.status || 'failed';

    // ── Status bar ──────────────────────────────────────────
    const statusEl = document.getElementById('result-status');
    statusEl.className = `result-status ${status}`;
    statusEl.textContent = status === 'success' ? '✅ Success' : status === 'partial' ? '⚠️ Partial' : '❌ Failed';
    document.getElementById('result-message').textContent = result.message || '';
    document.getElementById('result-filename').textContent = result.filename || '';
    document.getElementById('result-time').textContent = (result.processing_time || 0) + 's';
    document.getElementById('result-model').textContent = result.ai_model || '';

    // ── Invoice Summary Table ───────────────────────────────
    const summaryBody = document.getElementById('summary-body');
    summaryBody.innerHTML = '';

    const summaryFields = [
        ['Vendor / Store', data.vendor_name],
        ['Vendor Address', data.vendor_address],
        ['Vendor Phone', data.vendor_phone],
        ['Invoice / Receipt #', data.invoice_number],
        ['Date', data.date],
        ['Currency', data.currency],
        ['Payment Method', data.payment_method],
        ['Number of Items', data.number_of_items],
        ['Barcode', data.barcode_number],
        ['Notes', data.notes],
    ];

    summaryFields.forEach(([label, value]) => {
        if (value != null && value !== '' && value !== 'null') {
            const tr = document.createElement('tr');
            tr.innerHTML = `<td class="field-label-cell">${esc(label)}</td><td>${esc(String(value))}</td>`;
            summaryBody.appendChild(tr);
        }
    });

    // ── Items Table ─────────────────────────────────────────
    const items = data.items || [];
    const itemsEmpty = document.getElementById('items-empty');
    const itemsWrap = document.getElementById('items-table-wrap');
    const itemsHead = document.getElementById('items-head');
    const itemsBody = document.getElementById('items-body');
    const itemsCount = document.getElementById('items-count');

    if (items.length === 0) {
        itemsEmpty.classList.remove('hidden');
        itemsWrap.classList.add('hidden');
        itemsCount.textContent = '';
    } else {
        itemsEmpty.classList.add('hidden');
        itemsWrap.classList.remove('hidden');

        // Build header from the keys of the first item
        const allKeys = new Set();
        items.forEach(item => Object.keys(item).forEach(k => allKeys.add(k)));
        // Preferred column order
        const colOrder = ['name','description','barcode','quantity','qty','unit_price','price','discount','total','amount'];
        const columns = colOrder.filter(k => allKeys.has(k));
        // Add any remaining keys
        allKeys.forEach(k => { if (!columns.includes(k)) columns.push(k); });

        // Friendly column names
        const colNames = {
            name: 'Item', description: 'Description', barcode: 'Barcode',
            quantity: 'Qty', qty: 'Qty', unit_price: 'Unit Price', price: 'Price',
            discount: 'Discount', total: 'Total', amount: 'Amount',
        };

        itemsHead.innerHTML = '<tr>' + columns.map(k =>
            `<th>${esc(colNames[k] || k)}</th>`
        ).join('') + '</tr>';

        itemsBody.innerHTML = '';
        items.forEach((item, i) => {
            const tr = document.createElement('tr');
            tr.innerHTML = columns.map(k => {
                const val = item[k];
                const isNum = typeof val === 'number';
                return `<td${isNum ? ' class="num"' : ''}>${val != null ? esc(String(val)) : ''}</td>`;
            }).join('');
            itemsBody.appendChild(tr);
        });

        itemsCount.textContent = `${items.length} item(s) found`;
    }

    // ── Totals Table ────────────────────────────────────────
    const totalsBody = document.getElementById('totals-body');
    totalsBody.innerHTML = '';

    const currency = data.currency || '';
    const totalsFields = [
        ['Subtotal', data.subtotal],
        ['Total Discount', data.total_discount],
        ['Tax Rate', data.tax_rate],
        ['Tax Amount', data.tax_amount],
        ['Net Amount', data.net_amount],
        ['Grand Total', data.grand_total],
        ['Total Savings', data.total_savings],
    ];

    totalsFields.forEach(([label, value]) => {
        if (value != null && value !== '' && value !== 'null' && value !== 0) {
            const isNumber = typeof value === 'number';
            const display = isNumber ? fmtMoney(value, currency) : String(value);
            const isTotal = label === 'Grand Total';
            const tr = document.createElement('tr');
            tr.className = isTotal ? 'total-row' : '';
            tr.innerHTML = `<td class="field-label-cell">${esc(label)}</td><td style="text-align:right;font-weight:${isTotal ? '700' : '500'}">${esc(display)}</td>`;
            totalsBody.appendChild(tr);
        }
    });

    // ── Raw JSON ────────────────────────────────────────────
    document.getElementById('json-content').textContent = JSON.stringify(result, null, 2);

    // Scroll to results
    resultsPanel.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ═══════════════════════════════════════════════════════════════
//  History — List saved results
// ═══════════════════════════════════════════════════════════════

async function loadHistory() {
    const container = document.getElementById('results-history');
    try {
        const res = await fetch(`${API}/results`);
        const data = await res.json();
        const list = data.results || [];

        if (!list.length) {
            container.innerHTML = '<div style="color:var(--text-muted);font-size:.84rem">No previous results</div>';
            return;
        }

        container.innerHTML = list.map(r => `
            <div class="history-item" onclick="loadResult('${esc(r.filename)}')">
                <div class="history-name">${esc(r.source_file || r.filename)}</div>
                <div class="history-meta">
                    ${r.vendor ? esc(r.vendor) + ' · ' : ''}
                    ${r.total != null ? fmtMoney(r.total, '') + ' · ' : ''}
                    ${r.ai_model || ''}
                </div>
            </div>
        `).join('');
    } catch {
        container.innerHTML = '<div style="color:var(--text-muted);font-size:.84rem">Could not load history</div>';
    }
}

async function loadResult(filename) {
    try {
        const res = await fetch(`${API}/results/${filename}`);
        if (!res.ok) throw new Error('Not found');
        const data = await res.json();
        lastResult = { status: 'success', message: 'Loaded from saved JSON', filename, data, ai_model: data._meta?.ai_model || '', processing_time: 0 };
        renderResults(lastResult);
        showToast('Loaded saved result', 'success');
    } catch (err) {
        showToast(`Error loading result: ${err.message}`, 'error');
    }
}

// ═══════════════════════════════════════════════════════════════
//  JSON Toggle & Download
// ═══════════════════════════════════════════════════════════════

function toggleJson() {
    const el = document.getElementById('json-content');
    const btn = document.getElementById('json-toggle');
    if (el.style.display === 'none') {
        el.style.display = 'block';
        btn.textContent = 'Hide';
    } else {
        el.style.display = 'none';
        btn.textContent = 'Show';
    }
}

function downloadJson() {
    if (!lastResult) return;
    const blob = new Blob([JSON.stringify(lastResult, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = (lastResult.filename || 'invoice') + '.json';
    a.click();
    URL.revokeObjectURL(url);
}

// ═══════════════════════════════════════════════════════════════
//  Helpers
// ═══════════════════════════════════════════════════════════════

function fmtMoney(num, currency) {
    if (num == null) return '—';
    const syms = { USD:'$', EUR:'€', GBP:'£', JPY:'¥', SAR:'SAR ', AED:'AED ', JOD:'JD ', IQD:'IQD ', EGP:'EGP ', TRY:'TRY ' };
    const sym = syms[currency] || (currency ? currency + ' ' : '');
    return sym + Number(num).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 3 });
}

function esc(str) {
    if (!str) return '';
    const d = document.createElement('div');
    d.textContent = str;
    return d.innerHTML;
}

function showToast(msg, type = 'success') {
    const existing = document.querySelector('.toast');
    if (existing) existing.remove();
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = msg;
    document.body.appendChild(toast);
    requestAnimationFrame(() => toast.classList.add('visible'));
    setTimeout(() => {
        toast.classList.remove('visible');
        setTimeout(() => toast.remove(), 400);
    }, 4000);
}

// ═══════════════════════════════════════════════════════════════
//  Init
// ═══════════════════════════════════════════════════════════════

checkHealth();
setInterval(checkHealth, 30000);
loadHistory();
