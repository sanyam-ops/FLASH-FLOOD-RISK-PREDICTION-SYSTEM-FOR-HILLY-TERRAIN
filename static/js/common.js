/* Shared helpers: fetching, loading/error states, chart defaults, formatting. */
const RISK_LABELS = ["Low", "Moderate", "High", "Very High"];
const RISK_COLORS = { "Low": "#0aac23", "Moderate": "#fbb315", "High": "#f18a59", "Very High": "#dc3c3d" };
const RISK_ICONS = { "Low": "bi-shield-check", "Moderate": "bi-exclamation-circle", "High": "bi-exclamation-triangle", "Very High": "bi-exclamation-octagon-fill" };
const SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];
const POS = "#eb6263", NEG = "#338ced";   // diverging pair for contributions (red = towards, blue = away)

if (window.Chart) {
  Chart.defaults.color = "#9fb3c8";
  Chart.defaults.borderColor = "rgba(255,255,255,0.08)";
  Chart.defaults.font.family = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
  Chart.defaults.font.size = 12;
  Chart.defaults.maintainAspectRatio = false;
  Chart.defaults.plugins.legend.labels.boxWidth = 12;
  Chart.defaults.plugins.legend.labels.boxHeight = 12;
  Chart.defaults.plugins.tooltip.backgroundColor = "#0a1424";
  Chart.defaults.plugins.tooltip.borderColor = "rgba(255,255,255,0.15)";
  Chart.defaults.plugins.tooltip.borderWidth = 1;
  Chart.defaults.elements.bar.borderRadius = 4;
  Chart.defaults.elements.line.borderWidth = 2;
  Chart.defaults.animation.duration = 250;
}

const charts = {};
function makeChart(id, config) {
  const el = document.getElementById(id);
  if (!el) return null;
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart(el, config);
  return charts[id];
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : Number(v).toFixed(d);
const pct = (v, d = 1) => (v === null || v === undefined) ? "–" : (v > 0.999 && v < 1 ? ">99.9%" : (v < 0.001 && v > 0 ? "<0.1%" : (100 * v).toFixed(d) + "%"));
const prettyFeature = f => (window.FEATURE_LABELS && window.FEATURE_LABELS[f]) || f.replace(/_/g, " ");

function riskBadge(label) {
  return `<span class="risk-badge risk-${label.replace(" ", "-")}"><i class="bi ${RISK_ICONS[label]}"></i>${esc(label)}</span>`;
}

function loadingHTML(msg = "Loading…") {
  return `<div class="loading" role="status"><div class="spinner-border spinner-border-sm text-info"></div><span>${esc(msg)}</span></div>`;
}
function errorHTML(msg) {
  return `<div class="error-box" role="alert"><i class="bi bi-x-octagon"></i> ${esc(msg)}</div>`;
}
function emptyHTML(icon, title, body = "") {
  return `<div class="empty-state"><i class="bi bi-${icon}"></i><div class="fw-semibold text-light">${esc(title)}</div><div class="small mt-1">${body}</div></div>`;
}

async function fetchJSON(url, opts = {}) {
  let res;
  try {
    res = await fetch(url, opts);
  } catch (e) {
    throw new Error("Cannot reach the server. Is the Flask app running?");
  }
  let data = null;
  try { data = await res.json(); } catch (e) { /* non-JSON */ }
  if (!res.ok) {
    const err = new Error((data && data.error) || `Request failed (${res.status})`);
    err.status = res.status; err.data = data;
    throw err;
  }
  return data;
}

/* Load a report JSON and render, with loading + error states on `containerIds`. */
async function withReport(name, containerIds, render) {
  const boxes = containerIds.map(id => document.getElementById(id)).filter(Boolean);
  const saved = boxes.map(b => b.innerHTML);
  boxes.forEach(b => { b.dataset.orig = b.innerHTML; });
  try {
    const data = await fetchJSON(`/api/reports/${name}`);
    render(data);
  } catch (e) {
    console.error(e);
    boxes.forEach(b => { b.innerHTML = errorHTML(`Could not load ${name} report: ${e.message}`); });
  }
}

function fillSelect(sel, options, selected) {
  sel.innerHTML = options.map(o => {
    const [v, t] = Array.isArray(o) ? o : [o, o];
    return `<option value="${esc(v)}" ${v === selected ? "selected" : ""}>${esc(t)}</option>`;
  }).join("");
}

function localTime(iso) {
  const d = new Date(iso);
  return isNaN(d) ? iso : d.toLocaleString();
}

/* Confusion matrix as an accessible HTML heat-table. */
function confusionTable(cm, labels = RISK_LABELS) {
  const rowsum = cm.map(r => r.reduce((a, b) => a + b, 0));
  let h = `<table class="table table-sm cm-table" aria-label="Confusion matrix"><thead><tr><th scope="col">Actual ↓ / Predicted →</th>${labels.map(l => `<th scope="col" class="text-center">${l}</th>`).join("")}</tr></thead><tbody>`;
  cm.forEach((row, i) => {
    h += `<tr><th scope="row">${labels[i]}</th>`;
    row.forEach((v, j) => {
      const r = rowsum[i] ? v / rowsum[i] : 0;
      const bg = i === j ? `rgba(20,184,166,${0.12 + 0.75 * r})` : `rgba(220,60,61,${r === 0 ? 0.03 : 0.1 + 0.8 * r})`;
      h += `<td style="background:${bg}" title="${labels[i]} predicted as ${labels[j]}: ${v} (${(100 * r).toFixed(1)}% of row)">${v}<div class="small fw-normal text-muted">${(100 * r).toFixed(0)}%</div></td>`;
    });
    h += "</tr>";
  });
  return h + "</tbody></table>";
}

/* Horizontal contribution bars (SHAP / LIME). */
function contributionChart(id, labels, values, title) {
  return makeChart(id, {
    type: "bar",
    data: { labels, datasets: [{ label: title, data: values, backgroundColor: values.map(v => v >= 0 ? POS : NEG), barThickness: 14 }] },
    options: {
      indexAxis: "y",
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: c => `${c.raw >= 0 ? "+" : ""}${Number(c.raw).toFixed(4)}` } } },
      scales: { x: { grid: { color: "rgba(255,255,255,0.06)" }, title: { display: true, text: title } }, y: { grid: { display: false } } }
    }
  });
}
