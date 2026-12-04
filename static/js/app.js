/* Shared front-end helpers */
const COLORS = {
  navy: "#14213d", teal: "#1a9e8f", green: "#3c9d4e", amber: "#e0a21f",
  orange: "#e07a1f", red: "#c8372d", grey: "#94a3b8", line: "#e2e8f0",
};
const MODEL_COLORS = { logistic_regression: COLORS.navy, random_forest: COLORS.teal };
const RISK_COLORS = { "Low": COLORS.green, "Moderate": COLORS.amber, "High": COLORS.orange, "Very High": COLORS.red };

if (window.Chart) {
  Chart.defaults.font.family = '"Segoe UI", Roboto, Arial, sans-serif';
  Chart.defaults.color = "#475569";
  Chart.defaults.plugins.legend.labels.boxWidth = 12;
  Chart.defaults.maintainAspectRatio = false;
}

async function fetchJSON(url, options = {}) {
  const res = await fetch(url, options);
  let data = null;
  try { data = await res.json(); } catch (e) { /* non-JSON */ }
  if (!res.ok) {
    const err = new Error((data && data.error) || `Request failed (${res.status})`);
    err.status = res.status; err.data = data;
    throw err;
  }
  return data;
}

const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : Number(v).toFixed(d);
const pct = (v, d = 1) => (v === null || v === undefined) ? "–" : (100 * v).toFixed(d) + "%";
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const riskClass = (lvl) => "risk-" + String(lvl).replace(" ", "");

function showError(el, msg) {
  el.innerHTML = `<div class="alert alert-danger mb-0"><i class="bi bi-exclamation-triangle me-2"></i>${esc(msg)}</div>`;
}

/* Horizontal bar chart of signed contributions (SHAP / coefficients). */
function signedBarChart(canvas, labels, values, opts = {}) {
  return new Chart(canvas, {
    type: "bar",
    data: { labels, datasets: [{ data: values, backgroundColor: values.map(v => v >= 0 ? COLORS.orange : COLORS.teal), borderRadius: 4 }] },
    options: {
      indexAxis: "y", plugins: { legend: { display: false }, tooltip: { callbacks: { label: c => fmt(c.raw, 4) } } },
      scales: { x: { title: { display: !!opts.xTitle, text: opts.xTitle }, grid: { color: COLORS.line } }, y: { grid: { display: false }, ticks: { autoSkip: false } } },
    },
  });
}

/* Mobile menu */
document.addEventListener("DOMContentLoaded", () => {
  const btn = document.getElementById("menuBtn");
  const sb = document.getElementById("sidebar");
  if (btn && sb) {
    btn.addEventListener("click", (e) => { e.stopPropagation(); sb.classList.toggle("open"); });
    document.addEventListener("click", (e) => { if (!sb.contains(e.target)) sb.classList.remove("open"); });
  }
});
