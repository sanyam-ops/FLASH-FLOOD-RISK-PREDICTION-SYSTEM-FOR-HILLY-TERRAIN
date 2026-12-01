const PRESETS = {
  cloudburst: { rainfall_intensity_mm_hr: 110, cumulative_rainfall_mm: 260, slope_deg: 38, elevation_m: 1900, soil_moisture_pct: 44,
    drainage_density_km_km2: 4.2, distance_from_river_m: 120, temperature_c: 17, previous_flood_count: 3, soil_type: "clay", land_use: "barren" },
  monsoon: { rainfall_intensity_mm_hr: 55, cumulative_rainfall_mm: 180, slope_deg: 18, elevation_m: 900, soil_moisture_pct: 38,
    drainage_density_km_km2: 3.1, distance_from_river_m: 250, temperature_c: 24, previous_flood_count: 2, soil_type: "silty", land_use: "urban" },
  moderate: { rainfall_intensity_mm_hr: 28, cumulative_rainfall_mm: 70, slope_deg: 20, elevation_m: 1600, soil_moisture_pct: 27,
    drainage_density_km_km2: 2.4, distance_from_river_m: 800, temperature_c: 18, previous_flood_count: 1, soil_type: "loamy", land_use: "grassland" },
  dry: { rainfall_intensity_mm_hr: 6, cumulative_rainfall_mm: 15, slope_deg: 12, elevation_m: 2600, soil_moisture_pct: 14,
    drainage_density_km_km2: 1.6, distance_from_river_m: 2500, temperature_c: 12, previous_flood_count: 0, soil_type: "sandy", land_use: "forest" },
};
const form = document.getElementById("predict-form");
const btn = document.getElementById("predict-btn");
let lastPayload = null;

document.getElementById("preset").addEventListener("change", e => {
  const p = PRESETS[e.target.value];
  if (!p) return;
  for (const [k, v] of Object.entries(p)) { const el = document.getElementById("f-" + k); if (el) el.value = v; }
  clearErrors();
});
document.getElementById("reset-btn").addEventListener("click", () => { setTimeout(clearErrors, 0); document.getElementById("preset").value = ""; });

function clearErrors() {
  form.querySelectorAll(".is-invalid").forEach(el => el.classList.remove("is-invalid"));
  document.getElementById("form-error").innerHTML = "";
}
function showFieldErrors(fields) {
  for (const [k, msg] of Object.entries(fields || {})) {
    const el = document.getElementById("f-" + k), fb = document.getElementById("e-" + k);
    if (el) el.classList.add("is-invalid");
    if (fb) fb.textContent = msg;
  }
  const first = form.querySelector(".is-invalid");
  if (first) first.focus();
}
function collect() {
  const data = {};
  new FormData(form).forEach((v, k) => { data[k] = v; });
  return data;
}
function clientValidate(data) {
  const errs = {};
  form.querySelectorAll("input[type=number]").forEach(el => {
    const v = el.value.trim();
    const lbl = el.closest(".col-sm-6").querySelector("label").textContent;
    if (v === "") errs[el.name] = `${lbl} is required.`;
    else if (Number(v) < Number(el.min) || Number(v) > Number(el.max)) errs[el.name] = `${lbl} must be between ${el.min} and ${el.max}.`;
  });
  return errs;
}

form.addEventListener("submit", async e => {
  e.preventDefault();
  clearErrors();
  const data = collect();
  const errs = clientValidate(data);
  if (Object.keys(errs).length) { showFieldErrors(errs); return; }
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner-border spinner-border-sm"></span> Predicting…';
  document.getElementById("result").innerHTML = loadingHTML("Running the trained model and computing SHAP values…");
  try {
    const res = await fetchJSON("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
    lastPayload = data;
    renderResult(res);
  } catch (err) {
    if (err.status === 400 && err.data && err.data.fields) {
      showFieldErrors(err.data.fields);
      document.getElementById("result").innerHTML = errorHTML("Please correct the highlighted fields.");
    } else {
      document.getElementById("result").innerHTML = errorHTML(err.message);
    }
  } finally {
    btn.disabled = false;
    btn.innerHTML = '<i class="bi bi-lightning-charge"></i> Predict Risk';
  }
});

function renderResult(r) {
  const cls = r.risk_level.replace(" ", "-");
  const probs = RISK_LABELS.map(l => `
    <div class="prob-row"><span>${l}</span><div class="prob-track" role="progressbar" aria-label="${l} probability" aria-valuenow="${(100 * r.probabilities[l]).toFixed(1)}" aria-valuemin="0" aria-valuemax="100">
      <div class="prob-fill" style="width:${(100 * r.probabilities[l]).toFixed(1)}%;background:${RISK_COLORS[l]}"></div></div>
      <span class="tabular text-end">${pct(r.probabilities[l])}</span></div>`).join("");
  const warn = r.risk_level === "Very High" ? `<div class="banner-disclaimer mt-3"><i class="bi bi-exclamation-octagon-fill"></i> <strong>Very high modelled risk.</strong> In a real situation, follow official warnings and move away from stream channels to higher ground.</div>` : "";
  document.getElementById("result").innerHTML = `
    <div class="risk-hero ${cls} mb-3"><div class="row g-3 align-items-center">
      <div class="col-md-5"><div class="stat-label">Predicted risk level</div>
        <div class="big mt-1"><i class="bi ${RISK_ICONS[r.risk_level]}" style="color:${RISK_COLORS[r.risk_level]}"></i> ${esc(r.risk_level)}</div>
        <div class="small text-muted mt-1">${esc(r.model_name)}</div></div>
      <div class="col-6 col-md-4"><div class="stat-label">Flood probability</div><div class="stat-value tabular">${pct(r.flood_probability)}</div>
        <div class="stat-sub">P(High or Very High)${r.probability_is_calibrated ? " · isotonic-calibrated" : ""}</div></div>
      <div class="col-6 col-md-3"><div class="stat-label">Est. runoff</div><div class="stat-value tabular">${fmt(r.runoff_mm, 1)}<small class="fs-6"> mm</small></div>
        <div class="stat-sub">${esc(r.runoff_model)}</div></div>
    </div></div>
    <h3 class="h6 text-muted">Class probabilities</h3>${probs}
    <div class="small text-muted mt-2"><i class="bi bi-info-circle"></i> Saved to <a href="/history">prediction history</a> (#${r.history_id ?? "–"}) · ${r.elapsed_ms} ms ·
      Probabilities come from a model trained on synthetic data and are not real-world flood frequencies.</div>${warn}`;
  // SHAP
  document.getElementById("explain-card").classList.remove("d-none");
  document.getElementById("narrative").textContent = r.explanation;
  const c = r.shap.contributions;
  contributionChart("shap-chart", c.map(d => `${d.label} = ${d.value}`), c.map(d => d.shap), `SHAP contribution to P(${r.risk_level})`);
  document.getElementById("shap-note").textContent = `Baseline (average) P(${r.risk_level}) = ${fmt(r.shap.base_value, 3)}. Baseline + sum of contributions = ${fmt(r.shap.base_value + c.reduce((a, d) => a + d.shap, 0), 3)} (model output ${fmt(r.probabilities[r.risk_level], 3)}).`;
  document.getElementById("lime-card").classList.remove("d-none");
  document.getElementById("lime-body").innerHTML = '<div class="small text-muted">LIME fits a local linear model around this input using 1,500 perturbed samples. It takes a few seconds.</div>';
  document.getElementById("result").scrollIntoView({ behavior: "smooth", block: "start" });
}

document.getElementById("lime-btn").addEventListener("click", async () => {
  if (!lastPayload) return;
  const body = document.getElementById("lime-body"), b = document.getElementById("lime-btn");
  b.disabled = true;
  body.innerHTML = loadingHTML("Fitting LIME surrogate…");
  try {
    const r = await fetchJSON("/api/explain/lime", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(lastPayload) });
    body.innerHTML = `<p class="small">LIME rules for class <strong>${esc(r.class)}</strong> (surrogate R² ${fmt(r.score, 3)}, intercept ${fmt(r.intercept, 3)}).</p>
      <div class="chart-box"><canvas id="lime-chart" role="img" aria-label="LIME weights chart"></canvas></div>`;
    contributionChart("lime-chart", r.rules.map(x => x.rule), r.rules.map(x => x.weight), `LIME weight for P(${r.class})`);
  } catch (e) {
    body.innerHTML = errorHTML(e.message);
  } finally { b.disabled = false; }
});
