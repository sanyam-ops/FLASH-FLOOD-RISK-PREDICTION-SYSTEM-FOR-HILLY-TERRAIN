withReport("preprocessing", ["cleaning", "kpis"], d => {
  const c = d.cleaning, s = d.split_sizes;
  const invalid = Object.values(c.invalid_values).reduce((a, b) => a + b, 0);
  const kp = [["Duplicates removed", c.duplicates_removed, "bi-files"], ["Impossible values → NaN", invalid, "bi-exclamation-diamond"],
    ["Train / Val / Test", `${s.train}/${s.validation}/${s.test}`, "bi-pie-chart"], ["Model input columns", d.n_model_features, "bi-columns-gap"]];
  document.getElementById("kpis").innerHTML = kp.map(([l, v, i]) => `<div class="col-6 col-xl-3"><div class="card stat-card h-100"><div class="d-flex justify-content-between"><div>
    <div class="stat-label">${l}</div><div class="stat-value tabular">${v}</div></div><div class="stat-icon"><i class="bi ${i}"></i></div></div></div></div>`).join("");

  let h = `<p class="small">Rows in: <strong>${c.rows_in}</strong> → rows out: <strong>${c.rows_out}</strong>. Values outside physically plausible ranges (sensor sentinels such as 999 mm/hr or −9999 m) were set to NaN and later imputed.</p>
    <div class="table-responsive"><table class="table table-sm"><thead><tr><th>Column</th><th class="text-end">Invalid values</th><th class="text-end">Missing before</th><th class="text-end">Missing after</th></tr></thead><tbody>`;
  Object.keys(c.missing_before).forEach(k => { h += `<tr><td>${k}</td><td class="text-end">${c.invalid_values[k] ?? c.invalid_categories[k] ?? 0}</td><td class="text-end">${c.missing_before[k]}</td><td class="text-end">${c.missing_after_cleaning[k]}</td></tr>`; });
  document.getElementById("cleaning").innerHTML = h + "</tbody></table></div>";

  const mt = d.missing_by_split.train, cols = Object.keys(mt).filter(k => mt[k] > 0);
  makeChart("missing-chart", { type: "bar", data: { labels: cols, datasets: [
      { label: "Before imputation", data: cols.map(k => mt[k]), backgroundColor: "#d28e05", barThickness: 12 },
      { label: "After imputation (0 everywhere)", data: cols.map(() => d.imputation.missing_after), backgroundColor: "#00a888", barThickness: 12 }] },
    options: { indexAxis: "y", scales: { x: { title: { display: true, text: "Missing cells (train)" } }, y: { grid: { display: false } } } } });
  const im = d.imputation;
  document.getElementById("impute-table").innerHTML = `<div class="small"><strong>Learnt fill values (train):</strong> ` +
    Object.entries(im.medians).map(([k, v]) => `<span class="pill">${k}: ${fmt(v, 2)}</span>`).join("") +
    Object.entries(im.modes).map(([k, v]) => `<span class="pill teal">${k}: ${esc(v)}</span>`).join("") + "</div>";

  const sel = document.getElementById("cap-feature");
  fillSelect(sel, Object.keys(d.outliers.histograms));
  const drawCap = () => {
    const hh = d.outliers.histograms[sel.value];
    const labels = hh.edges.slice(0, -1).map((e, i) => fmt((e + hh.edges[i + 1]) / 2, 1));
    makeChart("cap-chart", { type: "bar", data: { labels, datasets: [
        { label: "Before capping", data: hh.before, backgroundColor: "rgba(231,102,36,0.75)", barPercentage: 1, categoryPercentage: 0.9 },
        { label: "After capping", data: hh.after, backgroundColor: "rgba(51,140,237,0.75)", barPercentage: 1, categoryPercentage: 0.9 }] },
      options: { scales: { x: { title: { display: true, text: sel.value + " (bin centre)" }, ticks: { maxTicksLimit: 10 } }, y: { title: { display: true, text: "Train rows" } } } } });
    document.getElementById("cap-note").textContent = `Bounds learnt on train: [${fmt(hh.lower, 2)}, ${fmt(hh.upper, 2)}]; ${hh.n_capped} training values capped. ${d.outliers.note}`;
  };
  sel.addEventListener("change", drawCap); drawCap();

  makeChart("smote-chart", { type: "bar", data: { labels: RISK_LABELS, datasets: [
      { label: "Before SMOTE", data: RISK_LABELS.map(l => d.smote.before[l]), backgroundColor: "#e76624", barThickness: 22 },
      { label: "After SMOTE", data: RISK_LABELS.map(l => d.smote.after[l]), backgroundColor: "#338ced", barThickness: 22 }] },
    options: { scales: { y: { title: { display: true, text: "Training rows" } }, x: { grid: { display: false } } } } });

  h = `<table class="table table-sm table-striped"><thead><tr><th>Feature</th><th>Definition</th><th class="text-end">Mean</th><th class="text-end">Std</th><th class="text-end">r with risk</th></tr></thead><tbody>`;
  for (const [k, v] of Object.entries(d.engineered_features)) h += `<tr><td><code>${k}</code></td><td class="small">${esc(v.description)}</td><td class="text-end tabular">${fmt(v.mean, 2)}</td><td class="text-end tabular">${fmt(v.std, 2)}</td><td class="text-end tabular">${fmt(v.corr_with_risk, 3)}</td></tr>`;
  document.getElementById("eng").innerHTML = h + "</tbody></table>";

  const e = d.encoding;
  document.getElementById("encoding").innerHTML = `<p class="small mb-2"><strong>OneHotEncoder</strong> (fixed category lists, <code>handle_unknown="ignore"</code>) creates ${e.one_hot_columns.length} binary columns:</p>
    <div class="mb-3">${e.one_hot_columns.map(x => `<span class="pill">${x}</span>`).join("")}</div>
    <p class="small mb-2"><strong>Target encoding:</strong> ${Object.entries(e.target_encoding).map(([k, v]) => `<span class="pill teal">${k} → ${v}</span>`).join("")}</p>
    <p class="small text-muted mb-0"><i class="bi bi-info-circle"></i> ${esc(e.label_encoder_note)}</p>`;

  h = `<table class="table table-sm tabular"><thead><tr><th>Feature</th><th class="text-end">Raw mean</th><th class="text-end">Raw std</th><th class="text-end">Std-scaled mean</th><th class="text-end">Std-scaled std</th><th class="text-end">MinMax range</th></tr></thead><tbody>`;
  for (const [k, v] of Object.entries(d.scaling)) h += `<tr><td>${k}</td><td class="text-end">${fmt(v.raw_mean, 2)}</td><td class="text-end">${fmt(v.raw_std, 2)}</td><td class="text-end">${fmt(v.std_mean, 3)}</td><td class="text-end">${fmt(v.std_std, 3)}</td><td class="text-end">${fmt(v.mm_min, 2)}–${fmt(v.mm_max, 2)}</td></tr>`;
  document.getElementById("scaling").innerHTML = h + "</tbody></table>";

  const p = d.pca, idx = p.explained_variance_ratio.map((_, i) => `PC${i + 1}`);
  makeChart("pca-chart", { data: { labels: idx, datasets: [
      { type: "bar", label: "Explained variance", data: p.explained_variance_ratio, backgroundColor: "#338ced", order: 2 },
      { type: "line", label: "Cumulative", data: p.cumulative, borderColor: "#e76624", backgroundColor: "#e76624", pointRadius: 2, order: 1 }] },
    options: { scales: { y: { min: 0, max: 1, title: { display: true, text: "Ratio" } }, x: { ticks: { maxTicksLimit: 12 } } } } });
  document.getElementById("pca-note").textContent = `${p.n_components_95} of ${idx.length} components retain 95% of the variance. PCA is evaluated as an ablation below rather than used in the deployed model, because it removes the direct link between inputs and explanations.`;
  makeChart("pca-scatter", { type: "scatter", data: { datasets: RISK_LABELS.map(l => ({ label: l, data: p.scatter_pc1_pc2[l].map(([x, y]) => ({ x, y })), backgroundColor: RISK_COLORS[l] + "cc", pointRadius: 3 })) },
    options: { scales: { x: { title: { display: true, text: "PC1" } }, y: { title: { display: true, text: "PC2" } } } } });

  const mi = Object.entries(d.feature_selection.scores), selected = new Set(d.feature_selection.selected_k12);
  makeChart("mi-chart", { type: "bar", data: { labels: mi.map(m => m[0]), datasets: [{ label: "Mutual information", data: mi.map(m => m[1]), backgroundColor: mi.map(m => selected.has(m[0]) ? "#00a888" : "#4d6a8a"), barThickness: 10 }] },
    options: { indexAxis: "y", plugins: { legend: { display: false }, tooltip: { callbacks: { afterLabel: c => selected.has(c.label) ? "selected (top 12)" : "not selected" } } }, scales: { x: { title: { display: true, text: "Mutual information with risk level (teal = selected by SelectKBest k=12)" } }, y: { grid: { display: false }, ticks: { font: { size: 10 } } } } } });

  h = `<table class="table table-sm"><thead><tr><th>Variant</th><th class="text-end">Macro-F1</th><th class="text-end">Accuracy</th><th class="text-end">Very-High recall</th></tr></thead><tbody>`;
  d.ablations_validation.forEach(a => { h += `<tr><td class="small">${esc(a.variant)}</td><td class="text-end tabular">${fmt(a.val_f1_macro)}</td><td class="text-end tabular">${fmt(a.val_accuracy)}</td><td class="text-end tabular">${fmt(a.val_very_high_recall)}</td></tr>`; });
  document.getElementById("ablations").innerHTML = h + "</tbody></table>";
  document.getElementById("abl-note").textContent = "Measured on the validation split. These results decide which preprocessing choices are kept; they are reported honestly even where a technique (e.g. PCA or SelectKBest) does not help.";
});
