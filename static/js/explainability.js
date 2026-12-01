Promise.all([fetchJSON("/api/reports/xai"), fetchJSON("/api/reports/model_metadata")]).then(([x, meta]) => {
  const cal = meta.classifier.calibration;
  document.getElementById("cal-mode").textContent = cal.deployed;
  const key = cal.deployed.startsWith("calibrated") ? "calibrated" : "uncalibrated";
  document.getElementById("cal-brier").textContent = fmt(cal[key].severe_brier);
  document.getElementById("cal-ece").textContent = fmt(cal[key].severe_ece);
  const label = f => prettyFeature(f);

  const csel = document.getElementById("shap-class");
  RISK_LABELS.forEach(l => csel.insertAdjacentHTML("beforeend", `<option value="${l}">P(${l})</option>`));
  const drawGlobal = () => {
    let rows = csel.value === "__all" ? Object.entries(x.global_shap_overall) : Object.entries(x.global_shap_mean_abs).map(([f, v]) => [f, v[csel.value]]);
    rows.sort((a, b) => b[1] - a[1]);
    makeChart("shap-global", { type: "bar", data: { labels: rows.map(r => label(r[0])), datasets: [{ label: "mean |SHAP|", data: rows.map(r => r[1]), backgroundColor: "#338ced", barThickness: 14 }] },
      options: { indexAxis: "y", plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: "mean |SHAP value| (probability units)" } }, y: { grid: { display: false } } } } });
  };
  csel.addEventListener("change", drawGlobal); drawGlobal();

  const perm = Object.entries(x.permutation_importance_test_f1);
  makeChart("perm", { type: "bar", data: { labels: perm.map(p => label(p[0])), datasets: [{ label: "Mean drop in macro-F1", data: perm.map(p => p[1].mean), backgroundColor: "#00a888", barThickness: 14 }] },
    options: { indexAxis: "y", plugins: { legend: { display: false }, tooltip: { callbacks: { label: c => `drop ${fmt(c.raw, 4)} ± ${fmt(perm[c.dataIndex][1].std, 4)} (5 repeats)` } } }, scales: { x: { title: { display: true, text: "Decrease in test macro-F1 when shuffled" } }, y: { grid: { display: false } } } } });

  if (x.native_importance) {
    const nat = Object.entries(x.native_importance).slice(0, 15);
    document.getElementById("native-note").textContent = `${x.native_importance_kind} of ${x.explained_model} in the transformed feature space (top 15 of ${Object.keys(x.native_importance).length}, includes engineered and one-hot columns).`;
    makeChart("native", { type: "bar", data: { labels: nat.map(n => n[0]), datasets: [{ label: x.native_importance_kind, data: nat.map(n => n[1]), backgroundColor: "#9887ef", barThickness: 12 }] },
      options: { indexAxis: "y", plugins: { legend: { display: false } }, scales: { y: { grid: { display: false }, ticks: { font: { size: 10 } } } } } });
  } else {
    document.getElementById("native").parentElement.innerHTML = emptyHTML("info-circle", "Not available", "This model type has no built-in importance.");
  }

  const ex = x.local_examples, sel = document.getElementById("example");
  fillSelect(sel, ex.map((e, i) => [String(i), `Test site #${e.test_index} · true ${e.true_class} · predicted ${e.predicted_class}`]), "0");
  const drawEx = () => {
    const e = ex[+sel.value];
    document.getElementById("ex-summary").innerHTML = `<div class="d-flex gap-2 align-items-center flex-wrap"><span class="text-muted small">Predicted</span>${riskBadge(e.predicted_class)}<span class="text-muted small">True</span>${riskBadge(e.true_class)}</div>
      <div class="mt-3">${RISK_LABELS.map(l => `<div class="prob-row"><span>${l}</span><div class="prob-track"><div class="prob-fill" style="width:${100 * e.probabilities[l]}%;background:${RISK_COLORS[l]}"></div></div><span class="tabular text-end">${pct(e.probabilities[l])}</span></div>`).join("")}</div>`;
    document.getElementById("ex-inputs").innerHTML = `<table class="table table-sm">${Object.entries(e.inputs).map(([k, v]) => `<tr><td class="small">${esc(label(k))}</td><td class="text-end tabular small">${esc(v)}</td></tr>`).join("")}</table>`;
    const c = e.shap.contributions;
    contributionChart("ex-shap", c.map(d => d.label), c.map(d => d.shap), `SHAP for P(${e.predicted_class})`);
    const pos = c.filter(d => d.shap > 0).slice(0, 3).map(d => `${d.label.toLowerCase()} (${d.value})`);
    document.getElementById("ex-narr").textContent = pos.length ? `For this site, ${pos.join(", ")} contributed most towards the ${e.predicted_class} prediction. Baseline ${fmt(e.shap.base_value)}; computed in ${e.seconds.shap}s.` : "";
    contributionChart("ex-lime", e.lime.rules.map(r => r.rule), e.lime.rules.map(r => r.weight), `LIME weight for P(${e.lime.class})`);
    document.getElementById("ex-lime-note").textContent = `Surrogate fit R² = ${fmt(e.lime.score)}; local prediction ${fmt(e.lime.local_prediction)}. Computed in ${e.seconds.lime}s.`;
  };
  sel.addEventListener("change", drawEx); drawEx();

  const tm = meta.classifier.test_metrics;
  document.getElementById("model-card").innerHTML = `<table class="table table-sm mb-0">
    <tr><td class="text-muted">Model</td><td>${esc(meta.classifier.selected_model)} (${esc(cal.deployed)})</td></tr>
    <tr><td class="text-muted">Selection rule</td><td>${esc(meta.classifier.selection_rule)}</td></tr>
    <tr><td class="text-muted">Training data</td><td>${meta.split_sizes.train} synthetic records (validation ${meta.split_sizes.validation}, test ${meta.split_sizes.test})</td></tr>
    <tr><td class="text-muted">Test metrics</td><td class="tabular">accuracy ${fmt(tm.accuracy)} · macro-F1 ${fmt(tm.f1_macro)} · ROC-AUC ${fmt(tm.roc_auc_ovr_macro)} · Very-High recall ${fmt(tm.very_high_recall)}</td></tr>
    <tr><td class="text-muted">Intended use</td><td>Teaching and demonstrating supervised ML for hazard assessment.</td></tr>
    <tr><td class="text-muted">Not for</td><td>Operational warnings, evacuation decisions, insurance or planning decisions.</td></tr>
    <tr><td class="text-muted">Known limits</td><td>Learns a synthetic generator; real-world skill is unknown until validated on observed flood records.</td></tr>
    <tr><td class="text-muted">Trained</td><td>${esc(meta.trained_at_utc)} · seed ${meta.random_state}</td></tr></table>`;
}).catch(e => { document.getElementById("example").closest(".card").querySelector(".card-body").innerHTML = errorHTML(e.message); });
