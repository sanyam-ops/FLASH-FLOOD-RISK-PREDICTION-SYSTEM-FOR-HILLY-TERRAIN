/* Shared renderer for Classification and Ensemble studios. */
function renderStudio(models, opts = {}) {
  const bestVal = Math.max(...models.map(m => m.validation.f1_macro));
  let split = "test";
  const table = () => {
    const cols = [["accuracy", "Accuracy"], ["balanced_accuracy", "Bal. acc."], ["precision_macro", "Precision"], ["recall_macro", "Recall"], ["f1_macro", "Macro F1"], ["roc_auc_ovr_macro", "ROC-AUC"], ["very_high_recall", "VH recall"]];
    let h = `<table class="table table-sm table-hover tabular"><thead><tr><th>Model</th>${opts.family ? "<th>Family</th>" : ""}${cols.map(c => `<th class="text-end">${c[1]}</th>`).join("")}<th class="text-end">5-fold CV F1</th><th class="text-end">Fit (s)</th></tr></thead><tbody>`;
    models.forEach(m => {
      const r = m[split];
      h += `<tr class="${m.validation.f1_macro === bestVal ? "best-row" : ""}"><th scope="row">${esc(m.name)}${m.validation.f1_macro === bestVal ? ' <span class="pill teal">best val F1</span>' : ""}</th>
        ${opts.family ? `<td><span class="pill">${esc(m.family)}</span></td>` : ""}
        ${cols.map(c => `<td class="text-end">${fmt(r[c[0]])}</td>`).join("")}
        <td class="text-end">${m.cv_f1_macro_mean != null ? `${fmt(m.cv_f1_macro_mean)} ± ${fmt(m.cv_f1_macro_std ?? 0)}` : "–"}</td><td class="text-end">${fmt(m.fit_seconds, 1)}</td></tr>`;
    });
    document.getElementById("metrics-table").innerHTML = h + "</tbody></table>";
  };
  document.querySelectorAll("input[name=split]").forEach(r => r.addEventListener("change", e => { split = e.target.value; table(); compare(); }));
  table();
  document.getElementById("table-note").innerHTML = (opts.note || "") + " Highlighted row = highest validation macro-F1 (model selection never looks at the test split). " +
    (models.some(m => !m.validation.scores_are_probabilities) ? "Perceptron has no probabilities; its ROC-AUC uses softmax-normalised decision scores." : "");

  const msel = document.getElementById("metric");
  const compare = () => {
    const k = msel.value;
    makeChart("compare-chart", { type: "bar", data: { labels: models.map(m => m.name), datasets: [
        { label: "Validation", data: models.map(m => m.validation[k]), backgroundColor: "#338ced", barPercentage: 0.8, categoryPercentage: 0.7 },
        { label: "Test", data: models.map(m => m.test[k]), backgroundColor: "#00a888", barPercentage: 0.8, categoryPercentage: 0.7 }] },
      options: { plugins: { tooltip: { callbacks: { label: c => `${c.dataset.label}: ${fmt(c.raw)}` } } }, scales: { y: { min: 0, max: 1, title: { display: true, text: msel.options[msel.selectedIndex].text } }, x: { grid: { display: false } } } } });
  };
  msel.addEventListener("change", compare); compare();

  const sel = document.getElementById("model-select");
  fillSelect(sel, models.map(m => m.name), models.find(m => m.validation.f1_macro === bestVal).name);
  const detail = () => {
    const m = models.find(x => x.name === sel.value), t = m.test;
    document.getElementById("model-desc").textContent = `${m.description} Saved as ${m.model_file}.`;
    document.getElementById("cm").innerHTML = confusionTable(t.confusion_matrix);
    const rep = t.classification_report;
    let h = `<table class="table table-sm tabular"><thead><tr><th>Class</th><th class="text-end">Precision</th><th class="text-end">Recall</th><th class="text-end">F1</th><th class="text-end">Support</th></tr></thead><tbody>`;
    [...RISK_LABELS, "macro avg", "weighted avg"].forEach(l => { const r = rep[l]; h += `<tr><th scope="row">${RISK_LABELS.includes(l) ? riskBadge(l) : l}</th><td class="text-end">${fmt(r.precision)}</td><td class="text-end">${fmt(r.recall)}</td><td class="text-end">${fmt(r["f1-score"])}</td><td class="text-end">${r.support}</td></tr>`; });
    h += `<tr><th scope="row">accuracy</th><td></td><td></td><td class="text-end">${fmt(rep.accuracy)}</td><td></td></tr>`;
    document.getElementById("report").innerHTML = h + "</tbody></table>";
    makeChart("roc-chart", { type: "line", data: { datasets: [...RISK_LABELS.map(l => ({ label: `${l} (AUC ${fmt(t.roc[l].auc)})`, data: t.roc[l].fpr.map((x, i) => ({ x, y: t.roc[l].tpr[i] })), borderColor: RISK_COLORS[l], backgroundColor: RISK_COLORS[l], pointRadius: 0, tension: 0 })),
      { label: "Chance", data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: "#4d6a8a", borderDash: [5, 5], pointRadius: 0, borderWidth: 1 }] },
      options: { parsing: false, scales: { x: { type: "linear", min: 0, max: 1, title: { display: true, text: "False positive rate" } }, y: { min: 0, max: 1, title: { display: true, text: "True positive rate" } } }, plugins: { tooltip: { mode: "nearest", intersect: false } } } });
    makeChart("pr-chart", { type: "line", data: { datasets: RISK_LABELS.map(l => ({ label: `${l} (AP ${fmt(t.pr[l].ap)})`, data: t.pr[l].recall.map((x, i) => ({ x, y: t.pr[l].precision[i] })), borderColor: RISK_COLORS[l], backgroundColor: RISK_COLORS[l], pointRadius: 0, stepped: true })) },
      options: { parsing: false, scales: { x: { type: "linear", min: 0, max: 1, title: { display: true, text: "Recall" } }, y: { min: 0, max: 1.02, title: { display: true, text: "Precision" } } }, plugins: { tooltip: { mode: "nearest", intersect: false } } } });
  };
  sel.addEventListener("change", detail); detail();
}
