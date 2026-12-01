document.getElementById("preview").innerHTML = loadingHTML();
withReport("data_summary", ["preview", "describe", "kpis"], d => {
  const missRaw = Object.values(d.missing_raw).reduce((a, b) => a + b, 0);
  const kp = [["Raw rows", d.raw_shape[0].toLocaleString(), "bi-file-earmark-spreadsheet", "before cleaning"],
    ["Clean rows", d.clean_shape[0].toLocaleString(), "bi-check2-square", `${(d.raw_shape[0] - d.clean_shape[0])} duplicates removed`],
    ["Columns", d.raw_shape[1], "bi-layout-three-columns", "11 inputs · 2 targets · 2 metadata"],
    ["Missing cells (raw)", missRaw.toLocaleString(), "bi-question-diamond", "imputed inside the pipeline"]];
  document.getElementById("kpis").innerHTML = kp.map(([l, v, i, s]) => `<div class="col-6 col-xl-3"><div class="card stat-card h-100"><div class="d-flex justify-content-between"><div>
    <div class="stat-label">${l}</div><div class="stat-value tabular">${v}</div><div class="stat-sub">${s}</div></div><div class="stat-icon"><i class="bi ${i}"></i></div></div></div></div>`).join("");

  const cols = d.columns.map(c => c.name);
  let h = `<table class="table table-sm table-striped table-hover"><thead><tr>${cols.map(c => `<th scope="col">${esc(c)}</th>`).join("")}</tr></thead><tbody>`;
  d.preview.forEach(r => { h += "<tr>" + cols.map(c => r[c] === null ? `<td class="missing">NaN</td>` : `<td>${esc(r[c])}</td>`).join("") + "</tr>"; });
  document.getElementById("preview").innerHTML = h + "</tbody></table>";

  const stats = ["count", "mean", "std", "min", "25%", "50%", "75%", "max", "skew"];
  h = `<table class="table table-sm table-striped tabular"><thead><tr><th>Feature</th>${stats.map(s => `<th class="text-end">${s}</th>`).join("")}</tr></thead><tbody>`;
  for (const [f, row] of Object.entries(d.describe)) h += `<tr><th scope="row">${esc(f)}</th>${stats.map(s => `<td class="text-end">${fmt(row[s], s === "count" ? 0 : 2)}</td>`).join("")}</tr>`;
  document.getElementById("describe").innerHTML = h + "</tbody></table>";

  const miss = Object.entries(d.missing_raw).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]);
  makeChart("missing-chart", { type: "bar", data: { labels: miss.map(m => m[0]), datasets: [{ label: "Missing values", data: miss.map(m => m[1]), backgroundColor: "#d28e05", barThickness: 16 }] },
    options: { indexAxis: "y", plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: "Missing cells" } }, y: { grid: { display: false } } } } });

  const cd = d.class_distribution, tot = Object.values(cd).reduce((a, b) => a + b, 0);
  makeChart("class-chart", { type: "bar", data: { labels: RISK_LABELS, datasets: [{ label: "Records", data: RISK_LABELS.map(l => cd[l]), backgroundColor: RISK_LABELS.map(l => RISK_COLORS[l]), barThickness: 48 }] },
    options: { plugins: { legend: { display: false }, tooltip: { callbacks: { label: c => `${c.raw} records (${(100 * c.raw / tot).toFixed(1)}%)` } } }, scales: { y: { title: { display: true, text: "Records" } }, x: { grid: { display: false } } } } });
  document.getElementById("class-note").textContent = `Imbalanced by design: Very High is ${(100 * cd["Very High"] / tot).toFixed(1)}% of records. SMOTE is applied inside training pipelines only.`;

  const sel = document.getElementById("hist-feature");
  fillSelect(sel, Object.keys(d.histograms), "rainfall_intensity_mm_hr");
  const drawHist = () => {
    const hh = d.histograms[sel.value];
    const labels = hh.edges.slice(0, -1).map((e, i) => `${fmt(e, 1)}–${fmt(hh.edges[i + 1], 1)}`);
    makeChart("hist-chart", { type: "bar", data: { labels, datasets: RISK_LABELS.map(l => ({ label: l, data: hh.counts[l], backgroundColor: RISK_COLORS[l], borderColor: "#13263f", borderWidth: 1, borderRadius: 0 })) },
      options: { plugins: { tooltip: { mode: "index" } }, scales: { x: { stacked: true, title: { display: true, text: sel.value }, ticks: { maxRotation: 60, autoSkip: true, maxTicksLimit: 10 } }, y: { stacked: true, title: { display: true, text: "Records" } } } } });
  };
  sel.addEventListener("change", drawHist); drawHist();

  const csel = document.getElementById("cat-feature");
  const drawCat = () => {
    const cc = d.category_counts[csel.value], cats = Object.keys(cc);
    makeChart("cat-chart", { type: "bar", data: { labels: cats, datasets: RISK_LABELS.map(l => ({ label: l, data: cats.map(c => cc[c][l]), backgroundColor: RISK_COLORS[l], borderColor: "#13263f", borderWidth: 1, borderRadius: 0 })) },
      options: { plugins: { tooltip: { mode: "index" } }, scales: { x: { stacked: true, grid: { display: false } }, y: { stacked: true, title: { display: true, text: "Records" } } } } });
  };
  csel.addEventListener("change", drawCat); drawCat();

  const tc = Object.entries(d.top_correlations_with_risk);
  makeChart("corr-chart", { type: "bar", data: { labels: tc.map(t => t[0]), datasets: [{ label: "Pearson r", data: tc.map(t => t[1]), backgroundColor: tc.map(t => t[1] >= 0 ? POS : NEG), barThickness: 14 }] },
    options: { indexAxis: "y", plugins: { legend: { display: false } }, scales: { x: { min: -1, max: 1, title: { display: true, text: "Pearson r with risk level (0–3)" } }, y: { grid: { display: false } } } } });
});
