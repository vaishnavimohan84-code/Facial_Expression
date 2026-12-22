/* performance.js - model metrics, comparison charts, training history and confusion matrices.
   All numbers come from /api/models/metrics (saved evaluation files); nothing is hard-coded. */
(async function () {
  try {
    const [info, perf] = await Promise.all([api("/api/models"), api("/api/models/metrics")]);
    modelStatus.innerHTML = info.models.map(m => `<div class="col-md-4"><div class="card-x py-3"><div class="d-flex justify-content-between">
      <b>${algoBadge(m.algorithm)}</b><span class="badge-soft ${m.available ? "b-green" : "b-red"}">${m.available ? "Model loaded from checkpoint" : "Checkpoint missing"}</span></div>
      <div class="small text-muted mt-2">${m.available ? `${esc(m.file_name)} · ${m.size_mb} MB` : esc(m.message)}</div></div></div>`).join("");
    if (!perf.available) { perfNone.textContent = perf.message; perfNone.hidden = false; return; }
    perfBody.hidden = false;
    const M = perf.metrics, names = M.map(m => m.algorithm), colors = names.map(n => ALGO_COLORS[n]);
    algoCards.innerHTML = M.map(m => `<div class="col-lg-4"><div class="card-x"><div class="d-flex justify-content-between align-items-center mb-2"><h5 class="mb-0">${esc(m.algorithm)} performance</h5>${algoBadge(m.algorithm)}</div>
      <div class="row g-2 text-center">${[["Accuracy", pct(m.accuracy)], ["Precision", pct(m.precision)], ["Recall", pct(m.recall)], ["F1-score", pct(m.f1_score)]]
        .map(([k, v]) => `<div class="col-6"><div class="p-2 rounded-3" style="background:#f4f7fd"><div class="small text-muted">${k}</div><div class="fs-5 fw-bold">${v}</div></div></div>`).join("")}</div>
      <div class="small text-muted mt-2">Train ${secs(m.training_time)} · Test ${secs(m.testing_time)}</div></div></div>`).join("");
    cmpBody.innerHTML = M.map(m => `<tr><td>${algoBadge(m.algorithm)}</td><td>${pct(m.accuracy)}</td><td>${pct(m.precision)}</td><td>${pct(m.recall)}</td><td>${pct(m.f1_score)}</td><td>${secs(m.training_time)}</td><td>${secs(m.testing_time)}</td></tr>`).join("");
    const bar = (id, field, scale, unit) => makeChart(id, {type: "bar", data: {labels: names, datasets: [{data: M.map(m => m[field] == null ? null : m[field] * scale), backgroundColor: colors, borderRadius: 8}]},
      options: {maintainAspectRatio: false, plugins: {legend: {display: false}, tooltip: {callbacks: {label: c => c.parsed.y.toFixed(2) + unit}}},
        scales: {y: {beginAtZero: true, ...(scale === 100 ? {max: 100} : {}), title: {display: true, text: unit.trim() || "seconds"}}}}});
    bar("cAcc", "accuracy", 100, " %"); bar("cPre", "precision", 100, " %"); bar("cRec", "recall", 100, " %"); bar("cF1", "f1_score", 100, " %");
    bar("cTrain", "training_time", 1, " s"); bar("cTest", "testing_time", 1, " s");

    // training history
    const hist = perf.histories, img = perf.images;
    const hn = Object.keys(hist);
    histCharts.innerHTML = names.map(n => {
      if (hist[n]) return `<div class="col-lg-4"><div class="card-x"><h5>${esc(n)} - loss</h5><div class="chart-box sm"><canvas id="hl-${n}"></canvas></div></div></div>
        <div class="col-lg-4"><div class="card-x"><h5>${esc(n)} - accuracy</h5><div class="chart-box sm"><canvas id="ha-${n}"></canvas></div></div></div>` ;
      if (img[n]?.history) return `<div class="col-lg-4"><div class="card-x"><h5>${esc(n)} training history</h5><img class="img-fluid" src="${img[n].history}"></div></div>`;
      return `<div class="col-lg-4"><div class="card-x"><h5>${esc(n)}</h5>${emptyState("bi-graph-up", "No training history available.")}</div></div>`;
    }).join("");
    hn.forEach(n => {
      const h = hist[n], ep = h.train_loss.map((_, i) => i + 1);
      const line = (id, a, b, ylab) => makeChart(id, {type: "line", data: {labels: ep, datasets: [
        {label: "Train", data: a, borderColor: ALGO_COLORS[n], backgroundColor: ALGO_COLORS[n], tension: .3, pointRadius: 2},
        {label: "Validation", data: b, borderColor: "#f59e0b", backgroundColor: "#f59e0b", tension: .3, pointRadius: 2, borderDash: [5, 4]}]},
        options: {maintainAspectRatio: false, scales: {x: {title: {display: true, text: "Epoch"}}, y: {title: {display: true, text: ylab}}}}});
      if (document.getElementById(`hl-${n}`)) { line(`hl-${n}`, h.train_loss, h.val_loss, "Loss"); line(`ha-${n}`, (h.train_acc || []).map(x => x * 100), (h.val_acc || []).map(x => x * 100), "Accuracy (%)"); }
    });

    // confusion matrices
    cmCards.innerHTML = names.map(n => {
      const c = perf.confusion_matrices[n];
      if (c) return `<div class="col-xl-4 col-lg-6"><div class="card-x"><h5>${esc(n)}</h5>${confusionTable(c)}</div></div>`;
      if (img[n]?.confusion) return `<div class="col-xl-4 col-lg-6"><div class="card-x"><h5>${esc(n)}</h5><img class="img-fluid" src="${img[n].confusion}" alt="${esc(n)} confusion matrix"></div></div>`;
      return `<div class="col-xl-4 col-lg-6"><div class="card-x"><h5>${esc(n)}</h5>${emptyState("bi-grid-3x3", "No confusion matrix available.")}</div></div>`;
    }).join("");
  } catch (e) { toast(e.message, "danger"); }

  function confusionTable(c) {
    const max = Math.max(...c.matrix.flat(), 1);
    const head = `<tr><th></th>${c.labels.map(l => `<th>${esc(l.slice(0, 4))}</th>`).join("")}</tr>`;
    const rows = c.matrix.map((r, i) => `<tr><th class="row-h">${esc(c.labels[i])}</th>${r.map((v, j) => {
      const a = v / max, dark = a > .5;
      return `<td style="background:rgba(37,99,235,${(0.06 + a * .94).toFixed(2)});color:${dark ? "#fff" : "#0f172a"};${i === j ? "font-weight:700" : ""}">${v}</td>`;
    }).join("")}</tr>`).join("");
    return `<div class="table-responsive"><table class="cm-table">${head}${rows}</table></div><div class="small text-muted mt-2">Rows = true class, columns = predicted class.</div>`;
  }
})();
