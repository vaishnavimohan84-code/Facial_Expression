/* result.js - renders a real prediction (and the 3-model comparison) returned by the API. */
function probBars(probs, top) {
  return Object.entries(probs).sort((a, b) => b[1] - a[1]).map(([k, v]) => {
    const c = (EMOTION_STYLE[k] || {}).color || "#2563eb";
    return `<div class="prob-row ${k === top ? "top" : ""}"><span class="nm">${esc(k)}</span>
      <span class="bar"><i style="width:${Math.max(v, 0.4)}%;background:${c}"></i></span><span class="pc">${v.toFixed(2)}%</span></div>`;
  }).join("");
}
function imagePanels(p) {
  const face = p.face_detected
    ? `<div class="img-panel"><img src="${p.face_url}" alt="Detected face" onerror="this.replaceWith('Image unavailable')"><div class="cap">Detected face (model input)</div></div>`
    : `<div class="img-panel d-flex flex-column justify-content-center text-muted" style="min-height:150px"><i class="bi bi-exclamation-triangle fs-3 text-warning"></i>No face detected - full image used<div class="cap">Detected face</div></div>`;
  return `<div class="img-panel"><img src="${p.original_url}" alt="Original" onerror="this.replaceWith('Image no longer available')"><div class="cap">Original image</div></div>` + `<div class="mt-3">${face}</div>`;
}

function renderResult(p, el) {
  const s = EMOTION_STYLE[p.predicted_emotion] || {emoji: "", color: "#2563eb"};
  el.innerHTML = `<div class="row g-4">
    <div class="col-lg-4">${imagePanels(p)}</div>
    <div class="col-lg-8"><div class="card-x">
      <div class="result-hero mb-3">
        <div class="result-emoji">${s.emoji}</div>
        <div><div class="text-muted small fw-semibold text-uppercase">Predicted emotion</div>
          <div class="result-emotion" style="color:${s.color}">${esc(p.predicted_emotion)}</div></div>
        <div class="ms-auto text-end"><div class="text-muted small fw-semibold text-uppercase">Confidence</div>
          <div class="fs-2 fw-bold">${p.confidence.toFixed(2)}%</div></div>
      </div>
      <div class="d-flex flex-wrap gap-2 mb-3">
        ${algoBadge(p.algorithm)}
        <span class="badge-soft b-gray"><i class="bi bi-stopwatch me-1"></i>${fmtMs(p.processing_time_ms)}</span>
        <span class="badge-soft b-gray"><i class="bi bi-calendar3 me-1"></i>${fmtDate(p.created_at)}</span>
        <span class="badge-soft ${p.face_detected ? "b-green" : "b-amber"}">${p.face_detected ? "Face detected" : "Full image"}</span>
      </div>
      <h6 class="fw-semibold mb-3">Class-wise probability distribution</h6>
      ${probBars(p.probabilities, p.predicted_emotion)}
      <div class="chart-box sm mt-3"><canvas id="probChart"></canvas></div>
    </div></div></div>`;
  el.hidden = false;
  const labels = Object.keys(p.probabilities);
  makeChart("probChart", {type: "bar", data: {labels: labels.map(l => l[0].toUpperCase() + l.slice(1)),
    datasets: [{data: labels.map(l => p.probabilities[l]), backgroundColor: labels.map(l => (EMOTION_STYLE[l] || {}).color), borderRadius: 6}]},
    options: {maintainAspectRatio: false, plugins: {legend: {display: false}, tooltip: {callbacks: {label: c => c.parsed.y.toFixed(2) + "%"}}},
      scales: {y: {beginAtZero: true, max: 100, title: {display: true, text: "Probability (%)"}}}}});
}

function renderComparison(preds, el) {
  const order = ["CNN", "DANN", "CNCL-IR"];
  preds = order.map(n => preds.find(p => p.algorithm === n)).filter(Boolean);
  if (!preds.length) { el.innerHTML = emptyState("bi-inbox", "No results to compare."); el.hidden = false; return; }
  const agree = new Set(preds.map(p => p.predicted_emotion)).size === 1;
  const first = preds[0];
  const rows = preds.map(p => `<tr><td>${algoBadge(p.algorithm)}</td><td>${emoChip(p.predicted_emotion)}</td>
    <td class="fw-semibold">${p.confidence.toFixed(2)}%</td><td>${fmtMs(p.processing_time_ms)}</td></tr>`).join("");
  el.innerHTML = `<div class="row g-4">
    <div class="col-lg-4">${imagePanels(first)}</div>
    <div class="col-lg-8"><div class="card-x">
      <h5>Prediction comparison</h5>
      <div class="alert ${agree ? "alert-success" : "alert-warning"} py-2">${agree
        ? `<i class="bi bi-check-circle me-1"></i>All ${preds.length} models agree: <b>${esc(first.predicted_emotion)}</b>.`
        : `<i class="bi bi-exclamation-circle me-1"></i>The models disagree - compare the confidences below.`}</div>
      <div class="table-responsive"><table class="table mb-0"><thead><tr><th>Algorithm</th><th>Predicted emotion</th><th>Confidence</th><th>Processing time</th></tr></thead><tbody>${rows}</tbody></table></div>
    </div></div>
    <div class="col-lg-4"><div class="card-x"><h5>Confidence comparison</h5><div class="chart-box"><canvas id="cmpConf"></canvas></div></div></div>
    <div class="col-lg-4"><div class="card-x"><h5>Prediction profile (radar)</h5><div class="chart-box"><canvas id="cmpRadar"></canvas></div></div></div>
    <div class="col-lg-4"><div class="card-x"><h5>Processing time</h5><div class="chart-box"><canvas id="cmpTime"></canvas></div></div></div>
    <div class="col-12"><div class="card-x"><h5>Class-wise probability chart</h5><div class="chart-box"><canvas id="cmpClass"></canvas></div></div></div>
  </div>`;
  el.hidden = false;
  const algos = preds.map(p => p.algorithm), colors = algos.map(a => ALGO_COLORS[a]);
  const emos = Object.keys(first.probabilities), cap = s => s[0].toUpperCase() + s.slice(1);
  makeChart("cmpConf", {type: "bar", data: {labels: algos.map((a, i) => `${a} (${preds[i].predicted_emotion})`),
    datasets: [{data: preds.map(p => p.confidence), backgroundColor: colors, borderRadius: 8}]},
    options: {maintainAspectRatio: false, plugins: {legend: {display: false}}, scales: {y: {beginAtZero: true, max: 100, title: {display: true, text: "Confidence (%)"}}}}});
  makeChart("cmpRadar", {type: "radar", data: {labels: emos.map(cap), datasets: preds.map(p => ({label: p.algorithm,
    data: emos.map(e => p.probabilities[e]), borderColor: ALGO_COLORS[p.algorithm], backgroundColor: ALGO_COLORS[p.algorithm] + "22", pointRadius: 2}))},
    options: {maintainAspectRatio: false, scales: {r: {beginAtZero: true, max: 100, ticks: {display: false}}}}});
  makeChart("cmpTime", {type: "bar", data: {labels: algos, datasets: [{data: preds.map(p => p.processing_time_ms), backgroundColor: colors, borderRadius: 8}]},
    options: {maintainAspectRatio: false, plugins: {legend: {display: false}}, scales: {y: {beginAtZero: true, title: {display: true, text: "milliseconds"}}}}});
  makeChart("cmpClass", {type: "bar", data: {labels: emos.map(cap), datasets: preds.map(p => ({label: p.algorithm,
    data: emos.map(e => p.probabilities[e]), backgroundColor: ALGO_COLORS[p.algorithm], borderRadius: 4}))},
    options: {maintainAspectRatio: false, scales: {y: {beginAtZero: true, max: 100, title: {display: true, text: "Probability (%)"}}}}});
}
