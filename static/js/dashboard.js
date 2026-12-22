/* dashboard.js - user dashboard cards, charts and recent history from /api/dashboard. */
(async function () {
  try {
    const [d, m] = await Promise.all([api("/api/dashboard"), api("/api/models")]);
    sTotal.textContent = d.total_predictions; sImages.textContent = d.images_analysed;
    sTop.textContent = d.top_emotion ? `${EMOTION_STYLE[d.top_emotion].emoji} ${d.top_emotion}` : "–";
    sModels.textContent = `${m.models.filter(x => x.available).length} / ${m.models.length}`;
    const emo = Object.keys(d.emotion_distribution);
    if (d.total_predictions === 0) {
      emoWrap.innerHTML = emptyState("bi-pie-chart", "No predictions yet."); algoWrap.innerHTML = emptyState("bi-bar-chart", "No usage yet.");
    } else {
      makeChart("emoChart", {type: "doughnut", data: {labels: emo.map(e => e[0].toUpperCase() + e.slice(1)),
        datasets: [{data: emo.map(e => d.emotion_distribution[e]), backgroundColor: emo.map(e => EMOTION_STYLE[e].color), borderWidth: 2}]},
        options: {maintainAspectRatio: false, cutout: "62%", plugins: {legend: {position: "right"}}}});
      const al = Object.keys(d.algorithm_usage);
      makeChart("algoChart", {type: "bar", data: {labels: al, datasets: [{data: al.map(a => d.algorithm_usage[a]), backgroundColor: al.map(a => ALGO_COLORS[a]), borderRadius: 8}]},
        options: {maintainAspectRatio: false, plugins: {legend: {display: false}}, scales: {y: {beginAtZero: true, ticks: {precision: 0}}}}});
    }
    recentBody.innerHTML = d.recent.length ? d.recent.map(p => `<tr><td>${thumb(p)}</td><td>${emoChip(p.predicted_emotion)}</td><td>${algoBadge(p.algorithm)}</td>
      <td class="fw-semibold">${p.confidence.toFixed(1)}%</td><td class="text-muted">${fmtDate(p.created_at)}</td>
      <td class="text-end"><a class="btn btn-sm btn-light" href="/prediction/${p.id}">View</a></td></tr>`).join("")
      : `<tr><td colspan="6">${emptyState("bi-inbox", "No predictions yet - upload your first image.")}</td></tr>`;
  } catch (e) { toast(e.message, "danger"); }
})();
