/* admin.js - admin dashboard: overview, user management, prediction management, models, dataset, performance. */
(function () {
  const modal = new bootstrap.Modal(document.getElementById("confirmModal"));
  let action = null, pPage = 1, timer;
  const ask = (text, fn) => { confirmText.textContent = text; action = fn; modal.show(); };
  confirmBtn.addEventListener("click", async () => { modal.hide(); try { await action(); } catch (e) { toast(e.message, "danger"); } });

  async function overview() {
    const d = await api("/api/admin/overview");
    aUsers.textContent = d.total_users; aPreds.textContent = d.total_predictions; aImgs.textContent = d.images_analysed; aAdmins.textContent = d.total_admins;
    const al = Object.keys(d.algorithm_usage), em = Object.keys(d.emotion_distribution);
    makeChart("aAlgo", {type: "bar", data: {labels: al, datasets: [{data: al.map(a => d.algorithm_usage[a]), backgroundColor: al.map(a => ALGO_COLORS[a]), borderRadius: 8}]},
      options: {maintainAspectRatio: false, plugins: {legend: {display: false}}, scales: {y: {beginAtZero: true, ticks: {precision: 0}}}}});
    makeChart("aEmo", {type: "doughnut", data: {labels: em, datasets: [{data: em.map(e => d.emotion_distribution[e]), backgroundColor: em.map(e => EMOTION_STYLE[e].color)}]},
      options: {maintainAspectRatio: false, cutout: "60%", plugins: {legend: {position: "right"}}}});
    aActivity.innerHTML = d.activity.length ? d.activity.map(a => `<div class="d-flex gap-2 py-2 border-bottom"><i class="bi ${a.type === "registration" ? "bi-person-plus text-primary" : "bi-activity text-success"}"></i>
      <div><div class="small">${esc(a.text)}</div><div class="text-muted" style="font-size:.72rem">${fmtDate(a.time)}</div></div></div>`).join("") : emptyState("bi-inbox", "No activity yet.");
  }
  async function users() {
    const d = await api("/api/admin/users?q=" + encodeURIComponent(uSearch.value.trim()));
    uBody.innerHTML = d.users.map(u => `<tr><td class="fw-semibold">${esc(u.name)}</td><td>${esc(u.email)}</td>
      <td><span class="badge-soft ${u.role === "admin" ? "b-purple" : "b-blue"}">${u.role}</span></td><td>${u.total_predictions}</td><td class="text-muted">${fmtDate(u.created_at)}</td>
      <td class="text-end text-nowrap">${u.id === ME ? '<span class="text-muted small">You</span>' : `
        <button class="btn btn-sm btn-light" data-role="${u.id}" data-to="${u.role === "admin" ? "user" : "admin"}">${u.role === "admin" ? "Make user" : "Make admin"}</button>
        <button class="btn btn-sm btn-outline-danger" data-deluser="${u.id}" data-name="${esc(u.name)}"><i class="bi bi-trash"></i></button>`}</td></tr>`).join("") || `<tr><td colspan="6">${emptyState("bi-people", "No users found.")}</td></tr>`;
  }
  uSearch.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(users, 300); });
  uBody.addEventListener("click", e => {
    const r = e.target.closest("[data-role]"), d = e.target.closest("[data-deluser]");
    if (r) ask(`Change this user's role to ${r.dataset.to}?`, async () => { await api(`/api/admin/users/${r.dataset.role}`, {method: "PATCH", json: {role: r.dataset.to}}); toast("Role updated."); users(); overview(); });
    if (d) ask(`Delete user "${d.dataset.name}" together with all their predictions and images? This cannot be undone.`, async () => { await api(`/api/admin/users/${d.dataset.deluser}`, {method: "DELETE"}); toast("User deleted."); users(); overview(); preds(); });
  });
  async function preds() {
    const p = new URLSearchParams({page: pPage}); if (pAlgo.value) p.set("algorithm", pAlgo.value); if (pEmo.value) p.set("emotion", pEmo.value);
    const d = await api("/api/admin/predictions?" + p);
    pBody.innerHTML = d.predictions.map(r => `<tr><td>${thumb(r)}</td><td>${esc(r.user)}<div class="small text-muted">${esc(r.user_email)}</div></td><td>${emoChip(r.predicted_emotion)}</td><td>${algoBadge(r.algorithm)}</td>
      <td>${r.confidence.toFixed(1)}%</td><td class="text-muted">${fmtDate(r.created_at)}</td><td class="text-end"><button class="btn btn-sm btn-outline-danger" data-delp="${r.id}"><i class="bi bi-trash"></i></button></td></tr>`).join("")
      || `<tr><td colspan="7">${emptyState("bi-inbox", "No predictions.")}</td></tr>`;
    pInfo.textContent = `${d.total} prediction(s)`;
    let s = ""; for (let i = 1; i <= d.pages; i++) s += `<li class="page-item ${i === d.page ? "active" : ""}"><a class="page-link" href="#" data-p="${i}">${i}</a></li>`;
    pPager.innerHTML = d.pages > 1 ? s : "";
  }
  [pAlgo, pEmo].forEach(el => el.addEventListener("change", () => { pPage = 1; preds(); }));
  pPager.addEventListener("click", e => { const a = e.target.closest("[data-p]"); if (a) { e.preventDefault(); pPage = +a.dataset.p; preds(); } });
  pBody.addEventListener("click", e => { const b = e.target.closest("[data-delp]"); if (b) ask("Delete this prediction and its image?", async () => { await api(`/api/admin/predictions/${b.dataset.delp}`, {method: "DELETE"}); toast("Deleted."); preds(); overview(); }); });

  async function models() {
    const d = await api("/api/admin/models");
    mModels.innerHTML = d.models.map(m => `<div class="col-lg-4"><div class="card-x"><div class="d-flex justify-content-between mb-2">${algoBadge(m.algorithm)}<span class="badge-soft ${m.available ? "b-green" : "b-red"}">${m.available ? "Available" : "Missing"}</span></div>
      <p class="small text-muted">${esc(m.description)}</p><dl class="row small mb-0"><dt class="col-4">Version</dt><dd class="col-8">${esc(m.version)}</dd><dt class="col-4">Path</dt><dd class="col-8 text-break">${esc(m.path)}</dd>
      ${m.available ? `<dt class="col-4">Size</dt><dd class="col-8">${m.size_mb} MB</dd><dt class="col-4">Modified</dt><dd class="col-8">${esc(m.last_modified)}</dd>` : `<dt class="col-4">Status</dt><dd class="col-8 text-danger">${esc(m.message)}</dd>`}
      <dt class="col-4">Device</dt><dd class="col-8">${esc(d.device)}</dd></dl></div></div>`).join("");
  }
  async function dataset() {
    const {dataset: ds} = await api("/api/admin/dataset");
    if (!ds.available) { dDataset.innerHTML = emptyState("bi-database-x", ds.message); return; }
    const classes = ds.classes || Object.keys((ds.splits?.train) || {});
    const sp = ds.splits || {};
    dDataset.innerHTML = `<h5>Dataset: ${esc(ds.name || "FER")}</h5><p class="text-muted small">Input size ${esc(ds.image_size || 48)}×${esc(ds.image_size || 48)} grayscale · ${classes.length} classes</p>
      <div class="table-responsive"><table class="table"><thead><tr><th>Split</th>${classes.map(c => `<th>${esc(c)}</th>`).join("")}<th>Total</th></tr></thead><tbody>
      ${Object.entries(sp).map(([k, v]) => `<tr><td class="fw-semibold text-capitalize">${esc(k)}</td>${classes.map(c => `<td>${v[c] ?? 0}</td>`).join("")}<td class="fw-bold">${Object.values(v).reduce((a, b) => a + b, 0)}</td></tr>`).join("")}</tbody></table></div>`;
  }
  async function perf() {
    const d = await api("/api/models/comparison");
    perfTable.innerHTML = d.available ? `<div class="table-responsive"><table class="table"><thead><tr><th>Algorithm</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>Train time</th><th>Test time</th></tr></thead><tbody>
      ${d.table.map(m => `<tr><td>${algoBadge(m.algorithm)}</td><td>${pct(m.accuracy)}</td><td>${pct(m.precision)}</td><td>${pct(m.recall)}</td><td>${pct(m.f1_score)}</td><td>${secs(m.training_time)}</td><td>${secs(m.testing_time)}</td></tr>`).join("")}</tbody></table></div>`
      : emptyState("bi-speedometer2", "No evaluation results found. Run train_models.py first.");
  }
  Promise.all([overview(), users(), preds(), models(), dataset(), perf()]).catch(e => toast(e.message, "danger"));
})();
