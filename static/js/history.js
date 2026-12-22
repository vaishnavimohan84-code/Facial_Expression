/* history.js - search / filter / paginate / delete prediction history. */
(function () {
  let page = 1, pending = null, timer;
  const modal = new bootstrap.Modal(document.getElementById("confirmModal"));
  async function load() {
    const p = new URLSearchParams({page, per_page: 10});
    if (q.value.trim()) p.set("q", q.value.trim()); if (fAlgo.value) p.set("algorithm", fAlgo.value); if (fEmo.value) p.set("emotion", fEmo.value);
    try {
      const d = await api("/api/predictions?" + p);
      histBody.innerHTML = d.predictions.length ? d.predictions.map(r => `<tr><td>${thumb(r)}<div class="small text-muted text-truncate" style="max-width:130px">${esc(r.image)}</div></td>
        <td>${emoChip(r.predicted_emotion)}</td><td>${algoBadge(r.algorithm)}</td><td class="fw-semibold">${r.confidence.toFixed(2)}%</td>
        <td class="text-muted">${fmtDate(r.created_at)}</td><td class="text-end text-nowrap">
        <a class="btn btn-sm btn-light" href="/prediction/${r.id}"><i class="bi bi-eye"></i> Details</a>
        <button class="btn btn-sm btn-outline-danger" data-del="${r.id}"><i class="bi bi-trash"></i></button></td></tr>`).join("")
        : `<tr><td colspan="6">${emptyState("bi-inbox", "No predictions match your filters.")}</td></tr>`;
      histInfo.textContent = `${d.total} prediction${d.total === 1 ? "" : "s"}`;
      let pg = ""; for (let i = 1; i <= d.pages; i++) pg += `<li class="page-item ${i === d.page ? "active" : ""}"><a class="page-link" href="#" data-p="${i}">${i}</a></li>`;
      pager.innerHTML = d.pages > 1 ? pg : "";
    } catch (e) { toast(e.message, "danger"); }
  }
  q.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(() => { page = 1; load(); }, 300); });
  [fAlgo, fEmo].forEach(el => el.addEventListener("change", () => { page = 1; load(); }));
  reset.addEventListener("click", () => { q.value = fAlgo.value = fEmo.value = ""; page = 1; load(); });
  pager.addEventListener("click", e => { const a = e.target.closest("[data-p]"); if (a) { e.preventDefault(); page = +a.dataset.p; load(); } });
  histBody.addEventListener("click", e => { const b = e.target.closest("[data-del]"); if (!b) return;
    pending = {url: `/api/predictions/${b.dataset.del}`}; confirmText.textContent = "Delete this prediction and its stored image? This cannot be undone."; modal.show(); });
  clearAll.addEventListener("click", () => { pending = {url: "/api/predictions"}; confirmText.textContent = "Delete ALL of your prediction history and stored images? This cannot be undone."; modal.show(); });
  confirmBtn.addEventListener("click", async () => {
    if (!pending) return;
    try { await api(pending.url, {method: "DELETE"}); toast("Deleted."); modal.hide(); pending = null; load(); } catch (e) { toast(e.message, "danger"); }
  });
  load();
})();
