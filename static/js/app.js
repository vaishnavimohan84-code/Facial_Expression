/* app.js - shared helpers: CSRF-aware fetch, toasts, emotion styling, formatting, sidebar. */
const EMOTION_STYLE = {
  angry:   {emoji: "😠", color: "#dc2626", bg: "#fee2e2"},
  disgust: {emoji: "🤢", color: "#65a30d", bg: "#ecfccb"},
  fear:    {emoji: "😨", color: "#7c3aed", bg: "#ede9fe"},
  happy:   {emoji: "😊", color: "#d97706", bg: "#fef3c7"},
  neutral: {emoji: "😐", color: "#475569", bg: "#e2e8f0"},
  sad:     {emoji: "😢", color: "#2563eb", bg: "#dbeafe"},
  surprise:{emoji: "😮", color: "#db2777", bg: "#fce7f3"},
};
const ALGO_COLORS = {"CNN": "#2563eb", "DANN": "#7c3aed", "CNCL-IR": "#0d9488"};
const csrfToken = () => document.querySelector('meta[name="csrf-token"]')?.content || "";

async function api(url, opts = {}) {
  const o = {credentials: "same-origin", headers: {}, ...opts};
  if (o.method && o.method !== "GET") o.headers["X-CSRFToken"] = csrfToken();
  if (o.json !== undefined) { o.headers["Content-Type"] = "application/json"; o.body = JSON.stringify(o.json); }
  let res, data = {};
  try { res = await fetch(url, o); } catch (e) { throw new Error("Network error - is the server running?"); }
  if (res.status === 401) { window.location = "/login?next=" + encodeURIComponent(location.pathname); throw new Error("Please sign in."); }
  try { data = await res.json(); } catch (e) { /* non-JSON */ }
  if (!res.ok || data.success === false) {
    const err = new Error(data.error || `Request failed (${res.status})`);
    err.status = res.status; err.data = data; throw err;
  }
  return data;
}

function esc(s) { return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c])); }
function emoChip(e) {
  const s = EMOTION_STYLE[e] || {emoji: "", color: "#334155", bg: "#eef2f7"};
  return `<span class="emo-chip" style="--chip-bg:${s.bg};--chip-fg:${s.color}">${s.emoji} ${esc(e)}</span>`;
}
function algoBadge(a) { return `<span class="badge-soft ${a === "CNCL-IR" ? "b-green" : a === "DANN" ? "b-purple" : "b-blue"}">${esc(a)}</span>`; }
function fmtDate(iso) { const d = new Date(iso); return isNaN(d) ? "" : d.toLocaleString([], {dateStyle: "medium", timeStyle: "short"}); }
function fmtMs(ms) { return ms >= 1000 ? (ms / 1000).toFixed(2) + " s" : Number(ms).toFixed(1) + " ms"; }
function pct(v, d = 2) { return v == null ? "n/a" : (v * 100).toFixed(d) + "%"; }
function secs(v) { return v == null ? "n/a" : Number(v).toFixed(2) + " s"; }
function thumb(p) { return `<img class="thumb" src="${p.original_url}" alt="" loading="lazy" onerror="this.style.visibility='hidden'">`; }

function toast(msg, type = "success") {
  let wrap = document.querySelector(".toast-wrap");
  if (!wrap) { wrap = document.createElement("div"); wrap.className = "toast-wrap"; document.body.appendChild(wrap); }
  const el = document.createElement("div");
  el.className = `toast align-items-center text-bg-${type} border-0 show`;
  el.innerHTML = `<div class="d-flex"><div class="toast-body">${esc(msg)}</div><button class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast"></button></div>`;
  wrap.appendChild(el);
  el.querySelector(".btn-close").onclick = () => el.remove();
  setTimeout(() => el.remove(), 5000);
}

function emptyState(icon, text) { return `<div class="empty"><i class="bi ${icon}"></i>${esc(text)}</div>`; }
const charts = {};
function makeChart(id, config) {
  if (charts[id]) charts[id].destroy();
  const el = document.getElementById(id);
  if (!el) return null;
  charts[id] = new Chart(el, config);
  return charts[id];
}
if (window.Chart) {
  Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
  Chart.defaults.color = "#64748b";
  Chart.defaults.plugins.legend.labels.usePointStyle = true;
}

document.addEventListener("DOMContentLoaded", () => {
  const sb = document.querySelector(".sidebar"), bd = document.querySelector(".sidebar-backdrop");
  document.querySelector("#menuToggle")?.addEventListener("click", () => { sb.classList.toggle("open"); bd.classList.toggle("show"); });
  bd?.addEventListener("click", () => { sb.classList.remove("open"); bd.classList.remove("show"); });
  // Bootstrap-style client-side validation for forms marked .needs-validation
  document.querySelectorAll("form.needs-validation").forEach(f => f.addEventListener("submit", e => {
    const pw = f.querySelector("[name=password]"), cf = f.querySelector("[name=confirm_password]");
    if (pw && cf) cf.setCustomValidity(pw.value === cf.value ? "" : "Passwords do not match");
    if (!f.checkValidity()) { e.preventDefault(); e.stopPropagation(); }
    f.classList.add("was-validated");
  }));
});
