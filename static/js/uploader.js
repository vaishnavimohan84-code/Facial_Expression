/* uploader.js - preview / validate / replace / remove / submit for the upload component.
   Emits `fer:single` and `fer:compare` events (or redirects when data-redirect="true"). */
(function () {
  const root = document.getElementById("uploader");
  if (!root) return;
  const $ = id => document.getElementById(id);
  const maxBytes = Number(root.dataset.maxMb) * 1024 * 1024;
  const mode = root.dataset.mode, redirect = root.dataset.redirect === "true";
  let file = null;

  function setError(msg) { const e = $("fileError"); e.textContent = msg || ""; e.hidden = !msg; }
  function validate(f) {
    if (!/\.(jpe?g|png)$/i.test(f.name) || !/^image\/(jpeg|png)$/.test(f.type || "image/jpeg"))
      return "Unsupported file type. Please choose a JPG, JPEG or PNG image.";
    if (f.size === 0) return "The selected file is empty.";
    if (f.size > maxBytes) return `File is too large (${(f.size / 1048576).toFixed(1)} MB). Maximum is ${root.dataset.maxMb} MB.`;
    return null;
  }
  function select(f) {
    $("submitError").hidden = true; $("submitWarn").hidden = true;
    const err = f && validate(f);
    if (!f || err) { setError(err); clear(false); return; }
    setError(""); file = f;
    if ($("previewImg").src.startsWith("blob:")) URL.revokeObjectURL($("previewImg").src);
    $("previewImg").src = URL.createObjectURL(f);
    $("fileMeta").textContent = `${f.name} · ${(f.size / 1024).toFixed(0)} KB`;
    $("previewBox").hidden = false; $("dropzone").hidden = true; $("submitBtn").disabled = false;
  }
  function clear(resetError = true) {
    file = null; $("fileInput").value = ""; $("previewBox").hidden = true; $("dropzone").hidden = false;
    $("submitBtn").disabled = true; if (resetError) setError("");
  }

  const dz = $("dropzone");
  dz.addEventListener("click", () => $("fileInput").click());
  dz.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("fileInput").click(); } });
  ["dragenter", "dragover"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", e => select(e.dataTransfer.files[0]));
  $("fileInput").addEventListener("change", e => select(e.target.files[0]));
  $("replaceBtn").addEventListener("click", () => $("fileInput").click());
  $("removeBtn").addEventListener("click", () => clear());

  $("submitBtn").addEventListener("click", async () => {
    if (!file) return;
    const choice = document.querySelector('input[name="algorithm"]:checked')?.value || (mode === "compare" ? "compare" : "cnn");
    const fd = new FormData();
    fd.append("image", file);
    fd.append("allow_full_image", $("allowFull").checked ? "true" : "false");
    const btn = $("submitBtn");
    btn.disabled = true; $("processing").classList.add("show"); $("submitError").hidden = true; $("submitWarn").hidden = true;
    try {
      const data = await api(`/api/predict/${choice}`, {method: "POST", body: fd});
      if (data.warning) { $("submitWarn").textContent = data.warning; $("submitWarn").hidden = false; }
      const partial = data.errors && Object.keys(data.errors).length
        ? Object.entries(data.errors).map(([k, v]) => `${k}: ${v}`).join(" ") : "";
      if (partial) { $("submitWarn").textContent = (data.warning ? data.warning + " " : "") + "Some models were unavailable. " + partial; $("submitWarn").hidden = false; }
      const detail = {data, choice};
      if (redirect && !partial && !data.warning) {
        window.location = choice === "compare" ? "/comparison?ids=" + data.predictions.map(p => p.id).join(",")
                                               : "/prediction/" + data.prediction.id;
        return;
      }
      if (redirect) {   // show warnings briefly, then continue
        const target = choice === "compare" ? "/comparison?ids=" + data.predictions.map(p => p.id).join(",") : "/prediction/" + data.prediction.id;
        setTimeout(() => window.location = target, 2200); return;
      }
      document.dispatchEvent(new CustomEvent(choice === "compare" ? "fer:compare" : "fer:single", {detail}));
    } catch (e) {
      const box = $("submitError"); box.textContent = e.message; box.hidden = false;
    } finally { $("processing").classList.remove("show"); btn.disabled = !file; }
  });
})();
