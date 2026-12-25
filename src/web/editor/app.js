const $ = (id) => document.getElementById(id);

// Theme toggle (synced with main web_ui)
const themeBtn = $("btn-theme");
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("so101_theme", theme);
  themeBtn.textContent = theme === "dark" ? "☀" : "☾";
}
applyTheme(document.documentElement.dataset.theme || "light");
themeBtn.onclick = () => {
  applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
};

let state = {
  library: [],
  library_installed: false,
  custom_meshes: [],
  config: [],
  default_config: [],
  embedded: false,
  selectedId: null,
  cam_mode: "orbit",
  azimuth: 132,
  elevation: -34,
  distance: 0.72,
  lookat: [0.20, 0.0, 0.04],
  camBasis: null,
};

let statusTimer = null;
function toast(msg) {
  $("status").textContent = msg;
  clearTimeout(statusTimer);
  if (msg) statusTimer = setTimeout(() => { $("status").textContent = ""; }, 2600);
}

function hexToRgba(hex) {
  const n = parseInt(hex.replace("#", ""), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255, 1.0];
}

function uniqueId(base) {
  const clean = base.toLowerCase().replace(/[^a-z0-9_]+/g, "_").replace(/^_+|_+$/g, "") || "obj";
  const taken = new Set(state.config.map(o => o.id));
  if (!taken.has(clean)) return clean;
  let k = 2;
  while (taken.has(`${clean}_${k}`)) k++;
  return `${clean}_${k}`;
}

function selected() {
  return state.config.find(o => o.id === state.selectedId) || null;
}

function projectToTable(nx, ny) {
  const c = state.camBasis;
  if (!c) return null;
  const [px, py, pz] = c.pos;
  const [fx, fy, fz] = c.forward;
  const [ux, uy, uz] = c.up;
  const rx = fy * uz - fz * uy;
  const ry = fz * ux - fx * uz;
  const rz = fx * uy - fy * ux;

  const t = Math.tan((c.fovy * Math.PI / 180) / 2);
  const u = (2 * nx - 1) * t * (4 / 3);
  const v = (1 - 2 * ny) * t;
  const dx = fx + u * rx + v * ux;
  const dy = fy + u * ry + v * uy;
  const dz = fz + u * rz + v * uz;
  if (Math.abs(dz) < 1e-4) return null;
  const s = (0.015 - pz) / dz;
  if (s <= 0) return null;
  const wx = Math.max(-0.02, Math.min(0.42, px + s * dx));
  const wy = Math.max(-0.34, Math.min(0.34, py + s * dy));
  return [Number(wx.toFixed(4)), Number(wy.toFixed(4))];
}

async function init() {
  const res = await fetch("/api/editor/state");
  Object.assign(state, await res.json());
  if (state.embedded) $("btn-back").style.display = "inline-flex";
  if (!state.library_installed) $("custom-drawer").open = true;
  $("e-task").value = state.task || state.default_task || "Pick up the red cube and place it in the green box";

  renderLibrary();
  renderMeshSelect();
  renderPlaced();
  renderSelectionBar();
  requestPreview(true);
}

function renderLibrary() {
  const list = $("lib-list");
  list.innerHTML = "";
  if (!state.library_installed || state.library.length === 0) {
    $("lib-notice").style.display = "block";
    $("lib-count").textContent = "";
    return;
  }
  $("lib-notice").style.display = "none";
  $("lib-count").textContent = state.library.length;

  state.library.forEach(item => {
    const btn = document.createElement("button");
    btn.className = "obj-row";
    btn.innerHTML = `<span class="swatch" style="background:${item.swatch}"></span>
      <span>${item.label}</span>
      <span class="obj-meta">+</span>`;
    btn.onclick = () => addLibraryObject(item);
    list.appendChild(btn);
  });
}

function renderMeshSelect() {
  const sel = $("c-mesh");
  sel.innerHTML = "";
  if (state.custom_meshes.length === 0) {
    const opt = document.createElement("option");
    opt.value = ""; opt.textContent = "Upload an .stl below";
    sel.appendChild(opt);
  } else {
    state.custom_meshes.forEach(m => {
      const opt = document.createElement("option");
      opt.value = m; opt.textContent = m;
      sel.appendChild(opt);
    });
  }
}

function renderPlaced() {
  const list = $("placed-list");
  list.innerHTML = "";
  $("placed-count").textContent = state.config.length;
  state.config.forEach(o => {
    const btn = document.createElement("button");
    btn.className = "obj-row" + (o.id === state.selectedId ? " selected" : "");
    btn.innerHTML = `<span class="swatch" style="background:${o.swatch}"></span>
      <span>${o.label}</span>
      <span class="obj-meta">${o.movable ? "" : "fixed"}</span>`;
    btn.onclick = () => {
      state.selectedId = (state.selectedId === o.id) ? null : o.id;
      renderPlaced();
      renderSelectionBar();
    };
    list.appendChild(btn);
  });
}

function renderSelectionBar() {
  const o = selected();
  const bar = $("sel-bar");
  if (!o) { bar.classList.remove("show"); return; }
  bar.classList.add("show");
  $("sel-dot").style.background = o.swatch || "#888";
  $("sel-label").textContent = o.label;
  $("act-move").textContent = o.movable ? "Movable" : "Fixed";
  $("act-jit").textContent = o.jitter > 0 ? `Jitter ${Math.round(o.jitter * 100)}cm` : "No jitter";
}

function addLibraryObject(tpl) {
  const spread = ((state.config.length % 5) - 2) * 0.03;
  const obj = {
    id: uniqueId(tpl.type),
    type: tpl.type,
    label: tpl.label,
    swatch: tpl.swatch || "#3d73a8",
    pos: [0.22, Number(spread.toFixed(3))],
    yaw: 0,
    scale: 1.0,
    movable: Boolean(tpl.movable),
    jitter: 0.0,
    role: tpl.role || "",
    footprint: [...(tpl.footprint || [0.03, 0.03])],
    parts: JSON.parse(JSON.stringify(tpl.parts)),
  };
  state.config.push(obj);
  state.selectedId = obj.id;
  renderPlaced();
  renderSelectionBar();
  requestPreview(true);
  toast(`Added ${obj.label}`);
}

$("c-shape").onchange = () => {
  $("mesh-row").style.display = $("c-shape").value === "mesh" ? "flex" : "none";
};

$("c-upload").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  toast("Uploading STL…");
  const res = await fetch("/api/editor/upload_mesh", { method: "POST", body: fd });
  if (!res.ok) { toast("Upload failed"); return; }
  const data = await res.json();
  state.custom_meshes = data.custom_meshes;
  renderMeshSelect();
  $("c-mesh").value = data.filename;
  toast(`Uploaded ${data.filename}`);
};

$("btn-add-custom").onclick = async () => {
  const shape = $("c-shape").value;
  const mesh_file = $("c-mesh").value;
  if (shape === "mesh" && !mesh_file) { toast("Choose an .stl file first"); return; }
  const res = await fetch("/api/editor/custom_parts", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      shape,
      w_cm: parseFloat($("c-w").value) || 3,
      d_cm: parseFloat($("c-d").value) || 3,
      h_cm: parseFloat($("c-h").value) || 3,
      mass_g: parseFloat($("c-mass").value) || 22,
      rgba: hexToRgba($("c-color").value),
      mesh_file,
    }),
  });
  const data = await res.json();
  const label = $("c-name").value.trim() || "Custom";
  const obj = {
    id: uniqueId(label),
    type: `custom_${shape}`,
    label,
    swatch: $("c-color").value,
    pos: [0.22, 0.0],
    yaw: 0,
    scale: 1.0,
    movable: $("c-movable").checked,
    jitter: 0.0,
    role: shape === "tray" ? "box" : "",
    footprint: data.footprint,
    parts: data.parts,
  };
  state.config.push(obj);
  state.selectedId = obj.id;
  renderPlaced();
  renderSelectionBar();
  requestPreview(true);
  toast(`Added ${obj.label}`);
};

function nudgeYaw(deg) {
  const o = selected();
  if (!o) return;
  o.yaw = ((o.yaw + deg + 180) % 360 + 360) % 360 - 180;
  requestPreview(true);
}
function nudgeScale(delta) {
  const o = selected();
  if (!o) return;
  o.scale = Number(Math.max(0.5, Math.min(2.0, o.scale + delta)).toFixed(2));
  requestPreview(true);
}

$("act-rot-l").onclick = () => nudgeYaw(15);
$("act-rot-r").onclick = () => nudgeYaw(-15);
$("act-sm").onclick = () => nudgeScale(-0.1);
$("act-lg").onclick = () => nudgeScale(0.1);
$("act-move").onclick = () => {
  const o = selected();
  if (!o) return;
  o.movable = !o.movable;
  renderPlaced(); renderSelectionBar(); requestPreview(true);
};
$("act-jit").onclick = () => {
  const o = selected();
  if (!o) return;
  const steps = [0.0, 0.02, 0.04, 0.06];
  const next = steps.find(s => s > o.jitter + 0.001) ?? 0.0;
  o.jitter = next;
  renderSelectionBar();
};
$("act-dup").onclick = () => {
  const o = selected();
  if (!o) return;
  const copy = JSON.parse(JSON.stringify(o));
  copy.id = uniqueId(o.type || o.id);
  copy.pos = [Math.min(0.40, o.pos[0] + 0.035), Math.min(0.30, o.pos[1] + 0.035)];
  state.config.push(copy);
  state.selectedId = copy.id;
  renderPlaced(); renderSelectionBar(); requestPreview(true);
};
$("act-del").onclick = () => {
  if (!state.selectedId) return;
  state.config = state.config.filter(o => o.id !== state.selectedId);
  state.selectedId = null;
  renderPlaced(); renderSelectionBar(); requestPreview(true);
};

window.addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
  const k = e.key.toLowerCase();
  if (k === "q") nudgeYaw(15);
  else if (k === "e") nudgeYaw(-15);
  else if (k === "delete" || k === "backspace") $("act-del").click();
  else if (k === "escape") { state.selectedId = null; renderPlaced(); renderSelectionBar(); }
});

let previewBusy = false, previewQueued = false;

function requestPreview() {
  if (previewBusy) { previewQueued = true; return; }
  sendPreview();
}

async function sendPreview() {
  previewBusy = true;
  previewQueued = false;
  try {
    const res = await fetch("/api/editor/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        config: state.config,
        cam_mode: state.cam_mode,
        azimuth: state.azimuth,
        elevation: state.elevation,
        distance: state.distance,
        lookat: state.lookat,
      }),
    });
    if (res.ok) {
      const data = await res.json();
      $("preview-img").src = "data:image/jpeg;base64," + data.image;
      if (data.cam) state.camBasis = data.cam;
    }
  } finally {
    previewBusy = false;
    if (previewQueued) sendPreview();
  }
}

document.querySelectorAll(".cam-bar button").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll(".cam-bar button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.cam_mode = btn.dataset.cam;
    requestPreview();
  };
});

const viewport = $("viewport");
const imgEl = $("preview-img");
let drag = null;

function normInImage(clientX, clientY) {
  const r = imgEl.getBoundingClientRect();
  if (!r.width || !r.height) return null;
  return {
    nx: Math.max(0, Math.min(1, (clientX - r.left) / r.width)),
    ny: Math.max(0, Math.min(1, (clientY - r.top) / r.height)),
  };
}

viewport.addEventListener("pointerdown", async (e) => {
  const pt = normInImage(e.clientX, e.clientY);
  if (!pt) return;
  viewport.setPointerCapture(e.pointerId);
  viewport.classList.add("dragging");

  const res = await fetch("/api/editor/raycast", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      config: state.config, nx: pt.nx, ny: pt.ny,
      cam_mode: state.cam_mode, azimuth: state.azimuth,
      elevation: state.elevation, distance: state.distance, lookat: state.lookat,
    }),
  });
  const data = await res.json();
  if (data.cam) state.camBasis = data.cam;

  if (data.hit_id) {
    const obj = state.config.find(o => o.id === data.hit_id);
    if (obj) {
      state.selectedId = obj.id;
      const offset = data.xy ? [obj.pos[0] - data.xy[0], obj.pos[1] - data.xy[1]] : [0, 0];
      drag = { mode: "obj", obj, offset };
      renderPlaced(); renderSelectionBar();
      return;
    }
  }

  if (state.selectedId) {
    state.selectedId = null;
    renderPlaced(); renderSelectionBar();
  }
  if (state.cam_mode === "orbit") {
    drag = { mode: "orbit", lastX: e.clientX, lastY: e.clientY };
  }
});

viewport.addEventListener("pointermove", (e) => {
  if (!drag) return;
  if (drag.mode === "orbit") {
    state.azimuth -= (e.clientX - drag.lastX) * 0.42;
    state.elevation = Math.max(-88, Math.min(-8, state.elevation - (e.clientY - drag.lastY) * 0.42));
    drag.lastX = e.clientX; drag.lastY = e.clientY;
    requestPreview();
    return;
  }
  if (drag.mode === "obj") {
    const pt = normInImage(e.clientX, e.clientY);
    if (!pt) return;
    const xy = projectToTable(pt.nx, pt.ny);
    if (xy) {
      drag.obj.pos = [
        Number(Math.max(-0.02, Math.min(0.42, xy[0] + drag.offset[0])).toFixed(4)),
        Number(Math.max(-0.34, Math.min(0.34, xy[1] + drag.offset[1])).toFixed(4)),
      ];
      requestPreview();
    }
  }
});

function endDrag() {
  if (drag) {
    drag = null;
    viewport.classList.remove("dragging");
    requestPreview();
  }
}
viewport.addEventListener("pointerup", endDrag);
viewport.addEventListener("pointercancel", endDrag);

viewport.addEventListener("wheel", (e) => {
  if (state.cam_mode !== "orbit") return;
  e.preventDefault();
  if (e.shiftKey && state.selectedId) {
    nudgeYaw(e.deltaY > 0 ? -10 : 10);
  } else {
    state.distance = Math.max(0.25, Math.min(1.5, state.distance * (e.deltaY > 0 ? 1.07 : 0.93)));
    requestPreview();
  }
}, { passive: false });

$("btn-reset").onclick = () => {
  state.config = JSON.parse(JSON.stringify(state.default_config));
  state.selectedId = null;
  $("e-task").value = state.default_task || "Pick up the red cube and place it in the green box";
  renderPlaced(); renderSelectionBar(); requestPreview();
  toast("Reset to default (cube + box)");
};

$("btn-export").onclick = async () => {
  toast("Exporting…");
  const res = await fetch("/api/export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ config: state.config, task: $("e-task").value }),
  });
  if (!res.ok) { toast("Export failed"); return; }
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = "so101_scene.zip"; a.click();
  URL.revokeObjectURL(url);
  toast("Downloaded so101_scene.zip");
};

$("btn-done").onclick = async () => {
  toast("Saving…");
  const res = await fetch("/api/editor/apply", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ config: state.config, task: $("e-task").value }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    toast(err.detail || "Could not save");
    return;
  }
  const data = await res.json();
  if (data.embedded) window.location.href = "/";
  else toast("Saved scene_config.json");
};

init();
