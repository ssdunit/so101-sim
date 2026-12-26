const $ = (id) => document.getElementById(id);

// --- Detachable Glassy Navbar on Scroll ---
const navShell = $("nav-shell");
function updateNavDetach() {
  navShell.classList.toggle("detached", window.scrollY > 10);
}
window.addEventListener("scroll", updateNavDetach, { passive: true });
updateNavDetach();

// --- Dark / Light Mode ---
const themeBtn = $("btn-theme");
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("so101_theme", theme);
  themeBtn.textContent = theme === "dark" ? "☀" : "☾";
  themeBtn.title = theme === "dark" ? "Switch to light mode" : "Switch to dark mode";
}
applyTheme(document.documentElement.dataset.theme || "light");
themeBtn.onclick = () => {
  applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
};

// --- Hide / Show Front & Wrist Cams -> Move Controls Panel to Right of Leader Arm ---
let camsHidden = localStorage.getItem("so101_hide_cams") === "1";
function applyCamLayout() {
  const layout = $("layout");
  const camsCard = $("cams-card");
  const controlsCard = $("controls-card");
  const leftCol = $("left-col");
  const rightCol = $("right-col");
  const btn = $("btn-cams");

  layout.classList.toggle("cams-hidden", camsHidden);
  camsCard.classList.toggle("hidden", camsHidden);

  if (camsHidden) {
    rightCol.appendChild(controlsCard);
    btn.textContent = "Show Cams";
    btn.classList.add("on");
  } else {
    leftCol.appendChild(controlsCard);
    btn.textContent = "Hide Cams";
    btn.classList.remove("on");
  }
  localStorage.setItem("so101_hide_cams", camsHidden ? "1" : "0");
}
$("btn-cams").onclick = () => {
  camsHidden = !camsHidden;
  applyCamLayout();
  send({ type: "set_cams", visible: !camsHidden });
};
applyCamLayout();

// --- Stream Quality Toggle (HD 960x720 vs Fast 640x480) ---
let streamQuality = localStorage.getItem("so101_quality") === "fast" ? "fast" : "hd";
let qualityPendingUntil = 0;
function applyQualityUI() {
  const btn = $("btn-quality");
  const isHd = streamQuality === "hd";
  btn.textContent = isHd ? "HD" : "Fast";
  btn.classList.toggle("on", !isHd);
  btn.title = isHd ? "HD stream (960x720) — click for Fast mode" : "Fast stream (640x480) — click for HD mode";
}
$("btn-quality").onclick = () => {
  streamQuality = streamQuality === "hd" ? "fast" : "hd";
  qualityPendingUntil = performance.now() + 1000;
  localStorage.setItem("so101_quality", streamQuality);
  applyQualityUI();
  send({ type: "set_quality", mode: streamQuality });
};
applyQualityUI();

// --- WebSocket Connection ---
let ws = null;
let reconnectTimer = null;
let unloading = false;
let activeSlider = -1;
const sliderEls = [];
const valEls = [];

function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

function closeSocketCleanly() {
  unloading = true;
  clearTimeout(reconnectTimer);
  if (ws) {
    ws.onclose = null;
    try { ws.close(1000, "navigate"); } catch (_) {}
    ws = null;
  }
}

window.addEventListener("pagehide", closeSocketCleanly);
window.addEventListener("beforeunload", closeSocketCleanly);
$("link-editor").addEventListener("click", closeSocketCleanly);

function buildSliders(joints, lo, hi) {
  const wrap = $("sliders");
  wrap.innerHTML = "";
  sliderEls.length = 0;
  valEls.length = 0;
  joints.forEach((name, i) => {
    const row = document.createElement("div");
    row.className = "slider-row";
    row.innerHTML = `<div class="s-head"><span>${name.replaceAll("_", " ")}</span><span class="mono" id="v-${i}">0.0</span></div>
      <input type="range" min="${lo[i]}" max="${hi[i]}" step="0.1" value="0">`;
    const input = row.querySelector("input");
    input.addEventListener("pointerdown", () => { activeSlider = i; });
    input.addEventListener("pointerup", () => { activeSlider = -1; });
    input.addEventListener("pointercancel", () => { activeSlider = -1; });
    input.addEventListener("input", () => {
      const val = parseFloat(input.value);
      valEls[i].textContent = val.toFixed(1);
      send({ type: "set_joint", joint: i, value: val });
    });
    wrap.appendChild(row);
    sliderEls.push(input);
    valEls.push(row.querySelector(`#v-${i}`));
  });
}

const textDecoder = new TextDecoder();
const leaderCanvas = $("leader-canvas");
const leaderCtx = leaderCanvas.getContext("2d", { alpha: false });
const frontCanvas = $("cam-front");
const frontCtx = frontCanvas.getContext("2d", { alpha: false });
const wristCanvas = $("cam-wrist");
const wristCtx = wristCanvas.getContext("2d", { alpha: false });
const decoding = { leader: false, front: false, wrist: false };

function drawJpegBytes(key, canvas, ctx, bytes) {
  if (!bytes || !bytes.byteLength || decoding[key]) return;
  decoding[key] = true;
  const blob = new Blob([bytes], { type: "image/jpeg" });
  if (typeof createImageBitmap === "function") {
    createImageBitmap(blob).then((bmp) => {
      if (canvas.width !== bmp.width || canvas.height !== bmp.height) {
        canvas.width = bmp.width;
        canvas.height = bmp.height;
      }
      ctx.drawImage(bmp, 0, 0);
      bmp.close();
      decoding[key] = false;
    }).catch(() => { decoding[key] = false; });
  } else {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      if (canvas.width !== img.width || canvas.height !== img.height) {
        canvas.width = img.width;
        canvas.height = img.height;
      }
      ctx.drawImage(img, 0, 0);
      URL.revokeObjectURL(url);
      decoding[key] = false;
    };
    img.onerror = () => { URL.revokeObjectURL(url); decoding[key] = false; };
    img.src = url;
  }
}

function applyFrameMeta(m) {
  m.target.forEach((v, i) => {
    if (sliderEls[i] && activeSlider !== i) {
      sliderEls[i].value = v;
      valEls[i].textContent = v.toFixed(1);
    }
  });

  const rb = $("rec-badge");
  rb.style.display = m.recording ? "inline-block" : "none";
  if (m.recording) rb.textContent = m.review ? `STOPPED ${m.frames}` : `REC ${m.frames}`;
  $("btn-rec").textContent = m.review ? "Save OK" : !m.recording ? "Record" : m.labeling ? "Stop" : "Save";
  $("btn-miss").style.display = m.labeling && m.recording ? "" : "none";
  $("btn-rec").className = m.recording ? "rec" : "ink";

  $("box-badge").style.display = m.in_box ? "inline-block" : "none";

  const lt = $("link-tag");
  lt.textContent = m.active_link || "";
  lt.classList.toggle("show", Boolean(m.active_link));

  $("saved-msg").textContent = m.last_saved || "";

  $("btn-ready").textContent = m.sliding ? "Moving…" : "Ready";
  $("btn-ready").classList.toggle("active", Boolean(m.sliding));

  $("btn-dbg").textContent = m.debug_pads ? "Collision Pads: On" : "Collision Pads: Off";
  $("btn-dbg").classList.toggle("active", Boolean(m.debug_pads));
  if (typeof m.task === "string" && document.activeElement !== $("task-input") && $("task-input").value !== m.task) {
    $("task-input").value = m.task;
  }

  if (typeof m.hd_stream === "boolean") {
    const srvMode = m.hd_stream ? "hd" : "fast";
    if (srvMode === streamQuality) {
      qualityPendingUntil = 0;
    } else if (performance.now() > qualityPendingUntil) {
      streamQuality = srvMode;
      localStorage.setItem("so101_quality", streamQuality);
      applyQualityUI();
    }
  }
}

function connect() {
  if (unloading) return;
  clearTimeout(reconnectTimer);
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    $("conn-dot").className = "dot ok";
    qualityPendingUntil = performance.now() + 1000;
    send({ type: "set_quality", mode: streamQuality });
    send({ type: "set_cams", visible: !camsHidden });
  };
  ws.onclose = () => {
    $("conn-dot").className = "dot rec";
    if (!unloading) reconnectTimer = setTimeout(connect, 900);
  };
  ws.onmessage = (ev) => {
    if (typeof ev.data === "string") {
      const m = JSON.parse(ev.data);
      if (m.type === "init") {
        buildSliders(m.joints, m.lo, m.hi);
        if (m.task && document.activeElement !== $("task-input")) $("task-input").value = m.task;
      }
      return;
    }
    const buf = ev.data;
    const dv = new DataView(buf);
    const metaLen = dv.getUint32(0, true);
    const leaderLen = dv.getUint32(4, true);
    const frontLen = dv.getUint32(8, true);
    const wristLen = dv.getUint32(12, true);

    let off = 16;
    const meta = JSON.parse(textDecoder.decode(new Uint8Array(buf, off, metaLen)));
    off += metaLen;
    drawJpegBytes("leader", leaderCanvas, leaderCtx, new Uint8Array(buf, off, leaderLen));
    off += leaderLen;
    if (!camsHidden && frontLen > 0) {
      drawJpegBytes("front", frontCanvas, frontCtx, new Uint8Array(buf, off, frontLen));
    }
    off += frontLen;
    if (!camsHidden && wristLen > 0) {
      drawJpegBytes("wrist", wristCanvas, wristCtx, new Uint8Array(buf, off, wristLen));
    }
    applyFrameMeta(meta);
  };
}
connect();

window.addEventListener("pageshow", (e) => {
  if (e.persisted) { unloading = false; connect(); }
});

// --- Leader Viewport: Adaptive Touch Stabilization + S Pen / Mouse 1:1 Precision ---
const wrap = $("leader-wrap");
const pointers = new Map();
let pinchDist = null, pinchMid = null, wasPinching = false, lastMoveTs = 0;

// Capacitive finger pad stabilization (prevents arm shaking when holding still on phone/tablet)
let touchFilter = null; // { fx, fy, sx, sy, moving, lastT }

function normXY(clientX, clientY) {
  const r = wrap.getBoundingClientRect();
  return {
    nx: Math.max(0, Math.min(1, (clientX - r.left) / r.width)),
    ny: Math.max(0, Math.min(1, (clientY - r.top) / r.height)),
  };
}

function twoFingerMetrics() {
  const [a, b] = Array.from(pointers.values());
  return {
    dist: Math.hypot(a.x - b.x, a.y - b.y),
    mid: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 },
  };
}

wrap.addEventListener("contextmenu", (e) => e.preventDefault());

wrap.addEventListener("pointerdown", (e) => {
  if (e.target.closest(".vp-tools")) return;
  wrap.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, type: e.pointerType });
  if (pointers.size === 1) {
    wasPinching = false;
    const ptype = e.pointerType || "mouse";
    if (ptype === "touch") {
      touchFilter = {
        fx: e.clientX, fy: e.clientY,
        sx: e.clientX, sy: e.clientY,
        moving: false,
        lastT: performance.now(),
      };
    } else {
      touchFilter = null;
    }
    const { nx, ny } = normXY(e.clientX, e.clientY);
    send({
      type: "pointer_down", nx, ny,
      button: ptype === "touch" ? 0 : e.button,
      pointer_type: ptype,
    });
  } else if (pointers.size === 2) {
    wasPinching = true;
    touchFilter = null;
    send({ type: "pointer_up" });
    const m = twoFingerMetrics();
    pinchDist = m.dist;
    pinchMid = normXY(m.mid.x, m.mid.y);
  }
});

wrap.addEventListener("pointermove", (e) => {
  if (!pointers.has(e.pointerId)) return;
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, type: e.pointerType });
  const now = performance.now();
  if (now - lastMoveTs < 16) return;

  if (pointers.size === 2) {
    lastMoveTs = now;
    const m = twoFingerMetrics();
    const mid = normXY(m.mid.x, m.mid.y);
    if (pinchDist && m.dist > 10) {
      send({ type: "zoom", factor: pinchDist / m.dist });
      pinchDist = m.dist;
    }
    if (pinchMid) {
      const dnx = mid.nx - pinchMid.nx;
      const dny = mid.ny - pinchMid.ny;
      if (Math.abs(dnx) > 1e-4 || Math.abs(dny) > 1e-4) send({ type: "pan", dnx, dny });
      pinchMid = mid;
    }
    return;
  }

  if (pointers.size === 1 && !wasPinching) {
    const ptype = e.pointerType || "mouse";
    let cx = e.clientX, cy = e.clientY;

    if (ptype === "touch" && touchFilter) {
      const dt = Math.max(8, now - touchFilter.lastT);
      touchFilter.lastT = now;

      // Distance from last sent stable point in CSS pixels
      const rawDist = Math.hypot(cx - touchFilter.sx, cy - touchFilter.sy);

      // Hysteresis deadband: ignore finger-pad micro-wobble (< 6px to start, < 2.5px while moving)
      const threshold = touchFilter.moving ? 2.5 : 6.0;
      if (rawDist < threshold) {
        if (rawDist < 1.8) touchFilter.moving = false;
        return;
      }
      touchFilter.moving = true;

      // Speed-adaptive low-pass filter (smooth when slow, snappy when dragging fast)
      const speedPxPerMs = rawDist / dt;
      const alpha = Math.max(0.18, Math.min(0.68, 0.16 + speedPxPerMs * 0.45));
      touchFilter.fx += alpha * (cx - touchFilter.fx);
      touchFilter.fy += alpha * (cy - touchFilter.fy);

      if (Math.hypot(touchFilter.fx - touchFilter.sx, touchFilter.fy - touchFilter.sy) < 1.5) {
        return;
      }
      touchFilter.sx = touchFilter.fx;
      touchFilter.sy = touchFilter.fy;
      cx = touchFilter.fx;
      cy = touchFilter.fy;
    }

    lastMoveTs = now;
    const { nx, ny } = normXY(cx, cy);
    send({ type: "pointer_move", nx, ny, pointer_type: ptype });
  }
});

function endPointer(e) {
  pointers.delete(e.pointerId);
  if (pointers.size < 2) { pinchDist = null; pinchMid = null; }
  if (pointers.size === 0) {
    wasPinching = false;
    touchFilter = null;
    send({ type: "pointer_up" });
  }
}
wrap.addEventListener("pointerup", endPointer);
wrap.addEventListener("pointercancel", endPointer);
wrap.addEventListener("lostpointercapture", endPointer);

wrap.addEventListener("wheel", (e) => {
  e.preventDefault();
  const sign = e.deltaY < 0 ? 1 : -1;
  if (e.shiftKey) send({ type: "nudge_joint", joint: 3, delta: 5 * sign });
  else if (e.altKey) send({ type: "nudge_joint", joint: 4, delta: 5 * sign });
  else send({ type: "zoom", factor: e.deltaY > 0 ? 1.09 : 0.92 });
}, { passive: false });

// --- Buttons ---
$("btn-ready").onclick = () => send({ type: "slide_ready" });
$("btn-save-ready").onclick = () => send({ type: "save_ready" });
$("btn-focus").onclick = () => send({ type: "focus_cube" });
$("btn-zin").onclick = () => send({ type: "zoom", factor: 0.85 });
$("btn-zout").onclick = () => send({ type: "zoom", factor: 1.18 });
$("btn-reset-cam").onclick = () => send({ type: "reset_cam" });
$("btn-rec").onclick = () => send({ type: "record" });
$("btn-miss").onclick = () => send({ type: "record_miss" });
$("btn-discard").onclick = () => send({ type: "discard" });
$("btn-new").onclick = () => send({ type: "new_scene" });
$("btn-dbg").onclick = () => send({ type: "toggle_debug" });
$("btn-reset-env").onclick = () => send({ type: "reset_default_env" });

let taskTimer = null;
$("task-input").addEventListener("input", () => {
  clearTimeout(taskTimer);
  taskTimer = setTimeout(() => {
    send({ type: "set_task", task: $("task-input").value });
  }, 250);
});
$("task-input").addEventListener("change", () => {
  send({ type: "set_task", task: $("task-input").value });
});

function bindHold(el, joint, dir) {
  const start = (e) => { e.preventDefault(); send({ type: "hold_joint", joint, dir }); };
  const stop = () => send({ type: "hold_joint", joint, dir: 0 });
  el.addEventListener("pointerdown", start);
  el.addEventListener("pointerup", stop);
  el.addEventListener("pointerleave", stop);
  el.addEventListener("pointercancel", stop);
}
bindHold($("btn-close"), 5, -1);
bindHold($("btn-open"), 5, 1);

// --- Desktop Keyboard ---
const KEY_MAP = {
  a: [0, 1], d: [0, -1], w: [1, 1], s: [1, -1], i: [2, -1], k: [2, 1],
  j: [3, 1], l: [3, -1], u: [4, -1], o: [4, 1], n: [5, -1], m: [5, 1],
};
window.addEventListener("keydown", (e) => {
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
  if (e.repeat) return;
  const k = e.key.toLowerCase();
  if (KEY_MAP[k]) send({ type: "hold_joint", joint: KEY_MAP[k][0], dir: KEY_MAP[k][1] });
  else if (k === "h") send({ type: "slide_ready" });
  else if (k === "r" && !e.repeat) send({ type: "record" });
  else if (k === "f") send({ type: "record_miss" });
  else if (k === "x") send({ type: "discard" });
  else if (k === " ") { e.preventDefault(); send({ type: "new_scene" }); }
  else if (k === "g") send({ type: "toggle_debug" });
});
window.addEventListener("keyup", (e) => {
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
  const k = e.key.toLowerCase();
  if (KEY_MAP[k]) send({ type: "hold_joint", joint: KEY_MAP[k][0], dir: 0 });
});
