"use strict";
// Commentary Studio front end: no build step, no dependencies.

const $ = (id) => document.getElementById(id);
const video = $("video");
const overlay = $("overlay");
const stage = $("stage");

const FIELDS = {
  score: { label: "Score", hint: "the digits only, e.g. 7/138", color: "#f7d046", required: true },
  overs: { label: "Overs", hint: "e.g. OVERS 18.1", color: "#5aa9e6", required: true },
  batters: { label: "Batters", hint: "optional, striker marked *", color: "#3fb37f" },
  bowler: { label: "Bowler", hint: "optional", color: "#ff8a5b" },
};
const OUTCOME_LABEL = { dot: "dot", wicket: "wicket", wide: "wide", "no-ball": "no-ball" };
const KEYS = { "0": "dot", ".": "dot", "1": "1", "2": "2", "3": "3", "4": "4", "6": "6", w: "wicket", d: "wide", n: "no-ball" };

const S = {
  tab: "upload",
  presets: {},
  preset: "custom",
  regions: {},
  drawing: null, // field name while drawing a box
  drag: null, // {x0, y0, x1, y1} normalised while dragging
  job: null,
  jobTimer: null,
  exportTimer: null,
  uploadSrc: null,
  feed: new Map(), // ball id -> {li, ball, line}
  measured: new Map(), // live: delivery id -> line/length/speed from cricket-vision
  linelength: false, // the server measures line and length: send ~25 frames a second
  live: null, // {ws, kind, stream, timer, canvas, busy}
  pip: null,
  captionTimer: null,
};

// ---------- small helpers

function setText(id, text) { $(id).textContent = text; }
function fmtS(sec) { return sec == null ? "–" : `${sec.toFixed(1)} s`; }
function show(el, on = true) { (typeof el === "string" ? $(el) : el).classList.toggle("hidden", !on); }
function bar(id, frac) { show(id, frac != null); if (frac != null) $(id).firstElementChild.style.width = `${Math.round(frac * 100)}%`; }
async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = `${r.status}`;
    try { msg = (await r.json()).detail || msg; } catch (_) { /* not JSON */ }
    throw new Error(msg);
  }
  return r.json();
}
function setupPayload(extra = {}) {
  return {
    regions: S.regions,
    fmt: $("fmt").value,
    batting_team: $("batTeam").value.trim(),
    bowling_team: $("bowlTeam").value.trim(),
    writer: $("writer").value,
    pronoun: $("pronoun").value,
    ...extra,
  };
}
function save() {
  localStorage.setItem("studio.setup", JSON.stringify({
    preset: S.preset, regions: S.regions, fmt: $("fmt").value, bat: $("batTeam").value, bowl: $("bowlTeam").value,
    writer: $("writer").value, pronoun: $("pronoun").value,
  }));
}
function load() {
  try {
    const s = JSON.parse(localStorage.getItem("studio.setup") || "{}");
    if (s.regions) S.regions = s.regions;
    if (s.preset) S.preset = s.preset;
    if (s.fmt) $("fmt").value = s.fmt;
    if (s.bat) $("batTeam").value = s.bat;
    if (s.bowl) $("bowlTeam").value = s.bowl;
    if (s.writer) $("writer").value = s.writer;
    if (s.pronoun) $("pronoun").value = s.pronoun;
  } catch (_) { /* first visit */ }
}

// ---------- health

function writerNote() {
  const match = $("writer").value === "match";
  setText("writerNote", !match ? "The model writes each ball from the scoreboard alone. It needs the commentary API."
    : S.tab === "live" ? "Live lines use the score and the earlier balls. Length, shot and side need an uploaded clip."
    : S.videoOn ? "Lines come from the score first. Length, shot and side are added when the video has been watched."
    : "Lines use the score and the earlier balls. For length, shot and side, start the video helper: scripts\\video_evidence.py");
}

async function health() {
  const el = $("health");
  try {
    const h = await api("/api/health");
    S.videoOn = (h.video_evidence || {}).status === "on";
    writerNote();
    const a = h.api || {};
    const v = (h.vision || {}).status;
    const vf = (h.vision || {}).fields || [];
    const seeing = v === "ok" ? (vf.length ? ` · vision feeds ${vf.join(", ")}` : " · vision on (shown only)")
      : v === "off" || !v ? "" : " · vision server not reachable";
    const ll = h.linelength || {};
    S.linelength = ll.status === "on";
    // a feed started before this answer came (a slow API makes it take seconds) runs at the wrong rate:
    // at 4 frames a second every ball's line and length is skipped
    const T = S.live && S.live.timer;
    if (T && T.every && T.ms !== frameEvery()) T.every(frameEvery());
    const measuring = ll.status === "on" ? " · line & length on (shown only)" : ll.status === "error" ? " · line & length failed to start" : "";
    if ($("writer").value === "match") {
      el.className = "health ok";
      el.textContent = `Match writer ready · video detail ${S.videoOn ? "on" : "off"}${measuring}`;
      el.title = S.videoOn ? "" : "Start scripts/video_evidence.py to add length, shot and side to uploaded clips";
    } else if (a.status === "ok") {
      el.className = "health ok";
      el.textContent = `Model ready: ${a.model}${seeing}${measuring}`;
      el.title = ll.error || "";
    } else if (a.status === "degraded") {
      el.className = "health bad";
      el.textContent = `API up, model not reachable (${a.model})`;
    } else {
      el.className = "health bad";
      el.textContent = "Commentary API not reachable. Start it: docker compose up -d";
    }
  } catch (e) {
    el.className = "health bad";
    el.textContent = "Studio server not reachable";
  }
}

// ---------- tabs

function switchTab(tab) {
  if (tab === S.tab) return;
  if (S.tab === "live") stopLive();
  S.tab = tab;
  document.querySelectorAll(".tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tab);
    b.setAttribute("aria-selected", b.dataset.tab === tab);
  });
  document.querySelectorAll("[data-pane]").forEach((p) => show(p, p.dataset.pane === tab));
  writerNote();
  clearFeed();
  hideCaption();
  if (tab === "upload") {
    video.srcObject = null;
    if (S.uploadSrc) {
      video.src = S.uploadSrc;
      video.controls = true;
      show("stageEmpty", false);
      if (S.job) renderJob(S.job);
    } else {
      video.removeAttribute("src");
      video.load();
      emptyStage("Choose a clip to start", "MP4, MOV, MKV or WebM. It stays on this computer.");
    }
  } else {
    video.pause();
    video.removeAttribute("src");
    video.load();
    video.controls = false;
    emptyStage("Share a screen, window or tab", "Or play a video file as if it were live. You can also call balls with the buttons below.");
  }
  drawOverlay();
}

function emptyStage(title, hint) {
  setText("emptyTitle", title);
  setText("emptyHint", hint);
  show("stageEmpty", true);
}

// ---------- scoreboard boxes

function contentRect() {
  const W = stage.clientWidth, H = stage.clientHeight;
  const vw = video.videoWidth || 16, vh = video.videoHeight || 9;
  const s = Math.min(W / vw, H / vh);
  const w = vw * s, h = vh * s;
  return { x: (W - w) / 2, y: (H - h) / 2, w, h };
}

function drawOverlay() {
  const dpr = window.devicePixelRatio || 1;
  overlay.width = Math.round(stage.clientWidth * dpr);
  overlay.height = Math.round(stage.clientHeight * dpr);
  const g = overlay.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, stage.clientWidth, stage.clientHeight);
  if (!video.videoWidth) return;
  // boxes show while setting up (paused, drawing); they'd only get in the way of watching
  if (!video.paused && !S.drawing && !(S.live && S.live.kind === "screen")) return;
  const r = contentRect();
  const box = (b, color, label, dashed) => {
    const [x, y, w, h] = b;
    g.strokeStyle = color;
    g.lineWidth = 2;
    g.setLineDash(dashed ? [6, 4] : []);
    g.strokeRect(r.x + x * r.w, r.y + y * r.h, w * r.w, h * r.h);
    if (label) {
      g.font = "600 11px system-ui, sans-serif";
      const tw = g.measureText(label).width + 8;
      const ly = Math.max(0, r.y + y * r.h - 16);
      g.fillStyle = color;
      g.fillRect(r.x + x * r.w, ly, tw, 15);
      g.fillStyle = "#111";
      g.fillText(label, r.x + x * r.w + 4, ly + 11);
    }
  };
  for (const [f, b] of Object.entries(S.regions)) if (b && FIELDS[f] && f !== S.drawing) box(b, FIELDS[f].color, FIELDS[f].label);
  if (S.drag) {
    const { x0, y0, x1, y1 } = S.drag;
    box([Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0)], FIELDS[S.drawing].color, FIELDS[S.drawing].label, true);
  }
}

function toNorm(ev) {
  const r = contentRect();
  const b = overlay.getBoundingClientRect();
  const x = (ev.clientX - b.left - r.x) / r.w, y = (ev.clientY - b.top - r.y) / r.h;
  return [Math.min(1, Math.max(0, x)), Math.min(1, Math.max(0, y))];
}

function startDrawing(field) {
  if (!video.videoWidth) {
    alert(S.tab === "upload" ? "Choose a clip first, then pause on a frame that shows the scoreboard." : "Start a source first (share a screen or play a file).");
    return;
  }
  video.pause();
  S.drawing = field;
  stage.classList.add("drawing");
  setText("drawHint", `Drag a box around the ${FIELDS[field].label.toLowerCase()} (${FIELDS[field].hint}). Esc to cancel.`);
  show("drawHint", true);
  renderFields();
  drawOverlay();
}

function stopDrawing() {
  S.drawing = null;
  S.drag = null;
  stage.classList.remove("drawing");
  show("drawHint", false);
  renderFields();
  drawOverlay();
}

overlay.addEventListener("pointerdown", (ev) => {
  if (!S.drawing) return;
  const [x, y] = toNorm(ev);
  S.drag = { x0: x, y0: y, x1: x, y1: y };
  overlay.setPointerCapture(ev.pointerId);
});
overlay.addEventListener("pointermove", (ev) => {
  if (!S.drag) return;
  [S.drag.x1, S.drag.y1] = toNorm(ev);
  drawOverlay();
});
overlay.addEventListener("pointerup", () => {
  if (!S.drag) return;
  const { x0, y0, x1, y1 } = S.drag;
  const b = [Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0)].map((v) => +v.toFixed(4));
  if (b[2] > 0.008 && b[3] > 0.008) {
    S.regions[S.drawing] = b;
    S.preset = "custom";
    $("preset").value = "custom";
    save();
    pushSetup();
  }
  stopDrawing();
});
window.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape" && S.drawing) stopDrawing();
});

function renderFields() {
  const wrap = $("fields");
  wrap.innerHTML = "";
  for (const [f, m] of Object.entries(FIELDS)) {
    const row = document.createElement("div");
    row.className = "field" + (S.drawing === f ? " drawing" : "");
    const marked = !!S.regions[f];
    row.innerHTML = `<span class="sw" style="background:${m.color}"></span>
      <span class="name">${m.label} <small>${m.required ? "" : "(optional) "}${m.hint}</small></span>
      <button class="btn small" data-draw="${f}">${marked ? "Redraw" : "Draw"}</button>
      <button class="btn small" data-clear="${f}" ${marked ? "" : "disabled"} title="Remove this box">✕</button>`;
    wrap.appendChild(row);
  }
  wrap.querySelectorAll("[data-draw]").forEach((b) => b.addEventListener("click", () => startDrawing(b.dataset.draw)));
  wrap.querySelectorAll("[data-clear]").forEach((b) => b.addEventListener("click", () => {
    delete S.regions[b.dataset.clear];
    S.preset = "custom";
    $("preset").value = "custom";
    save();
    renderFields();
    drawOverlay();
    pushSetup();
  }));
}

async function loadPresets() {
  try { S.presets = await api("/api/presets"); } catch (_) { S.presets = {}; }
  const sel = $("preset");
  sel.innerHTML = "";
  for (const [k, p] of Object.entries(S.presets)) sel.add(new Option(p.label, k));
  sel.add(new Option("Custom (boxes you drew)", "custom"));
  if (!Object.keys(S.regions).length && S.preset === "custom" && S.presets["channel9-2017"]) applyPreset("channel9-2017");
  sel.value = S.preset in S.presets || S.preset === "custom" ? S.preset : "custom";
  sel.onchange = () => { if (sel.value !== "custom") applyPreset(sel.value); else { S.preset = "custom"; save(); } };
}

function applyPreset(key) {
  const p = S.presets[key];
  if (!p) return;
  S.preset = key;
  S.regions = JSON.parse(JSON.stringify(p.regions));
  $("fmt").value = p.fmt || "auto";
  $("preset").value = key;
  save();
  renderFields();
  drawOverlay();
  pushSetup();
}

// ---------- finding the scoreboard of an uploaded clip

async function findLayout() {
  const job = S.job;
  if (!job || S.finding) return;
  S.finding = job.id;
  const before = JSON.stringify(S.regions);
  $("generate").disabled = true;
  $("findLayout").disabled = true;
  show("layoutInfo", true);
  setText("layoutInfo", "Looking for the scoreboard…");
  let r = null, problem = "";
  try { r = await api(`/api/uploads/${job.id}/layout`, { method: "POST" }); } catch (e) { problem = e.message; }
  S.finding = null;
  if (!S.job || S.job.id !== job.id) { if (S.job) findLayout(); return; } // another clip was opened meanwhile
  $("generate").disabled = false;
  $("findLayout").disabled = false;
  if (S.drawing || JSON.stringify(S.regions) !== before) { show("layoutInfo", false); return; } // boxes drawn by hand meanwhile stay
  const f = r && r.found;
  if (!f) {
    setText("layoutInfo", problem ? `Could not look for the scoreboard: ${problem}`
      : "No scoreboard found by itself. Pause where it shows, then pick a layout or draw a box around the score and one around the overs.");
    return;
  }
  await loadPresets();
  S.preset = f.key && S.presets[f.key] ? f.key : "custom";
  S.regions = JSON.parse(JSON.stringify(f.regions));
  $("fmt").value = f.fmt;
  $("preset").value = S.preset;
  save();
  renderFields();
  const names = f.regions.batters && f.regions.bowler ? "" : f.regions.batters ? " No box for the bowler’s name was found; draw one if you want it in the lines."
    : f.regions.bowler ? " No box for the batters’ names was found; draw one if you want them in the lines."
    : " No boxes for the players’ names were found; draw them if you want names in the lines.";
  setText("layoutInfo", `Scoreboard found: ${f.says.runs}/${f.says.wickets} after ${f.says.overs} overs at ${clock(f.at)}. ${f.key ? `Layout: ${f.label}.` : "This is a new one."}${names}`);
  if (f.at != null && video.paused) video.currentTime = f.at;
  drawOverlay();
}
const clock = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;

// ---------- reading a frame

function grabFrame(maxW = 1920) {
  if (!video.videoWidth) return null;
  const w = Math.min(maxW, video.videoWidth);
  const h = Math.round((video.videoHeight * w) / video.videoWidth);
  const c = S.grabCanvas || (S.grabCanvas = document.createElement("canvas"));
  c.width = w;
  c.height = h;
  c.getContext("2d").drawImage(video, 0, 0, w, h);
  return c;
}
const toJpeg = (canvas, q = 0.88) => new Promise((res) => canvas.toBlob(res, "image/jpeg", q));

async function testRead() {
  const c = grabFrame();
  if (!c) { setText("readOut", "No frame to read yet."); return; }
  if (!S.regions.score || !S.regions.overs) { setText("readOut", "Mark the score and overs boxes first (or pick a layout)."); return; }
  const fd = new FormData();
  fd.append("image", await toJpeg(c), "frame.jpg");
  fd.append("setup", JSON.stringify(setupPayload()));
  setText("readOut", "Reading…");
  try {
    const r = await api("/api/read", { method: "POST", body: fd });
    const d = r.reading;
    const parts = [
      `Score <b>${d.runs != null ? `${d.runs}/${d.wickets}` : "not read"}</b>`,
      `Overs <b>${d.overs ?? "not read"}</b>`,
    ];
    if (S.regions.batters) parts.push(`On strike <b>${d.striker ?? "–"}</b>`);
    if (S.regions.bowler) parts.push(`Bowler <b>${d.bowler ?? "–"}</b>`);
    if (d.speed) parts.push(`Speed <b>${d.speed} km/h</b>`);
    const raw = Object.entries(d.raw).map(([k, v]) => `${k}: “${v}”`).join(" · ");
    $("readOut").innerHTML = `${parts.join(" · ")}<br><span class="muted">OCR ${r.ocr_ms} ms. Raw text: ${escapeHtml(raw)}</span>`;
  } catch (e) {
    setText("readOut", `Could not read: ${e.message}`);
  }
}
function escapeHtml(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

// ---------- feed

function clearFeed() {
  S.feed.clear();
  S.measured.clear();
  $("feed").innerHTML = "";
  show("feedEmpty", true);
  setText("feedStats", "");
  mirrorPip();
}

function measuredTag(m) {
  const parts = [m.line, m.length].filter(Boolean);
  const why = m.ok ? (m.reason || "") : (m.error || "");
  if (parts.length) {
    const title = `Measured from the video by cricket-vision (confidence ${m.confidence}${m.end ? `, ${m.end}` : ""}; ${fmtS((m.ms || 0) / 1000)}). Shown only: not given to the commentary model.${why && why !== "ok" ? ` Note: ${why}` : ""}`;
    return `<span class="tag measured" title="${escapeHtml(title)}">${escapeHtml(parts.join(" · "))}</span>`;
  }
  return `<span class="tag measured none" title="${escapeHtml(`cricket-vision gave no answer for this ball: ${why}`)}">no line/length</span>`;
}

function chipClass(outcome) { return outcome ? `o${outcome}` : ""; }

function upsertItem(id, ball, line, { prepend = false } = {}) {
  let rec = S.feed.get(id);
  if (!rec) {
    const li = $("feedItem").content.firstElementChild.cloneNode(true);
    rec = { li, ball: null, line: null };
    S.feed.set(id, rec);
    const feed = $("feed");
    if (prepend) feed.prepend(li); else feed.appendChild(li);
    li.addEventListener("click", () => {
      if (S.tab === "upload" && rec.ball) { video.currentTime = Math.max(0, (rec.ball.t_change ?? rec.ball.t) - 3); video.play(); }
    });
  }
  if (ball) rec.ball = ball;
  if (line !== undefined) rec.line = line;
  const b = rec.ball || {}, ln = rec.line;
  const li = rec.li;
  li.querySelector(".over").textContent = b.over || "";
  const chip = li.querySelector(".chip");
  chip.textContent = OUTCOME_LABEL[b.outcome] || b.outcome || "";
  chip.className = `chip ${chipClass(b.outcome)}`;
  const tags = [];
  if (b.kind === "correction" || (ln && ln.kind === "correction")) tags.push(`<span class="tag warn" title="The scoreboard changed again after this ball was first sent">updated</span>`);
  if (b.inferred) tags.push(`<span class="tag warn" title="Outcome guessed: the scoreboard can't tell a wide from a no-ball, or the over count was hidden">guessed</span>`);
  if (b.boundary === false) tags.push(`<span class="tag" title="Runs came in pieces: e.g. run 2 plus 4 overthrows">not a boundary</span>`);
  if (b.source === "button") tags.push(`<span class="tag">called</span>`);
  // vision: what the line used (solid tag), else what the model saw but the line didn't use (dashed)
  const used = ln && ln.vision;
  const seen = used || (ln && ln.seen) || rec.vision;
  if (seen && (seen.shot || seen.wicket_type || seen.length)) {
    const len = seen.length === "good" ? "good length" : seen.length;
    const what = escapeHtml([len, seen.shot, seen.wicket_type].filter(Boolean).join(" · "));
    if (used) tags.push(`<span class="tag seen" title="Read from the video by the vision model, then given to the commentary model">seen: ${what}</span>`);
    else if (seen.late) tags.push(`<span class="tag seen late" title="Read from the video by the vision model after this line had gone, so the line doesn't use it">seen late: ${what}</span>`);
    else tags.push(`<span class="tag seen late" title="Read from the video by the vision model. Shown only: the studio's VISION_FIELDS setting keeps it out of the line">seen, not used: ${what}</span>`);
  }
  // line and length measured by cricket-vision: shown only, never given to the commentary model
  const meas = rec.measured || (b.delivery_id != null && S.measured.get(b.delivery_id)) || b.measured;
  if (meas) tags.push(measuredTag(meas));
  // match writer: what the video and sound models saw. Solid: at least 90% sure. The line says all of it plainly, but may leave some out
  const facts = ln && ln.facts;
  if (facts) {
    const name = {
      "not full": "length ball or shorter", "full or good": "good length or fuller", "on a length": "about a length", midon: "mid-on", midoff: "mid-off", third: "third man", square: "square leg", fine: "fine leg", "off side front": "off side", quiet: "defended or pushed", "straight bat": "drive, push or defence", "drive to the off side": "drive, off side",
      "front off": "off side, in front of square", "front leg": "leg side, in front of square", "behind off": "off side, behind square", "behind leg": "leg side, behind square",
      attack: "attacking", place: "working it for runs", defend: "defending", yes: "in control", no: "not as meant", body: "hit the body", timed: "well timed",
    };
    const said = (k, v) => (k === "shot" && v === "defend" ? "defend" : k === "shot" && v === "leave" ? "leave" : name[v] || v);
    for (const k of ["length", "line", "shot", "name2", "area", "place2", "intent", "touch", "asmeant"]) {
      if (k === "intent" && facts.shot && ["defend", "leave"].includes(facts.shot.value)) continue;
      if (facts[k]) tags.push(`<span class="tag seen${facts[k].sure ? " sure" : " late"}" title="Seen in the video: ${facts[k].sure ? "right at least 90% of the time" : "the best guess, less sure than the solid ones"}">${escapeHtml(said(k, facts[k].value))}${facts[k].metres != null ? ` · ${facts[k].metres} m` : ""}</span>`);
    }
  }
  if (ln && ln.rephrased) tags.push(`<span class="tag" title="Too close to a recent line, so the model was asked again with more variety">rephrased</span>`);
  if (ln && ln.guardrail === "retry") tags.push(`<span class="tag" title="The first draft failed the fact check; this is the regenerated line">regenerated</span>`);
  if (ln && (ln.guardrail === "fallback" || ln.guardrail === "backend_error")) tags.push(`<span class="tag warn" title="The model's lines failed the fact check twice (or the model was unreachable): a safe template line is shown">template</span>`);
  li.querySelector(".tags").innerHTML = tags.join("");
  const text = li.querySelector(".text");
  li.classList.toggle("pending", !ln);
  if (!ln) {
    text.textContent = $("writer").value === "match" && S.tab === "upload" ? "Line to come…" : "Writing the line…";
    text.className = "text";
  } else if (ln.text) {
    text.textContent = ln.text;
    text.className = "text";
  } else {
    text.textContent = `No line: ${ln.error || "the commentary API failed"}`;
    text.className = "text err";
  }
  li.querySelector(".lat").textContent = ln ? latencyLabel(b, ln) : "";
  show("feedEmpty", S.feed.size === 0);
  mirrorPip();
  return rec;
}

function latencyLabel(b, ln) {
  if (ln.model === "match-writer") return ln.clientDelay == null ? "" : `${fmtS(ln.clientDelay)} ${b.source === "button" ? "after your call" : "after the scoreboard changed"}`;
  if (ln.clientDelay != null) {
    const what = b.source === "button" ? "after your call" : "after the scoreboard changed";
    return `${fmtS(ln.clientDelay)} ${what} · model ${fmtS(ln.latency_ms / 1000)}`;
  }
  return ln.latency_ms != null ? `model ${fmtS(ln.latency_ms / 1000)}` : "";
}

function showCaption(over, text, seconds = 8) {
  const el = $("caption");
  el.innerHTML = `${over ? `<span class="cap-over">${escapeHtml(over)}</span>` : ""}${escapeHtml(text)}`;
  show(el, true);
  clearTimeout(S.captionTimer);
  if (seconds) S.captionTimer = setTimeout(hideCaption, seconds * 1000);
}
function hideCaption() { show("caption", false); }

// ---------- pop-out commentary (Document Picture-in-Picture, or a small window)

async function popout() {
  if (S.pip && !S.pip.closed) { S.pip.focus?.(); return; }
  let win = null;
  if ("documentPictureInPicture" in window) {
    try { win = await window.documentPictureInPicture.requestWindow({ width: 460, height: 380 }); } catch (_) { win = null; }
  }
  if (!win) win = window.open("", "commentary", "width=460,height=420");
  if (!win) { alert("The browser blocked the pop-out window."); return; }
  const d = win.document;
  d.title = "Commentary";
  const link = d.createElement("link");
  link.rel = "stylesheet";
  link.href = new URL("/static/studio.css", location.href).href;
  d.head.appendChild(link);
  d.body.className = "pip";
  d.body.innerHTML = `<h2>Commentary</h2><ol class="feed" id="pipFeed"></ol>`;
  S.pip = win;
  win.addEventListener("pagehide", () => { S.pip = null; });
  mirrorPip();
}
function mirrorPip() {
  if (!S.pip || S.pip.closed) return;
  const f = S.pip.document.getElementById("pipFeed");
  if (f) f.innerHTML = $("feed").innerHTML;
}

// ---------- upload a clip

function uploadFile(file) {
  if (!file) return;
  stopJobTimers();
  S.job = null;
  clearFeed();
  hideCaption();
  show("downloads", false);
  $("generate").disabled = true;
  setText("jobInfo", "");
  bar("jobBar", null);
  setText("uploadInfo", `Uploading ${file.name}…`);
  const fd = new FormData();
  fd.append("file", file);
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/uploads");
  xhr.upload.onprogress = (e) => { if (e.lengthComputable) bar("uploadBar", e.loaded / e.total); };
  xhr.onload = () => {
    bar("uploadBar", null);
    let d = null;
    try { d = JSON.parse(xhr.responseText); } catch (_) { /* below */ }
    if (xhr.status !== 200 || !d) { setText("uploadInfo", `Upload failed: ${(d && d.detail) || xhr.status}`); return; }
    openJob(d);
  };
  xhr.onerror = () => { bar("uploadBar", null); setText("uploadInfo", "Upload failed (network)."); };
  xhr.send(fd);
}

function openJob(d) {
  S.job = d;
  S.uploadSrc = `/api/uploads/${d.id}/video`;
  history.replaceState(null, "", `?upload=${d.id}`); // a reload keeps the clip
  video.srcObject = null;
  video.src = S.uploadSrc;
  video.muted = false;
  video.controls = true;
  show("stageEmpty", false);
  const m = d.meta;
  setText("uploadInfo", `${d.name} · ${m.duration ? `${Math.round(m.duration)} s` : "?"} · ${m.width}×${m.height}.`);
  $("generate").disabled = false;
  $("findLayout").disabled = false;
  show("layoutInfo", false);
  if (d.state !== "uploaded") renderJob(d);
  else findLayout();
  if (d.state === "processing" || evidencePending(d)) pollJob();
}

function evidencePending(j) { return !!j.evidence && !["done", "failed"].includes(j.evidence.state); }

function renderEvidence(j) {
  const e = j.state === "done" ? j.evidence : null;
  show("evidenceInfo", !!e);
  if (!e) { bar("evidenceBar", null); return; }
  const share = e.total ? e.done / e.total : 0;
  bar("evidenceBar", e.state === "timing" || e.state === "watching" || e.state === "judging" ? share : null);
  setText("evidenceInfo", {
    off: "Video detail is off. To add length, shot and side, start scripts\\video_evidence.py; it will pick this clip up.",
    queued: "Video detail: waiting for another clip to finish.",
    waiting: `Video detail: ${e.message}`,
    timing: `Adding video detail: finding each ball in the picture, ${Math.round(share * 100)}%.`,
    watching: `Adding video detail: watching ${e.total} balls, ${Math.round(share * 100)}%. The lines below use the score until then.`,
    judging: "Adding video detail: almost done.",
    done: `Video detail added: something was seen clearly enough on ${e.named} of ${e.total} balls.`,
    failed: `No video detail for this clip: ${e.message}. The lines use the score and the earlier balls.`,
  }[e.state] || "");
}

async function generate() {
  if (!S.job) return;
  if (!S.regions.score || !S.regions.overs) { alert("Mark the score and overs boxes first (or pick a layout)."); return; }
  if (!$("batTeam").value.trim() || !$("bowlTeam").value.trim()) {
    if (!confirm($("writer").value === "match" ? "No team names set. The lines will say “the score” instead. Continue?"
      : "No team names set. The model will say “Batting team” and “Bowling team”. Continue?")) return;
  }
  clearFeed();
  hideCaption();
  show("downloads", false);
  $("generate").disabled = true;
  try {
    S.job = await api(`/api/uploads/${S.job.id}/process`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(setupPayload({ fps: 4 })),
    });
  } catch (e) {
    setText("jobInfo", `Could not start: ${e.message}`);
    $("generate").disabled = false;
    return;
  }
  pollJob();
}

function stopJobTimers() { clearTimeout(S.jobTimer); clearTimeout(S.exportTimer); }

async function pollJob() {
  clearTimeout(S.jobTimer);
  if (!S.job) return;
  try { S.job = await api(`/api/uploads/${S.job.id}`); } catch (e) { setText("jobInfo", e.message); return; }
  renderJob(S.job);
  if (S.job.state === "processing" || evidencePending(S.job)) S.jobTimer = setTimeout(pollJob, S.job.state === "processing" ? 1000 : 3000);
}

function renderJob(j) {
  renderEvidence(j);
  const balls = j.balls || [];
  const lines = j.lines || [];
  const latest = new Map();
  for (const ln of lines) latest.set(ln.ball_id, ln);
  for (const b of balls) upsertItem(b.id, b, latest.get(b.id) || null);
  if (j.state === "processing") {
    bar("jobBar", j.progress);
    setText("jobInfo", `Reading the scoreboard… ${Math.round(j.progress * 100)}% · ${balls.length} balls found · ${(j.setup || {}).writer === "match" ? "lines come when it has all been read" : `${lines.length} lines written`}`);
  } else if (j.state === "done") {
    bar("jobBar", null);
    const ok = lines.filter((l) => l.text).length;
    const lat = lines.map((l) => l.latency_ms).filter((x) => x != null).sort((a, b) => a - b);
    const med = lat.length ? lat[Math.floor(lat.length / 2)] / 1000 : null;
    setText("jobInfo", `Done: ${balls.length} balls, ${ok} lines${(j.setup || {}).writer === "match" ? "" : ` (model median ${fmtS(med)})`}. Press play: each line shows when the scoreboard settles on that ball.`);
    setText("feedStats", `${balls.length} balls`);
    $("generate").disabled = false;
    $("generate").textContent = "Generate again";
    show("downloads", true);
    $("dlVtt").href = `/api/uploads/${j.id}/captions.vtt`;
    $("dlSrt").href = `/api/uploads/${j.id}/captions.srt`;
    show("dlMp4", j.export === "done");
    if (j.export === "done") $("dlMp4").href = `/api/uploads/${j.id}/captioned.mp4`;
  } else if (j.state === "error") {
    bar("jobBar", null);
    setText("jobInfo", `Failed: ${j.error}`);
    $("generate").disabled = false;
  }
  if (!balls.length && j.state === "done") setText("jobInfo", "Done, but no balls were found. Check the boxes with “Test read this frame” on a frame that shows the scoreboard.");
}

function uploadCues() {
  if (!S.job || !S.job.lines) return [];
  const ls = S.job.lines.filter((l) => l.text).map((l) => ({ start: l.t_video, text: l.text, over: l.over, id: l.ball_id }));
  ls.sort((a, b) => a.start - b.start);
  return ls.map((l, i) => ({ ...l, end: Math.min(l.start + 7, i + 1 < ls.length ? ls[i + 1].start : Infinity) }));
}

function syncCaption() {
  if (S.tab !== "upload" || !S.job || S.job.state !== "done") return;
  const t = video.currentTime;
  const cue = uploadCues().find((c) => t >= c.start && t < c.end);
  for (const [id, rec] of S.feed) rec.li.classList.toggle("now", !!cue && cue.id === id);
  if (cue) showCaption(cue.over, cue.text, 0); else hideCaption();
}

async function exportMp4() {
  if (!S.job) return;
  $("export").disabled = true;
  setText("exportInfo", "Burning the captions into the video…");
  try { await api(`/api/uploads/${S.job.id}/export`, { method: "POST" }); } catch (e) { setText("exportInfo", e.message); $("export").disabled = false; return; }
  const poll = async () => {
    const j = await api(`/api/uploads/${S.job.id}`);
    if (j.export === "running") { S.exportTimer = setTimeout(poll, 2000); return; }
    $("export").disabled = false;
    if (j.export === "done") {
      setText("exportInfo", "Ready.");
      $("dlMp4").href = `/api/uploads/${j.id}/captioned.mp4`;
      show("dlMp4", true);
    } else {
      setText("exportInfo", "Export failed (see the studio logs).");
    }
  };
  poll();
}

// ---------- live

function liveTime() {
  return S.live && S.live.kind === "file" ? video.currentTime : performance.now() / 1000;
}

function openSocket(kind) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/live`);
  ws.binaryType = "arraybuffer";
  S.live = { ws, kind, stream: null, timer: null, busy: false, frames: 0 };
  ws.onopen = () => {
    pushSetup(true);
    if (kind !== "none") S.live.timer = startTicker(sendFrame, frameEvery());
    $("liveStop").disabled = false;
    setText("liveInfo", kind === "none" ? "Ready for called balls." : "Running. Waiting for the scoreboard…");
  };
  ws.onmessage = (ev) => onLiveMessage(JSON.parse(ev.data));
  ws.onclose = () => {
    if (S.live && S.live.ws === ws) {
      if (S.live.timer) S.live.timer.stop();
      setText("liveInfo", "Disconnected.");
      $("liveStop").disabled = true;
      S.live = null;
    }
  };
  return ws;
}

function pushSetup(resetManual = false) {
  if (!S.live || S.live.ws.readyState !== WebSocket.OPEN) return;
  S.live.ws.send(JSON.stringify({
    type: "setup", ...setupPayload(), auto: $("autoMode").checked, reset_manual: resetManual,
    start_score: $("mScore").value.trim() || "0/0", start_overs: $("mOvers").value.trim() || "0.0",
  }));
}

// A page that isn't being drawn (the Studio in a background tab or a hidden window, the match in front) is
// slowed down: its timers to one tick a second, and canvas.toBlob to about a second per frame. One frame a
// second is too few to see a delivery, so the tick comes from a Web Worker and so does the JPEG encoding
// (measured in a hidden page: 1 s per frame on the page, 12-18 ms in the worker).
function startTicker(fn, ms) {
  try {
    const src = "let id = null; onmessage = (e) => { clearInterval(id); if (e.data > 0) id = setInterval(() => postMessage(0), e.data); };";
    const w = new Worker(URL.createObjectURL(new Blob([src], { type: "text/javascript" })));
    w.onmessage = () => fn();
    w.postMessage(ms);
    return { ms, every(m) { this.ms = m; w.postMessage(m); }, stop: () => { w.postMessage(0); w.terminate(); } };
  } catch (_) {
    let id = setInterval(fn, ms);
    return { ms, every(m) { this.ms = m; clearInterval(id); id = setInterval(fn, m); }, stop: () => clearInterval(id) };
  }
}

// line and length need every frame (~25 a second); the scoreboard alone needs 4
const frameEvery = () => (S.linelength ? 40 : 250);

const encoder = { worker: null, seq: 0, waiting: new Map(), broken: false };

function encoderWorker() {
  if (encoder.worker) return encoder.worker;
  const src = `onmessage = async (e) => {
    const { id, bm, q } = e.data;
    try {
      const oc = new OffscreenCanvas(bm.width, bm.height);
      oc.getContext("2d").drawImage(bm, 0, 0);
      bm.close();
      postMessage({ id, blob: await oc.convertToBlob({ type: "image/jpeg", quality: q }) });
    } catch (err) { postMessage({ id, error: String(err) }); }
  };`;
  const w = new Worker(URL.createObjectURL(new Blob([src], { type: "text/javascript" })));
  w.onmessage = (e) => {
    const p = encoder.waiting.get(e.data.id);
    encoder.waiting.delete(e.data.id);
    if (p) e.data.blob ? p.resolve(e.data.blob) : p.reject(new Error(e.data.error));
  };
  return (encoder.worker = w);
}

async function videoJpeg(maxW, q) {
  const w = Math.min(maxW, video.videoWidth);
  const h = Math.round((video.videoHeight * w) / video.videoWidth);
  if (!encoder.broken && typeof OffscreenCanvas !== "undefined" && window.createImageBitmap) {
    try {
      const bm = await createImageBitmap(video, w === video.videoWidth ? {} : { resizeWidth: w, resizeHeight: h, resizeQuality: "high" });
      const id = ++encoder.seq;
      return await new Promise((resolve, reject) => {
        encoder.waiting.set(id, { resolve, reject });
        encoderWorker().postMessage({ id, bm, q }, [bm]);
      });
    } catch (_) {
      encoder.broken = true; // e.g. no OffscreenCanvas JPEG here: encode on the page from now on
    }
  }
  return toJpeg(grabFrame(maxW), q);
}

async function sendFrame() {
  const L = S.live;
  if (!L || L.busy || L.ws.readyState !== WebSocket.OPEN) return;
  if (!S.regions.score || !S.regions.overs) return;
  if (video.readyState < 2 || (L.kind === "file" && video.paused)) return;
  if (L.ws.bufferedAmount > 3e6) return;
  L.busy = true;
  try {
    const t = liveTime();
    const blob = await videoJpeg(1920, 0.85);
    const head = new ArrayBuffer(8);
    new DataView(head).setFloat64(0, t, true);
    L.ws.send(new Blob([head, blob]));
    L.frames++;
  } finally {
    L.busy = false;
  }
}

function onLiveMessage(m) {
  if (m.type === "reading") {
    const b = m.board || {};
    setText("bScore", b.score || "–");
    setText("bOvers", b.overs || "–");
    setText("bNext", b.next_ball || "–");
    setText("bStriker", b.striker || "–");
    setText("bBowler", b.bowler || "–");
    setText("bSpeed", b.speed ? `${b.speed} km/h` : "–");
    setText("liveInfo", `Reading the scoreboard · ${m.frames} frames · OCR ${m.ocr_ms} ms${m.dropped ? ` · ${m.dropped} skipped while busy` : ""}`);
  } else if (m.type === "ball") {
    upsertItem(m.id, { ...m, clientT: liveTime() }, m.kind === "correction" ? undefined : null, { prepend: true });
  } else if (m.type === "line") {
    const rec = S.feed.get(m.id);
    const b = rec ? rec.ball : {};
    const delay = liveTime() - (b.source === "button" ? b.t : m.t_change);
    upsertItem(m.id, null, { ...m, clientDelay: delay >= 0 && delay < 600 ? delay : null }, { prepend: true });
    if (m.text) {
      showCaption(m.over, m.text);
      if ($("speak").checked && "speechSynthesis" in window) {
        if (speechSynthesis.speaking && speechSynthesis.pending) speechSynthesis.cancel();
        const u = new SpeechSynthesisUtterance(m.text);
        u.rate = 1.08;
        speechSynthesis.speak(u);
      }
    }
    const n = [...S.feed.values()].filter((r) => r.line && r.line.text).length;
    setText("feedStats", `${n} lines`);
  } else if (m.type === "vision") {
    const rec = S.feed.get(m.id);
    if (rec) {
      rec.vision = m.fields ? { ...m.fields, late: !!m.late } : null;
      upsertItem(m.id, null, undefined);
    }
    if (!m.ok && m.error) setText("liveInfo", `Vision, ${m.over}: ${m.error}`);
  } else if (m.type === "measured") {
    S.measured.set(m.delivery.id, m);
    for (const [id, rec] of S.feed) if (rec.ball && rec.ball.delivery_id === m.delivery.id) upsertItem(id, null, undefined);
    if (!m.ok && m.error) setText("liveInfo", `Line and length: ${m.error}`);
  } else if (m.type === "delivery") {
    setText("liveInfo", `Delivery seen on the bowler's-end camera (${fmtS(m.t_end - m.t_start)}); waiting for the scoreboard`);
  } else if (m.type === "manual_board") {
    setText("bScore", m.score);
    setText("bOvers", m.overs);
  } else if (m.type === "resync") {
    setText("liveInfo", `The scoreboard jumped (${m.before.score} ${m.before.overs} → ${m.after.score} ${m.after.overs}); following from here.`);
  } else if (m.type === "error") {
    setText("liveInfo", m.message);
  }
}

async function shareScreen() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
    alert("This browser can't share the screen here. Use Chrome or Edge on http://localhost:8090, or play a file as live.");
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: S.linelength ? 30 : 15 }, audio: false });
  } catch (_) { return; }
  stopLive();
  clearFeed();
  video.removeAttribute("src");
  video.srcObject = stream;
  video.muted = true;
  video.controls = false;
  await video.play().catch(() => {});
  show("stageEmpty", false);
  stream.getVideoTracks()[0].addEventListener("ended", stopLive);
  openSocket("screen");
  S.live.stream = stream;
}

function playFileLive(file) {
  if (!file) return;
  stopLive();
  clearFeed();
  video.srcObject = null;
  video.src = URL.createObjectURL(file);
  video.muted = false;
  video.controls = true;
  show("stageEmpty", false);
  video.play().catch(() => {});
  openSocket("file");
}

function stopLive() {
  const L = S.live;
  if (!L) return;
  S.live = null;
  if (L.timer) L.timer.stop();
  try { L.ws.close(); } catch (_) { /* closed */ }
  if (L.stream) L.stream.getTracks().forEach((t) => t.stop());
  if (L.kind === "screen") { video.srcObject = null; emptyStage("Share a screen, window or tab", "Or play a video file as if it were live."); }
  $("liveStop").disabled = true;
  setText("liveInfo", "Stopped.");
  ["bScore", "bOvers", "bNext", "bStriker", "bBowler", "bSpeed"].forEach((id) => setText(id, "–"));
}

function callBall(outcome) {
  if (!S.live) openSocket("none");
  const send = () => S.live.ws.send(JSON.stringify({
    type: "manual", outcome, t: liveTime(), batter: $("mBatter").value.trim(), bowler: $("mBowler").value.trim(),
  }));
  if (S.live.ws.readyState === WebSocket.OPEN) send(); else S.live.ws.addEventListener("open", send, { once: true });
}

// ---------- wiring

document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
$("file").addEventListener("change", (e) => uploadFile(e.target.files[0]));
$("generate").addEventListener("click", generate);
$("export").addEventListener("click", exportMp4);
$("testRead").addEventListener("click", testRead);
$("findLayout").addEventListener("click", findLayout);
$("shareScreen").addEventListener("click", shareScreen);
$("liveFile").addEventListener("change", (e) => playFileLive(e.target.files[0]));
$("liveStop").addEventListener("click", stopLive);
$("popout").addEventListener("click", popout);
$("autoMode").addEventListener("change", () => pushSetup());
$("writer").addEventListener("change", health);
["fmt", "batTeam", "bowlTeam", "writer", "pronoun"].forEach((id) => $(id).addEventListener("change", () => { save(); pushSetup(); }));
["mScore", "mOvers"].forEach((id) => $(id).addEventListener("change", () => pushSetup(true)));
document.querySelectorAll("[data-outcome]").forEach((b) => b.addEventListener("click", () => callBall(b.dataset.outcome)));
window.addEventListener("keydown", (ev) => {
  if (S.tab !== "live" || ev.ctrlKey || ev.metaKey || ev.altKey) return;
  if (/^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement?.tagName || "")) return;
  const o = KEYS[ev.key.toLowerCase()];
  if (o) { ev.preventDefault(); callBall(o); }
});

video.addEventListener("loadedmetadata", drawOverlay);
video.addEventListener("play", drawOverlay);
video.addEventListener("pause", drawOverlay);
video.addEventListener("timeupdate", syncCaption);
video.addEventListener("seeked", syncCaption);
new ResizeObserver(drawOverlay).observe(stage);

stage.addEventListener("dragover", (e) => { if (S.tab === "upload") { e.preventDefault(); stage.classList.add("dragover"); } });
stage.addEventListener("dragleave", () => stage.classList.remove("dragover"));
stage.addEventListener("drop", (e) => {
  stage.classList.remove("dragover");
  if (S.tab !== "upload") return;
  e.preventDefault();
  uploadFile(e.dataTransfer.files[0]);
});

(async function init() {
  load();
  writerNote();
  renderFields();
  await loadPresets();
  renderFields();
  drawOverlay();
  health();
  setInterval(health, 15000);
  const id = new URLSearchParams(location.search).get("upload");
  if (id) {
    try { openJob(await api(`/api/uploads/${id}`)); } catch (_) { history.replaceState(null, "", location.pathname); }
  }
})();
