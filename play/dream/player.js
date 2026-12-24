// The dreamed game's page. serve_wm.py runs the world model on a GPU and streams the frames here; the page shows them
// and sends the keys being held.
const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let meta, lut, running = false, playing = false, fps = 0, frames = 0;
const keys = new Set();
const g2d = $("c").getContext("2d"), img = g2d.createImageData(256, 144);

/* ---------- size: whole multiples of 256x144, at most 3x unless fullscreen ---------- */
function fit() {
  const k = Math.min(innerWidth / 256, innerHeight / 144, document.fullscreenElement ? 99 : 3) || 2;
  document.documentElement.style.setProperty("--k", k >= 2 ? Math.floor(k) : k);       // tiny screens: just fit the width (the girl beside the game uses it too)
}
// the chat boxes about Lumi must stay inside the window: their text gets smaller until they fit (13 px at most, 8 at least)
// the two girls (and their chat boxes) only when the window has room for both at their full size; otherwise hidden
function girlsFit() {
  const r = document.documentElement, k = parseFloat(r.style.getPropertyValue("--k")) || 2;
  const m = document.querySelector(".mascot")?.offsetHeight || 0, s = document.querySelector(".sleepy")?.offsetHeight || 0;
  const ok = m >= 0.95 * Math.min(190 * k, 0.88 * innerHeight) && s >= 0.95 * Math.min(105 * k, 0.6 * innerHeight);
  r.toggleAttribute("data-nogirls", !ok);
}
function fitChats() {
  girlsFit();
  // by day: to the right of the standing girl, at her shoulders; if the window has no room there, above her
  // (not under her: Lumi's story runs under the game, as wide as it)
  const day = document.querySelector(".chat.day"), girl = document.querySelector(".mascot")?.getBoundingClientRect();
  const game = document.getElementById("stage")?.getBoundingClientRect();
  if (day && girl?.height && game) {
    const room = innerWidth - girl.right - 18, beside = room >= 130, w = beside ? Math.min(156, room) : Math.min(156, innerWidth - 16);
    const left = beside ? girl.right + 10 : Math.max(8, Math.min(girl.left - 20, innerWidth - w - 8));
    day.classList.toggle("beside", beside); day.classList.toggle("above", !beside);
    day.style.width = `${w}px`;
    day.style.left = `${left}px`;
    if (beside) { day.style.top = `${girl.top + girl.height * 0.12}px`; day.style.bottom = "auto"; }
    else {
      day.style.top = "auto";                                                // its bottom stays put while the text shrinks
      day.style.bottom = `${innerHeight - (left < game.right ? Math.min(girl.top, game.top) : girl.top) + 14}px`;
      day.style.setProperty("--tail", `${Math.max(80, Math.min(w - 30, (girl.left + girl.right) / 2 - left - 6))}px`);   // clear of the name tag
    }
  }
  for (const c of document.querySelectorAll(".chat")) {
    let size = 13;
    c.style.fontSize = `${size}px`;
    const out = () => {                                                      // the name tag sticks out above the box: it must fit too
      const r = c.getBoundingClientRect(), tag = c.querySelector("b")?.getBoundingClientRect();
      return r.bottom > innerHeight - 6 || Math.min(r.top, tag?.top ?? r.top) < 6;
    };
    while (out() && size > 8) { size -= 0.5; c.style.fontSize = `${size}px`; }
  }
}
addEventListener("resize", () => { fit(); requestAnimationFrame(() => { drawGirls?.(); fitChats(); }); });
document.addEventListener("fullscreenchange", () => { fit(); requestAnimationFrame(() => drawGirls?.()); });
fit();
document.fonts?.ready.then(fitChats);
requestAnimationFrame(fitChats);

/* ---------- preloader ---------- */
const shownAt = performance.now();
function progress(p) {
  const pre = $("preload");
  if (!pre || pre.classList.contains("done")) return;
  p = Math.max(parseFloat(pre.style.getPropertyValue("--p")) || 0, Math.min(1, p));          // never goes back
  pre.style.setProperty("--p", p);
  $("pct").textContent = `${Math.round(p * 100)}%`;
}
// the white sheet with the page's diamond pattern, on a canvas
const sheet = document.createElement("canvas");
$("preload")?.prepend(sheet);
function drawSheet() {
  const dpr = devicePixelRatio || 1, x = sheet.getContext("2d");
  sheet.width = Math.ceil(innerWidth * dpr); sheet.height = Math.ceil(innerHeight * dpr);
  const tile = document.createElement("canvas"), t = tile.getContext("2d");
  tile.width = tile.height = Math.round(8 * dpr);
  t.scale(dpr, dpr); t.strokeStyle = "rgba(40, 28, 62, .08)"; t.lineWidth = 1;
  t.beginPath(); t.moveTo(0, 4); t.lineTo(4, 0); t.lineTo(8, 4); t.lineTo(4, 8); t.closePath(); t.stroke();
  t.fillStyle = "rgba(40, 28, 62, .1)"; t.fillRect(3.5, 3.5, 1, 1);
  x.fillStyle = "#fff"; x.fillRect(0, 0, sheet.width, sheet.height);
  x.fillStyle = x.createPattern(tile, "repeat"); x.fillRect(0, 0, sheet.width, sheet.height);
}
drawSheet();
addEventListener("resize", () => { if (!$("preload")?.classList.contains("done")) drawSheet(); });
// the page opens like a clock hand going round once, smoothly; its edge is square pixels that drop away a little unevenly
function wipe() {
  const pre = $("preload"), dpr = devicePixelRatio || 1, x = sheet.getContext("2d"), C = Math.round(7 * dpr), band = 0.45;
  const cols = Math.ceil(sheet.width / C), rows = Math.ceil(sheet.height / C), cx = sheet.width / 2, cy = sheet.height / 2, cells = [];
  for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
    const a = (Math.atan2((i + 0.5) * C - cx, cy - (j + 0.5) * C) + 2 * Math.PI) % (2 * Math.PI);    // clockwise from 12 o'clock
    cells.push([a + Math.random() * band, i * C, j * C]);
  }
  cells.sort((p, q) => p[0] - q[0]);
  const end = 2 * Math.PI + band, ms = 1150, t0 = performance.now(), ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
  let k = 0;
  pre.classList.add("done");
  (function frame(now) {
    const t = Math.min(1, (now - t0) / ms), sweep = ease(t) * end;
    while (k < cells.length && cells[k][0] <= sweep) { x.clearRect(cells[k][1], cells[k][2], C, C); k++; }
    if (t < 1) requestAnimationFrame(frame); else { pre.classList.add("gone"); sheet.remove(); }
  })(t0);
}
function loaded() {                                   // 100%, a short moment, then the page opens
  progress(1);
  setTimeout(wipe, Math.max(500, 1400 - (performance.now() - shownAt)));
}
progress(0.08);
document.fonts?.ready.then(() => progress(0.3));
Promise.all([...document.querySelectorAll("#title .layer, #title .deco, #title .actor")].map((el) => {
  const m = getComputedStyle(el).backgroundImage.match(/url\("?(.*?)"?\)/);
  if (!m) return null;
  const i = new Image(); i.src = m[1]; return i.decode().catch(() => {});
})).then(() => progress(0.55));

/* ---------- the dream ---------- */
const reset = () => send({ reset: true });          // the server starts a new dream from a few real frames of a fresh level

function action() {
  const dx = (keys.has("right") ? 1 : 0) - (keys.has("left") ? 1 : 0);
  return { 0: 0, "-1": 1, 1: 2 }[dx] * 4 + (keys.has("jump") ? 2 : 0) + (keys.has("attack") ? 1 : 0);
}

/* ---------- the page around the game follows the world on screen ---------- */
// the palette: 36 shared colours, then 27 for each world, so the world shows in which colours a frame uses
const WORLDS = ["meadow", "night", "forest", "stone", "desert", "snow", "space", "castle"], DARK = new Set(["night", "space", "castle"]);
let worldSeen = -1, worldRun = 0;
function setWorld(w) {
  const r = document.documentElement;
  if (r.dataset.world === w) return;
  r.dataset.world = w;
  if (DARK.has(w)) r.dataset.dark = ""; else delete r.dataset.dark;
  drawGirls();
}

/* ---------- the two girls beside the game: pixel art, both with the same pixel size on screen ----------
   The pictures are stored at their true pixel size (one stored pixel = one art pixel). Both are drawn P screen pixels per
   art pixel; they keep their sizes beside the game and are drawn with hard pixel edges. The purple parts of the clothes
   take the world's colour. */
const CLOTHES = { night: [266, .62, 1], forest: [150, .62, 1], stone: [212, .26, 1], desert: [28, .85, 1], snow: [195, .8, 1],
  space: [240, .04, .42], castle: [312, .7, 1] };                     // hue, saturation, brightness (space: blackish grey)
const GIRLS = ["mascot", "sleepy"].map((cls) => {
  const file = cls === "mascot" ? "girl" : "sleepy", load = (f) => { const i = new Image(); i.src = new URL(`art/${f}.png`, import.meta.url); i.decode().then(drawGirls, () => {}); return i; };
  return { cls, pic: load(file), mask: load(`${file}-accent`), made: new Map() };
});
function hslRgb(h, s, l) {
  const k = (n) => (n + h / 30) % 12, a = s * Math.min(l, 1 - l);
  return [0, 8, 4].map((n) => 255 * (l - a * Math.max(-1, Math.min(k(n) - 3, 9 - k(n), 1))));
}
function pixels(img) {
  const c = document.createElement("canvas"); c.width = img.naturalWidth; c.height = img.naturalHeight;
  const x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(img, 0, 0);
  return x.getImageData(0, 0, c.width, c.height);
}
function drawGirls() {
  const world = document.documentElement.dataset.world || "meadow", dpr = devicePixelRatio || 1;
  for (const g of GIRLS) {
    const el = document.querySelector("." + g.cls);
    if (!el || !g.pic.complete || !g.mask.complete || !g.pic.naturalWidth || !el.clientHeight) continue;
    const w = g.pic.naturalWidth, h = g.pic.naturalHeight, W = Math.round(el.clientWidth * dpr), H = Math.round(el.clientHeight * dpr), key = `${W}x${H}|${world}`;
    if (el.dataset.drawn === key) continue;
    if (!g.made.has(key)) {
      g.base ??= { pic: pixels(g.pic), mask: pixels(g.mask).data };
      const img = new ImageData(new Uint8ClampedArray(g.base.pic.data), w, h), d = img.data, tone = CLOTHES[world];
      if (tone) for (let i = 0; i < d.length; i += 4) {
        if (g.base.mask[i + 3] < 128 || d[i + 3] < 128) continue;
        const l = (Math.max(d[i], d[i + 1], d[i + 2]) + Math.min(d[i], d[i + 1], d[i + 2])) / 510, c = hslRgb(tone[0], tone[1], l);
        d[i] = c[0] * tone[2]; d[i + 1] = c[1] * tone[2]; d[i + 2] = c[2] * tone[2];
      }
      const small = document.createElement("canvas"); small.width = w; small.height = h; small.getContext("2d").putImageData(img, 0, 0);
      const big = document.createElement("canvas"), x = big.getContext("2d");
      big.width = W; big.height = H; x.imageSmoothingEnabled = false; x.drawImage(small, 0, 0, W, H);     // hard pixel edges, no blur
      g.made.set(key, `url(${big.toDataURL()})`);
    }
    el.style.backgroundImage = g.made.get(key);
    el.style.backgroundSize = `${W / dpr}px ${H / dpr}px`;            // drawn at the screen's own pixels: nothing is resampled
    el.dataset.drawn = key;
  }
  fitChats();
}
function noteFrame(ix) {
  lumiCheck(ix);
  const c = new Uint32Array(8);
  for (let i = 0; i < ix.length; i += 11) { const v = ix[i] - 36; if (v >= 0 && v < 216) c[(v / 27) | 0]++; }
  let b = 0;
  for (let k = 1; k < 8; k++) if (c[k] > c[b]) b = k;
  worldRun = b === worldSeen ? worldRun + 1 : 1;
  worldSeen = b;
  if (worldRun >= 2) setWorld(WORLDS[b]);                // the same world in two frames in a row: one odd frame changes nothing
}
/* ---------- safety net: Lumi lost in the dream ----------
   In the real game a fall or a lost last heart restarts the level. The model sometimes forgets to: after a fall it can keep
   showing the level without her. If she has been gone for 60 frames (3 s of game time, longer than any real death and
   restart), a new dream begins, with a short note */
let lumiIdx = null, lumiGone = 0;
function lumiCheck(ix) {
  if (!lumiIdx || !playing) return;
  let n = 0;
  for (let i = 0; i < ix.length; i += 2) n += lumiIdx[ix[i]];
  lumiGone = n >= 8 ? 0 : lumiGone + 1;
  if (lumiGone >= 60) { lumiGone = 0; toast("Lumi got lost in the dream. A new one begins."); restart(); }
}
let toastTimer = 0;
function toast(text) {
  const t = $("toast");
  t.textContent = text;
  t.classList.add("on");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("on"), 2200);
}
const titleWorld = () => { worldSeen = -1; setWorld(document.documentElement.dataset.time === "night" ? "night" : "meadow"); };

/* ---------- the connection to the server ---------- */
let sock = null, lastSent = "", lastFrame = 0;
function send(extra = {}) {
  const m = JSON.stringify({ a: action(), on: running, ...extra });
  if (sock?.readyState === 1 && (m !== lastSent || extra.reset)) { sock.send(m); lastSent = m; }
}
async function draw(buf) {
  const raw = new Uint8Array(await new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer());
  const px = new Uint32Array(img.data.buffer), now = performance.now();
  for (let i = 0; i < px.length; i++) px[i] = lut[raw[i]];
  g2d.putImageData(img, 0, 0);
  noteFrame(raw);
  frames++;
  if (lastFrame) fps = fps ? 0.9 * fps + 100 / (now - lastFrame) : 1000 / (now - lastFrame);
  lastFrame = now;
  $("hud").textContent = `${fps.toFixed(1)} dreamed frames/s`;
}
function connect() {
  return new Promise((ok, bad) => {
    const key = new URLSearchParams(location.hash.slice(1)).get("key") || "";
    sock = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    sock.onopen = () => sock.send(JSON.stringify({ key }));
    sock.binaryType = "arraybuffer";
    sock.onmessage = (e) => {
      if (typeof e.data !== "string") return draw(e.data);
      const m = JSON.parse(e.data);
      if (m.error) { go(false); playing = false; show("title", true); document.body.classList.remove("playing"); titleWorld(); $("menu").hidden = true; $("loader").hidden = false; $("msg").textContent = m.error; return bad(new Error(m.error)); }
      setPalette(m.palette);
      if (m.lumi) { lumiIdx = new Uint8Array(256); for (const c of m.lumi) lumiIdx[c] = 1; }
      meta = { params: m.params, trained: true };
      ok();
    };
    sock.onerror = () => bad(new Error("Cannot reach the dream server."));
    sock.onclose = () => { if (meta) $("hud").textContent = "Connection closed. Reload to dream again."; };
    setInterval(send, 30);
  });
}
const setPalette = (p) => (lut = Uint32Array.from(p, ([r, g, b]) => ((255 << 24) | (b << 16) | (g << 8) | r) >>> 0));

/* ---------- loading ---------- */
async function load() {
  $("msg").textContent = "Reaching the dream server…";
  await connect();
  loaded();
  $("facts").textContent = `${(meta.params / 1e6).toFixed(0)} million parameters, running on the server's graphics card.`;
  $("loader").hidden = true;
  $("menu").hidden = false;
}

/* ---------- screens ---------- */
const show = (id, on) => $(id).classList.toggle("show", on);
const opened = () => ["how", "controls", "pause"].find((i) => $(i).classList.contains("show"));
async function fadeTo(fn) {
  $("fade").classList.add("on");
  await sleep(400);
  fn();
  await sleep(60);
  $("fade").classList.remove("on");
}
function go(on) {                                   // the server dreams only while running is on
  running = on;
  lastFrame = 0;
  send();
}
function pause() { keys.clear(); releaseAll(); go(false); show("pause", true); $("resume").focus(); }
function closeTop() {
  const id = opened();
  if (id) show(id, false);
  if (playing && !opened()) go(true);
}
const restart = () => { reset(); fps = 0; lumiGone = 0; };
$("go").onclick = () => fadeTo(() => { restart(); show("title", false); playing = true; document.body.classList.add("playing"); go(true); });
$("resume").onclick = closeTop;
$("again").onclick = () => { restart(); closeTop(); };
$("pausebtn").onclick = pause;
$("home").onclick = () => fadeTo(() => { go(false); playing = false; show("pause", false); show("title", true); document.body.classList.remove("playing"); titleWorld(); });
for (const b of document.querySelectorAll("[data-open]")) b.onclick = () => show(b.dataset.open, true);
for (const b of document.querySelectorAll("[data-close]")) b.onclick = () => show(b.closest(".screen").id, false);
$("time").onclick = () => {
  const night = document.documentElement.dataset.time !== "night";
  document.documentElement.dataset.time = night ? "night" : "day";
  $("time").textContent = night ? "Day" : "Night";
  if (!playing) titleWorld();
};
titleWorld();
for (const el of document.querySelectorAll(".logo, #brand .name")) el.innerHTML = [..."Meloryn"]
  .map((ch, i) => `<span aria-hidden="true" style="animation-delay:${i * 0.11}s">${ch}</span>`).join("");
$("motes").innerHTML = Array.from({ length: 12 }, (_, i) =>
  `<i style="left:${(i * 37) % 96}%;top:${48 + ((i * 23) % 34)}%;animation-duration:.7s,${6 + (i % 5)}s;animation-delay:0s,${-i * 0.9}s"></i>`).join("");

/* ---------- input ---------- */
const MAP = { ArrowLeft: "left", a: "left", ArrowRight: "right", d: "right", " ": "jump", z: "jump", ArrowUp: "jump", w: "jump", x: "attack", j: "attack" };
const name = (e) => MAP[e.key.length === 1 ? e.key.toLowerCase() : e.key];
/* ---------- the keys being pressed, shown under the game ---------- */
const held = new Map();                                 // key -> its label, in the order pressed
const LABEL = { ArrowLeft: "@0", ArrowRight: "@180", ArrowUp: "@90", ArrowDown: "@270", Space: "Space",
  left: "@0", right: "@180", jump: "Jump", attack: "Slash" };          // "@deg": an arrow drawn as a shape, turned by deg
function arrow(deg) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.style.transform = `rotate(${deg}deg)`;
  path.setAttribute("d", "M1.5 8 L8 1.8 L8 5.4 L14.5 5.4 L14.5 10.6 L8 10.6 L8 14.2 Z");
  svg.append(path);
  return svg;
}
function showKeys() {
  const box = $("keys");
  box.replaceChildren();
  [...held.values()].forEach((k, i) => {
    if (i) { const p = document.createElement("span"); p.className = "plus"; p.textContent = "+"; box.append(p); }
    const b = document.createElement("kbd");
    if (k.startsWith("@")) { b.className = "arrow"; b.append(arrow(+k.slice(1))); } else b.textContent = k;
    box.append(b);
  });
  box.classList.toggle("on", held.size > 0);
}
const press = (id, text) => { if (!held.has(id)) { held.set(id, text); showKeys(); } };
const release = (id) => { if (held.delete(id)) showKeys(); };
const releaseAll = () => { held.clear(); showKeys(); };

addEventListener("keydown", (e) => {
  if (e.key === "Escape") { if (opened()) closeTop(); else if (playing) pause(); return; }
  if (opened()) return;                           // menus keep normal keyboard behaviour
  press(e.code, LABEL[e.code] || (e.key.length === 1 ? e.key.toUpperCase() : e.key));    // every key pressed is shown, R too, on the title too
  if (!playing) {                                 // title screen: Space starts the dream (a focused button keeps its own Space)
    const focus = document.activeElement, onButton = focus?.tagName === "BUTTON" && focus.id !== "go";
    if (e.code === "Space" && !e.repeat && !onButton && !$("menu").hidden && $("title").classList.contains("show")) { e.preventDefault(); $("go").click(); }
    return;
  }
  if (name(e)) { keys.add(name(e)); e.preventDefault(); }
  else if (e.key.toLowerCase() === "r") restart();
});
addEventListener("keyup", (e) => { keys.delete(name(e)); release(e.code); });
addEventListener("blur", () => { keys.clear(); releaseAll(); });
for (const p of document.querySelectorAll(".pad")) {
  p.addEventListener("pointerdown", (e) => { keys.add(p.dataset.k); press("pad-" + p.dataset.k, LABEL[p.dataset.k]); p.setPointerCapture(e.pointerId); });
  for (const ev of ["pointerup", "pointercancel"]) p.addEventListener(ev, () => { keys.delete(p.dataset.k); release("pad-" + p.dataset.k); });
}
addEventListener("touchstart", () => document.body.classList.add("touch"), { once: true });

window.__dream = { keys, reset, world: () => document.documentElement.dataset.world, noteFrame, wipe, drawSheet, sheet, stats: () => ({ fps, frames, running }) };
load().then(loaded, (e) => { console.error(e); $("msg").textContent = `Could not start: ${e.message}`; loaded(); });
