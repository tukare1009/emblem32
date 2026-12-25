import { $, ask, clamp, h, s, say } from "./dom.js";
import { cells, dial, emblem, grid, grips, handles, lay, layerPath, lie, picture, rgb, rulers, setShapes, shapeAlone, shapeHalf, shapeName, shapePlain, table } from "./draw.js";

const SCREENS = ["picture", "emblem", "guide"];
const START = { layers: 32, colors: 0, detail: 0.5, kind: "auto", style: "clean", palette: "ember", mustache: null, mirror: null, letters: true, parts: false, spots: [], box: null };
const CHECK_EVERY = 5; // layers between two looks at the television

const app = {
  state: { emblems: [], finder: true, phone: "" },
  screen: "picture",
  entry: null, // the open emblem, with its versions
  number: 0, // the version on the table
  held: 0, // the layer in the hand, counted from 1; 0 is none
  step: 1, // the guide's layer
  asked: { ...START, crop: null },
  basis: 0, // the version those settings belong to
  tool: "crop",
  build: null, // news of the build under way
  edit: null, // changed layers not saved yet
  live: null, // layers in the middle of a change: a drag, a color being picked, a poster looked at
  drop: null, // calls off the drag that is under way
  look: null, // what the engine sees in the picture as it is framed now
  undo: [],
  compare: "none", // or "picture", or a version number
  part: null, // the place to draw again, while it is being chosen
  ring: null, // the last such place in this emblem
  split: 0.5,
  peel: 0.5, // how much of the square shows the picture, the rest shows the draft
  grid: localStorage.getItem("grid") === "on",
  letters: localStorage.getItem("letters") !== "off", // single-letter keys
};

const version = () => app.entry?.versions.find((v) => v.number === app.number) ?? null;
const settled = () => app.edit ?? version()?.layers ?? [];
const layersNow = () => (app.build && app.screen === "emblem" ? app.build.layers : (app.live ?? settled())) ?? [];
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const mouse = (e) => e.pointerType === "mouse";
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const narrow = () => innerWidth <= 820;

const attempt = (action) => async (...args) => {
  try {
    return await action(...args);
  } catch (error) {
    say(error.message);
  }
};

// Where we are lives in the address, so a reload or the phone lands on the same screen.
function go(screen, id = app.entry?.id) {
  const next = id ? `#/${id}/${screen}` : "#/";
  if (location.hash === next) arrive();
  else location.hash = next;
}

const arrive = attempt(async () => {
  app.drop?.();
  // Leaving keeps the change, as a version of its own. If that fails, stay with it.
  if (!(await saveAll())) return history.replaceState(null, "", `#/${app.entry.id}/emblem`);
  const [, id, screen] = location.hash.split("/");
  if (!id) {
    app.entry = app.build = app.edit = null;
    await refresh();
  } else if (app.entry?.id !== id) {
    try {
      open(await ask("GET", `/api/emblems/${id}`));
    } catch (error) {
      say(error.message);
      app.entry = null;
      history.replaceState(null, "", "#/");
    }
    await refresh();
  }
  app.screen = app.entry && SCREENS.includes(screen) ? screen : "picture";
  if (app.screen !== "picture" && !version() && !(app.screen === "emblem" && app.build)) app.screen = "picture";
  if (app.screen !== "emblem") app.part = null;
  if (app.screen === "guide") app.step = firstToDo();
  app.live = app.peek = null;
  title();
  await crossfade(draw);
  if (app.screen === "guide") perform();
  $("#main").focus({ preventScroll: true });
  if (narrow()) scrollTo(0, 0);
});

const title = () => (document.title = [app.build && howFar(), app.entry?.name, "emblem32"].filter(Boolean).join(" \u00b7 "));

/** From one screen to the next the square stays, and what is in it changes over. */
async function crossfade(paint) {
  if (!document.startViewTransition || calm.matches || document.hidden || !$("#stage")) return paint();
  const change = document.startViewTransition(paint);
  change.ready.catch(() => {});
  change.finished.catch(() => {});
  setTimeout(() => change.skipTransition(), 300); // a browser short of frames must not hold up the page
  await change.updateCallbackDone;
}

const refresh = async () => (app.state = await ask("GET", "/api/state"));

function open(entry) {
  Object.assign(app, { entry, edit: null, live: null, look: null, undo: [], held: 0, before: 0, compare: "none", part: null, ring: null, build: null, failed: "", tool: "crop" });
  const last = entry.versions.at(-1);
  app.number = last?.number ?? 0;
  app.asked = structuredClone({ ...START, crop: null, ...(last?.asked ?? {}) });
  app.asked.crop ??= { ...entry.start };
  app.basis = app.number;
  if (entry.job) follow(entry.job);
}

function firstToDo() {
  const { done, layers } = version();
  const next = layers.findIndex((_, i) => !done.includes(i + 1));
  return next + 1 || 1;
}

// Building

/** The settings on the table, as the engine wants them. */
const wish = () => ({
  ...app.asked, colors: app.asked.colors < 2 ? 0 : app.asked.colors, box: boxCounts() ? app.asked.box : null,
  kind: isPortrait() ? "face" : app.asked.kind,
  parts: app.asked.parts && !isPortrait() && ["auto", "photo"].includes(app.asked.kind),
});

let starting = false; // a second press before the server has answered is the same press

/** Build with the settings on the table; with `compare`, to lie next to the version that was there. */
const start = attempt(async (effort, seed = 0, compare = false) => {
  if (starting) return;
  starting = true;
  try {
    if (!(await saveAll())) return;
    const { job } = await ask("POST", `/api/emblems/${app.entry.id}/build`, { ...wish(), effort, seed });
    Object.assign(app, { edit: null, undo: [], held: 0, compare: "none", part: null });
    follow(job, compare ? app.number : "none");
    go("emblem");
  } finally {
    starting = false;
  }
});

/** Draw one part of version `from` again; the rest of it stays. */
const redraw = attempt(async (part, from) => {
  if (starting) return;
  starting = true;
  try {
    if (!(await saveAll())) return;
    const { id, versions } = app.entry, number = from ?? app.number, one = versions.find((v) => v.number === number);
    const { job } = await ask("POST", `/api/emblems/${id}/${number}/redraw`, part);
    if (app.entry?.id !== id) return;
    Object.assign(app, { part: null, ring: { ...part }, held: 0, compare: "none", asked: itsSettings(one) });
    follow(job, app.number);
    app.build.layers = one.layers;
    draw();
    $("#stop")?.focus({ preventScroll: true });
    if (narrow()) scrollTo(0, 0);
  } finally {
    starting = false;
  }
});

/** Watch a build. When it is done it lies next to version `before`, if there is one. */
function follow(job, before = "none") {
  const { id } = app.entry;
  app.failed = "";
  app.build = { id: job, state: "waiting", done: 0, layers: [] };
  const news = new EventSource(`/api/jobs/${job}`);
  news.onmessage = attempt(async ({ data }) => {
    const now = { id: job, ...JSON.parse(data) };
    const over = ["finished", "stopped", "failed"].includes(now.state);
    if (over) news.close();
    if (app.entry?.id !== id) return;
    app.build = over ? null : now;
    title();
    if (!over) {
      if (app.screen === "emblem") progress();
      return;
    }
    if (now.state === "finished") {
      const fresh = await ask("GET", `/api/emblems/${id}`);
      if (app.entry?.id !== id) return;
      // Someone following a guide keeps the version they are on, and what they have marked.
      fresh.versions = fresh.versions.map((v) => app.entry.versions.find((old) => old.number === v.number) ?? v);
      app.entry = fresh;
      app.basis = now.version;
      const made = fresh.versions.find((v) => v.number === now.version);
      if (made?.part) app.asked = itsSettings(made);
      const beside = fresh.versions.some((v) => v.number === before) ? before : "none";
      if (app.screen !== "guide") app.number = now.version;
      app.fresh = app.screen === "emblem" && beside === "none";
      if (app.screen === "emblem") app.compare = beside;
      say(`Version ${now.version} is ready: ${plural(now.layers.length, "layer")}.${app.compare === "none" ? "" : ` Compared with version ${app.compare}.`}`);
    } else if (now.state === "failed") say(app.failed = now.error);
    else say("Stopped. Nothing was saved.");
    if (app.screen === "emblem" && !version()) return go("picture");
    draw();
    if (app.fresh) assemble();
    app.fresh = false;
  });
  news.onerror = () => {
    news.close();
    if (app.build?.id !== job) return;
    app.build = null;
    say(app.failed = "Lost sight of the build. Reload the page to look for it.");
    if (app.screen === "emblem" && !version()) return go("picture");
    draw();
  };
}

const failure = () => app.failed && h("div", { class: "group" }, h("h2", { class: "bad" }, "The build did not finish"), h("p", { class: "note" }, app.failed));

const howFar = () => app.build.state === "warming" ? "getting ready" : `${Math.round(app.build.done * 100)}%`;

// Only the square, the strip and the count change while building; the controls stay still.
function progress() {
  const bar = $("#progress");
  if (!bar) return draw();
  bar.value = app.build.done;
  $("#percent").textContent = howFar();
  drawStage();
  drawStrip();
}

// Pictures in

const take = attempt(async (file) => {
  if (!file) return;
  say("Opening the picture.");
  const entry = await ask("POST", "/api/emblems", file, { "X-Name": encodeURIComponent(file.name || "pasted") });
  $("#say").textContent = "";
  go("picture", entry.id);
});

function choose() {
  const input = h("input", { type: "file", accept: "image/*", onchange: () => take(input.files[0]) });
  input.click();
}

addEventListener("dragover", (e) => {
  e.preventDefault();
  document.body.classList.add("dropping");
});
addEventListener("dragleave", (e) => e.relatedTarget || document.body.classList.remove("dropping"));
addEventListener("drop", (e) => {
  e.preventDefault();
  document.body.classList.remove("dropping");
  take(e.dataTransfer.files[0]);
});
addEventListener("paste", (e) => take(e.clipboardData.files[0]));

// The whole page

const LEFT = { picture: "emblems", emblem: "versions", guide: "colors" };

// Drawing everything anew takes away what is under the pointer, so it waits until that is let go.
let pressed = false, due = false;
addEventListener("pointerdown", () => (pressed = true), true);
const released = () => setTimeout(() => { // after the click that comes of it
  pressed = false;
  if (due) draw();
});
addEventListener("pointerup", released, true);
addEventListener("pointercancel", released, true);
addEventListener("pointermove", (e) => pressed && !e.buttons && released(), true); // it was let go outside the window
const drawSoon = () => (pressed ? (due = true) : setTimeout(draw)); // Tab leaves a field after it reports its change

function draw() {
  if (app.drop) return (due = true);
  due = false;
  app.live = null;
  const place = app.screen === "guide" ? "guiding" : app.entry ? app.screen : "home";
  const kept = document.body.className === place ? [".table", ".panel", ".side"].map((c) => [c, $(c)?.scrollTop]) : [];
  document.body.className = place;
  const focused = document.activeElement, active = focused?.id, inside = $("#main").contains(focused) || strip.contains(focused);
  drawTop();
  const [side, panel] = app.entry
    ? { picture: pictureScreen, emblem: emblemScreen, guide: guideScreen }[app.screen]()
    : [shelf(), homePanel()];
  $("#main").replaceChildren(h("div", { class: "table" },
    h("div", { class: "stage", id: "stage" }),
    h("section", { class: "panel", "aria-label": app.screen }, panel),
    h("section", { class: "side", "aria-label": LEFT[app.screen] }, side)));
  placeStrip();
  drawStage();
  drawStrip();
  kept.forEach(([c, top]) => top && ($(c).scrollTop = top));
  watcher.disconnect();
  watcher.observe($("#stage"));
  const same = active && document.getElementById(active);
  if (same && !same.disabled) same.focus({ preventScroll: true });
  else if (inside) focusNear();
}

/** What had the focus is gone, so put it where the work goes on. */
function focusNear() {
  const near = { picture: "window", emblem: `slot-${app.held || app.before || 1}`, guide: "done" }[app.screen];
  ((app.entry && document.getElementById(near)) ?? $("#main")).focus({ preventScroll: true });
}

let width = 0;
const watcher = new ResizeObserver(() => {
  if (Math.abs(($("#stage")?.clientWidth ?? 0) - width) > 1) drawStage();
});

function turnTheme() {
  const root = document.documentElement;
  root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
  localStorage.setItem("theme", root.dataset.theme);
}

const rename = attempt(async (e) => {
  app.entry.name = (await ask("PUT", `/api/emblems/${app.entry.id}`, { name: e.target.value })).name;
  e.target.value = app.entry.name;
  await refresh();
  if (app.screen === "picture") draw();
});

function drawTop() {
  const ready = { picture: app.entry, emblem: version() || (app.entry && app.build), guide: version() };
  $("#top").replaceChildren(...[
    h("button", { class: "mark", id: "home", onclick: () => go("", null), "aria-label": "emblem32, all emblems" }, "emblem32"),
    app.entry && h("label", { class: "name" }, h("span", { class: "gone" }, "name"),
      h("input", { id: "name", value: app.entry.name, maxlength: 60, spellcheck: "false", autocomplete: "off", onchange: rename })),
    h("nav", { "aria-label": "screens" }, SCREENS.map((name) => h("button", {
      id: `to-${name}`, "aria-current": app.entry && app.screen === name ? "page" : null, disabled: !ready[name], onclick: () => go(name),
    }, name))),
    h("div", { class: "end" },
      h("button", { id: "phone", class: "wide", onclick: phoneSheet }, "phone"),
      h("button", { id: "keys", class: "wide", onclick: keysSheet }, "keys"),
      h("button", { id: "theme", class: "theme", "aria-label": "switch between light and dark", onclick: turnTheme }, h("i"))),
  ].filter(Boolean));
}

const square = (side) => {
  const { m, size } = table(side);
  return `left:${m}px;top:${m}px;width:${size}px;height:${size}px`;
};

function drawStage() {
  const stage = $("#stage"), side = (width = stage.clientWidth);
  if (!side) return;
  app.hinted = 0;
  if (app.compare === "none" || app.screen !== "emblem") stage.onclick = null;
  stage.onpointerdown = stage.onpointermove = stage.onpointerleave = null;
  stage.removeAttribute("role");
  stage.removeAttribute("aria-label");
  stage.classList.remove("holding");
  if (!app.entry) return stage.replaceChildren(rulers(side), app.peek ? picture(side, app.peek) : emptySquare(side));
  if (app.screen === "picture") return pictureStage(stage, side);
  const guide = app.screen === "guide", all = layersNow();
  const held = all[(guide ? app.step : app.held) - 1];
  if (app.build && !guide) {
    // The shapes glide to where the engine moved them; the first ones land on the picture itself.
    const laid = stage.querySelector(".laid");
    if (laid && all.length && stage.dataset.side === String(side)) return lay(laid, all);
    stage.dataset.side = side;
    return stage.replaceChildren(rulers(side), all.length ? picture(side, all) : h("div", { class: "window", style: square(side) }, sourceImage(table(side).size)));
  }
  delete stage.dataset.side;
  if (app.part && !guide) return stage.replaceChildren(rulers(side), picture(side, all), partFrame(side));
  const comparing = !guide && !app.build && app.compare !== "none";
  const [over, handle] = comparing ? comparison(side) : [];
  stage.replaceChildren(...[
    rulers(side, held), picture(side, guide ? all.slice(0, app.step) : all, held), over,
    (app.grid || held) && grid(side, held), handle, held && !guide && !comparing && handles(side, held),
  ].filter(Boolean));
  if (!comparing) {
    stage.setAttribute("role", "img");
    stage.setAttribute("aria-label", guide ? `the emblem up to layer ${app.step}` : `the emblem, ${plural(all.length, "layer")}`);
  }
  if (guide || comparing) return;
  stage.classList.toggle("holding", Boolean(held));
  stage.onpointerdown = (e) => takeUp(e, side);
  stage.onpointermove = (e) => mouse(e) && !e.buttons && hint(Math.max(topAt(e, side), 1) === 1 ? 0 : topAt(e, side));
  stage.onpointerleave = () => hint(0);
}

/** The ring around the part to draw again: press where it belongs, or drag it there. */
function partFrame(side) {
  const { size } = table(side), ring = h("div", { class: "ring" });
  const lay = () => {
    const { x, y, radius } = app.part, wide = share(radius * 2);
    ring.style.cssText = `left:${share(x)};top:${share(y)};width:${wide};height:${wide}`;
  };
  const to = (x, y) => {
    Object.assign(app.part, { x: clamp(x, 0, 1), y: clamp(y, 0, 1) });
    lay();
  };
  const frame = h("div", {
    class: "window marking clear", id: "part", style: square(side), tabindex: 0, role: "group",
    "aria-label": "the emblem. Arrow keys move the ring, plus and minus size it, enter draws that part again.",
  }, ring, h("output", { class: "gone" }));
  const point = (e) => {
    const b = frame.getBoundingClientRect();
    to((e.clientX - b.left) / size, (e.clientY - b.top) / size);
  };
  frame.onpointerdown = (e) => {
    if (e.button || !e.isPrimary) return;
    frame.setPointerCapture(e.pointerId);
    point(e);
  };
  frame.onpointermove = (e) => e.isPrimary && frame.hasPointerCapture(e.pointerId) && point(e);
  frame.onkeydown = (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const { x, y, radius } = app.part, way = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    const more = { "+": 1, "=": 1, "-": -1 }[e.key];
    if (way) to(x + way[0] * 0.02, y + way[1] * 0.02);
    else if (more) {
      app.part.radius = clamp(Math.round((radius + more * 0.02) * 100) / 100, 0.04, 0.4);
      draw();
    } else if (e.key === "Enter") e.repeat || redraw(app.part);
    else return;
    e.preventDefault();
    if (way || more) ringIs();
  };
  lay();
  return frame;
}

/** Say where the ring is, for those who cannot see it move. */
function ringIs() {
  const { x, y, radius } = app.part, out = $("#part output");
  if (out) out.textContent = `right ${tenth((x - 0.5) * 10)}, up ${tenth((0.5 - y) * 10)}, ${tenth(radius * 20)} wide`;
}

/** Put the emblem together before one's eyes, from the bottom layer up. */
function assemble() {
  if (calm.matches) return;
  const slots = $("#strip").querySelectorAll(".slot:not(.free)");
  layersNow().forEach((v, i) => {
    const how = { delay: i * 45, duration: 180, easing: "ease-out", fill: "backwards" }, at = lie(v);
    $("#stage").querySelectorAll(".piece")[i]?.animate([{ opacity: 0, transform: `${at} scale(1.3)` }, { opacity: 1, transform: at }], how);
    slots[i]?.animate([{ opacity: 0.15 }, { opacity: 1 }], how);
  });
}

/** Show which layer is meant, on the table and in the strip, without taking it up. */
function hint(n) {
  if (n === app.hinted) return;
  app.hinted = n;
  document.querySelectorAll(".hint").forEach((e) => (e.matches(".slot") ? e.classList.remove("hint") : e.remove()));
  const v = layersNow()[n - 1], laid = $("#stage .laid");
  if (!v || !laid || n === app.held) return;
  document.getElementById(`slot-${n}`)?.classList.add("hint");
  laid.append(layerPath(v, { fill: "none", class: "held hint" }), layerPath(v, { fill: "none", class: "held top hint" }));
}

// The layer in the hand

const toTable = (e, side) => {
  const box = $("#stage").getBoundingClientRect(), { m, size } = table(side);
  return [(e.clientX - box.left - m) / size, (e.clientY - box.top - m) / size];
};

/** A hundredth of the square, as the engine places things; the center line holds on a little. */
const snap = (v) => (Math.abs(v - 0.5) < 0.012 ? 0.5 : Math.round(v * 100) / 100);
const degrees = (turn, step = 1) => (Math.round((turn * 180) / Math.PI / step) * step * Math.PI) / 180;

function takeUp(e, side) {
  if (e.button || !e.isPrimary) return;
  const stage = $("#stage"), n = app.held, start = toTable(e, side), size = table(side).size;
  let v = settled()[n - 1];
  const box = stage.getBoundingClientRect(), near = (g) => Math.hypot(e.clientX - box.left - g.at[0], e.clientY - box.top - g.at[1]);
  const grip = v && grips(side, v).filter((g) => near(g) < (mouse(e) ? 12 : 24)).sort((a, b) => near(a) - near(b))[0];
  const under = topAt(e, side), does = grip?.does ?? (v && under === n && grips(side, v).length ? "move" : null);
  let moved = false;
  hint(0);
  stage.setPointerCapture(e.pointerId);
  stage.onpointermove = (now) => {
    if (now.pointerId !== e.pointerId) return;
    const [x, y] = toTable(now, side);
    if (!moved) v = settled()[n - 1]; // a number that was being typed counts from when its field is left
    moved ||= Math.hypot(x - start[0], y - start[1]) * size > 4;
    if (!moved || !does) return;
    const next = { ...v };
    if (does === "move") Object.assign(next, { cx: snap(clamp(v.cx + x - start[0], -0.2, 1.2)), cy: snap(clamp(v.cy + y - start[1], -0.2, 1.2)) });
    else if (does === "turn") next.theta = degrees(Math.atan2(y - v.cy, x - v.cx) - (grip.y * Math.PI) / 2, now.shiftKey ? 15 : 1);
    else {
      const c = Math.cos(v.theta), s_ = Math.sin(v.theta), dx = x - v.cx, dy = y - v.cy, pad = 7 / size;
      const wide = clamp(Math.abs(dx * c + dy * s_) - pad, 0.01, 0.8), tall = clamp(Math.abs(dy * c - dx * s_) - pad, 0.01, 0.8);
      const both = Math.max(wide / v.sx, tall / v.sy);
      if (grip.x) next.sx = Math.max(0.01, Math.round((now.shiftKey && grip.y ? v.sx * both : wide) * 100) / 100);
      if (grip.y) next.sy = Math.max(0.01, Math.round((now.shiftKey && grip.x ? v.sy * both : tall) * 100) / 100);
    }
    preview(settled().map((w, i) => (i === n - 1 ? next : w)));
  };
  const end = (up) => {
    stage.onpointermove = stage.onpointerup = stage.onpointercancel = app.drop = null;
    if (up && moved && does && app.live) return change(app.live);
    if (up && !moved && !grip) return hold(under <= 1 || under === n ? 0 : under);
    draw();
  };
  app.drop = () => end(false);
  stage.onpointerup = (now) => now.pointerId === e.pointerId && end(true);
  stage.onpointercancel = (now) => now.pointerId === e.pointerId && end(false);
}

/** Show layers as they would be, without keeping them. */
function preview(layers) {
  app.live = layers;
  const moving = $("#stage").onpointermove, up = $("#stage").onpointerup, cancel = $("#stage").onpointercancel;
  drawStage();
  if (up) Object.assign($("#stage"), { onpointermove: moving, onpointerup: up, onpointercancel: cancel });
  drawStrip();
  const v = layersNow()[app.held - 1];
  if (v) for (const [name, , get] of PLACES) document.getElementById(`at-${name}`).value = get(v);
}

// What can be typed about the layer in the hand, in the game's grid cells.
const tenth = (v) => (Math.round(v * 10) / 10 + 0).toFixed(1);
const PLACES = [
  ["right", 0.1, (v) => tenth((v.cx - 0.5) * 10), (x) => ({ cx: 0.5 + clamp(x, -7, 7) / 10 })],
  ["up", 0.1, (v) => tenth((0.5 - v.cy) * 10), (y) => ({ cy: 0.5 - clamp(y, -7, 7) / 10 })],
  ["turn", 1, (v) => String(Math.round((((v.theta * 180) / Math.PI + 540) % 360) - 180)), (d) => ({ theta: ((d % 360) * Math.PI) / 180 })],
  ["wide", 0.2, (v) => tenth(v.sx * 20), (w) => ({ sx: clamp(w, 0.2, 16) / 20 })],
  ["high", 0.2, (v) => tenth(v.sy * 20), (t) => ({ sy: clamp(t, 0.2, 16) / 20 })],
];
const altered = (what) => settled().map((v, i) => (i === app.held - 1 ? { ...v, ...what } : v));
const nudge = (dx, dy) => {
  const v = settled()[app.held - 1], by = (at, d) => clamp(Math.round(at * 100 + d) / 100, -0.2, 1.2);
  change(altered({ cx: by(v.cx, dx), cy: by(v.cy, dy) }));
};
const places = (v) => h("div", { class: "places" }, PLACES.map(([name, step, get, set]) => h("label", {}, h("span", {}, name),
  h("input", { type: "number", class: "num", id: `at-${name}`, step, value: get(v), onchange: (e) => {
    const x = Number(e.target.value);
    if (e.target.value === "" || !Number.isFinite(x)) return (e.target.value = get(v));
    keep(altered(set(x)));
    drawSoon();
  } }))), h("button", { class: "act", id: "at-flip", "aria-pressed": String(v.flip), onclick: () => change(altered({ flip: !v.flip })) }, "flip"));

const emptySquare = (side) => h("button", { class: "empty", id: "choose", style: square(side), onclick: choose },
  h("strong", {}, "Choose a picture"), h("span", { class: "soft" }, "or drop one here, or paste it"));

// The strip

const strip = $("#strip"), lying = matchMedia("(max-height: 520px) and (min-width: 600px)");

/** A phone on its side has no height to spare, so there the strip ends the panel. */
const placeStrip = () => (lying.matches && $(".panel") ? $(".panel") : document.body).append(strip);
lying.onchange = placeStrip;

function drawStrip() {
  const guide = app.screen === "guide", all = layersNow();
  if (!app.entry || app.screen === "picture") return strip.replaceChildren();
  const now = guide ? app.step : app.held, done = guide ? version().done : [];
  const slots = Array.from({ length: 32 }, (_, i) => {
    const v = all[i], n = i + 1, ready = done.includes(n);
    if (!v) return h("span", { class: "slot free", "aria-hidden": "true" }, s("svg", { viewBox: "0 0 1 1" }), h("b", {}, n));
    return h("button", {
      class: ready ? "slot done" : "slot", id: `slot-${n}`, "aria-current": n === now ? "step" : null,
      "aria-label": `layer ${n}, ${shapeName(v.shape)}${ready ? ", done" : ""}`,
      tabindex: n === (all[now - 1] ? now : 1) ? 0 : -1, disabled: !guide && Boolean(app.build),
      onpointerenter: (e) => mouse(e) && !guide && !app.build && !e.buttons && hint(n), onpointerleave: () => hint(0),
      onpointerdown: (e) => !guide && !app.build && !e.button && !touch(e) && carry(e, n),
      onclick: () => {
        if (app.carried) return;
        if (guide) toStep(n);
        else hold(app.held === n ? 0 : n);
        if (narrow()) scrollTo(0, 0);
      },
    }, shapeAlone(v), h("b", {}, n));
  });
  const before = $(".strip")?.scrollLeft ?? 0, focused = document.activeElement?.id;
  const row = h("div", { class: "strip" }, slots), current = row.querySelector("[aria-current]");
  strip.replaceChildren(row);
  row.scrollLeft = current && !app.carried ? current.offsetLeft - row.clientWidth / 2 + 20 : before;
  if (focused?.startsWith("slot-")) document.getElementById(focused)?.focus({ preventScroll: true });
}

const touch = (e) => e.pointerType === "touch";

/** Carry a layer along the strip to another place in the stack; the table follows. */
function carry(e, n) {
  const from = e.clientX, before = app.held;
  let to = n;
  app.carried = false;
  const move = (now) => {
    if (now.pointerId !== e.pointerId || (!app.carried && Math.abs(now.clientX - from) < 8)) return;
    if (!app.carried) hint(0);
    app.carried = true;
    const all = settled(), row = $(".strip"), box = row.getBoundingClientRect();
    if (now.clientX < box.left + 24) row.scrollLeft -= 16;
    if (now.clientX > box.right - 24) row.scrollLeft += 16;
    const one = $("#slot-1").getBoundingClientRect(), two = $("#slot-2").getBoundingClientRect();
    const place = clamp(Math.floor((now.clientX - one.left) / (two.left - one.left)) + 1, 1, all.length);
    if (place === to && app.live) return;
    to = place;
    const next = [...all], [v] = next.splice(n - 1, 1);
    next.splice(to - 1, 0, v);
    app.held = to;
    app.live = next;
    drawStage();
    drawStrip();
  };
  const end = (now) => {
    if (now && now.pointerId !== e.pointerId) return;
    removeEventListener("pointermove", move);
    removeEventListener("pointerup", end);
    removeEventListener("pointercancel", end);
    app.drop = null;
    if (!app.carried) return;
    app.held = before;
    if (now?.type === "pointerup" && to !== n) change(app.live, to);
    else draw();
    setTimeout(() => (app.carried = false)); // after the click that ends it
  };
  app.drop = end;
  addEventListener("pointermove", move);
  addEventListener("pointerup", end);
  addEventListener("pointercancel", end);
}

function hold(n) {
  app.part = null;
  app.before = app.held;
  app.held = clamp(n, 0, layersNow().length);
  draw();
}

/** The number of the topmost layer under the pointer, or 0. */
function topAt(e, side) {
  const [x, y] = toTable(e, side);
  if (Math.min(x, y) < 0 || Math.max(x, y) > 1) return 0;
  return [...$("#stage").querySelectorAll(".piece")].findLastIndex((p) =>
    p.isPointInFill(new DOMPoint(x * 1000, y * 1000).matrixTransform(new DOMMatrixReadOnly(p.style.transform).inverse()))) + 1;
}

// Shelf

const shelf = () => [
  // With no emblem open, the square itself is the way in.
  app.entry && h("div", { class: "group" }, h("button", { class: "act", id: "new", onclick: choose }, "open a picture")),
  h("ul", { class: "plates" }, app.state.emblems.map((e) => h("li", { class: "plate" },
    h("button", { id: `open-${e.id}`, "aria-current": e.id === app.entry?.id ? "true" : null, onclick: () => go(e.versions ? "emblem" : "picture", e.id),
      onpointerenter: () => layOut(e.layers), onpointerleave: () => layOut([]), onfocus: () => layOut(e.layers), onblur: () => layOut([]) },
      e.layers.length ? emblem(e.layers) : h("div", { class: "none" }, h("img", { src: `/api/emblems/${e.id}/picture`, alt: "", loading: "lazy" })),
      h("span", {}, e.name),
      h("span", { class: "soft" }, !e.versions ? "not built yet" : e.done ? `${e.done} of ${e.layers.length} placed` : plural(e.layers.length, "layer")))))),
];

/** On the first screen, lay an emblem from the shelf on the table while it is pointed at. */
function layOut(layers) {
  if (app.entry) return;
  app.peek = layers.length ? layers : null;
  drawStage();
}

const homePanel = () => [
  h("div", { class: "group" }, h("h1", {}, "An emblem from a picture"),
    h("p", { class: "note" }, "Up to 32 flat shapes, all of them in the Black Ops II emblem editor, and a guide for placing each one by hand.")),
  h("div", { class: "group" }, h("h2", {}, "Pictures that work"),
    h("p", { class: "note" }, "One subject, from the front or the side, with bold shapes and clear edges: a face, a mask, an animal's head, a badge, a toy. Fur, crowds and small print do not survive in 32 shapes.")),
  finderNote(),
  h("div", { class: "group" }, h("p", { class: "note" }, "Pictures stay on this computer. Not connected with the game's publisher. Shape outlines from bo2emblem.online.")),
];

const fetchFinder = attempt(async (e) => {
  e.target.disabled = true;
  e.target.textContent = "fetching";
  try {
    await ask("POST", "/api/finder", {});
    drafts = new Map(); // they were made without it
    app.look = null;
    say("The finder is ready.");
  } finally {
    await refresh();
    draw();
  }
});

const finderNote = () => !app.state.finder && h("div", { class: "group" }, h("h2", {}, "Subject, face and text finder"),
  h("p", { class: "note" }, "Photographs come out much better with small models that find the subject and the parts of a face, and writing can be set in the game's own letters once it can be read. They are a 61 MB download, from the rembg project on GitHub, Google's MediaPipe and OpenCV's models on Hugging Face, and then run here."),
  h("button", { class: "act", id: "finder", onclick: fetchFinder }, "fetch the finder"));

const fetchParts = attempt(async (e) => {
  const asker = app.entry?.id;
  e.target.disabled = true;
  e.target.textContent = "fetching";
  try {
    await ask("POST", "/api/parts", {});
    drafts = new Map();
    app.look = null;
    if (app.entry?.id === asker) app.asked.parts = true;
    say("The part finder is ready.");
  } finally {
    await refresh();
    draw();
  }
});

/** The two ways to draw a photograph's subject. Neither is better for every picture, so both are offered. */
function ways() {
  const a = app.asked, can = app.state.parts;
  const fetch_ = [h("p", { class: "note" }, "A photograph can also be drawn by its parts, such as a head, a wing or a wheel. That takes a 45 MB model, MobileSAM, from Hugging Face, which then runs here."),
    h("button", { class: "act", id: "parts-finder", onclick: fetchParts }, "fetch the part finder")];
  const photo = !isPortrait() && (app.look?.kind === "photo" || (a.parts && app.look?.wrong));
  if (!photo || (can === "none" && !a.parts)) return [];
  if (can === "away" && !a.parts) return fetch_;
  return [pick("follow", [["light", false], ["parts", true]], a.parts, (v) => (a.parts = v)),
    h("p", { class: "note" }, "The light on the subject, or its parts. Try both and keep the drawing you like better."), ...(can === "away" ? fetch_ : [])];
}

// Picture

const pick = (label, options, value, set) => h("div", { class: "row" }, h("span", { class: "k" }, label),
  h("div", { class: "pick", role: "group", "aria-label": label }, options.map(([name, v]) => h("button", {
    id: `${label}-${name}`.replaceAll(" ", "-"), "aria-pressed": String(v === value), onclick: () => { set(v); draw(); },
  }, name))));

function slider(label, key, low, high, step, show) {
  const out = h("output", { class: "v", for: `set-${key}` }, show(app.asked[key]));
  const input = h("input", { type: "range", id: `set-${key}`, min: low, max: high, step, value: app.asked[key], "aria-valuetext": show(app.asked[key]) });
  input.oninput = () => {
    app.asked[key] = Number(input.value);
    out.textContent = show(app.asked[key]);
    input.setAttribute("aria-valuetext", out.textContent);
    see();
  };
  return h("div", { class: "row" }, h("label", { for: `set-${key}` }, label), input, out);
}

const TOOLS = {
  crop: "Drag to move, scroll or pinch to zoom, tap to put the handle there. The square is the whole emblem.",
  mark: "Tap what must be kept: an eye, a badge, a stripe. Tap a mark again to remove it.",
  subject: "Only needed when the wrong thing was cut out. Drag a box around the subject, or tap two of its corners.",
};

/** Drawings and scenes are used whole, so there is no subject to find in them. */
// What a picture can show, and the engine's word for it.
const KINDS = [["face", "face"], ["object", "photo"], ["drawing", "drawing"], ["scene", "scene"]];
const kindName = (kind) => KINDS.find(([, v]) => v === kind)?.[0] ?? kind;
/** The version on the table again, but as something else: with its own crop and settings. */
const buildAs = (kind, style = "clean") => {
  app.asked = structuredClone({ ...START, crop: { ...app.entry.start }, ...(version().asked ?? {}), kind, style });
  start("full");
};
/** The settings the version on the table was built with. */
const itsSettings = (v = version()) => structuredClone({ ...START, crop: { ...app.entry.start }, ...(v.asked ?? {}) });
/** The same settings once more, with a seed that no version has had, not even one since removed. */
const another = () => {
  const { last = 0, versions } = app.entry;
  app.asked = itsSettings();
  start(version().asked?.effort ?? "full", Math.max(last, ...versions.map((v) => Math.max(v.number, v.asked?.seed ?? 0))), true);
};
const changeSettings = () => {
  if (app.basis !== app.number) Object.assign(app, { asked: itsSettings(), basis: app.number });
  go("picture");
};
const isArt = () => app.asked.style === "art";
/** The styles that are for faces only. */
const isPortrait = () => app.asked.style !== "clean";

/** Each poster as a button that shows its colors. */
const posters = (value, set, look) => h("div", { class: "posters", role: "group", "aria-label": "poster" }, Object.entries(app.state.palettes).map(([name, colors]) =>
  h("button", { id: `poster-${name}`, "aria-pressed": String(name === value), onclick: () => set(name),
    onpointerenter: (e) => mouse(e) && look?.(name), onpointerleave: () => look?.(null) },
    h("span", { class: "swatches", "aria-hidden": "true" }, colors.map((c) => h("i", { style: `background:${c}` }))), name)));

/** The poster an emblem is colored as, as long as no color of it was changed by hand. */
const posterOf = (layers) => Object.keys(app.state.palettes).find((name) => layers.every((v) => app.state.palettes[name].includes(hex(v.color))));

/** The same shapes in the colors of another poster. */
function repaint(name) {
  if (name !== posterOf(settled())) change(inPoster(name));
}

function inPoster(name) {
  const from = app.state.palettes[posterOf(settled())], to = app.state.palettes[name];
  return settled().map((v) => ({ ...v, color: parts(to[from.indexOf(hex(v.color))]) }));
}

const tryPoster = (name) => app.screen === "emblem" && !app.build && preview(name && name !== posterOf(settled()) ? inPoster(name) : null);

const boxCounts = () => !isPortrait() && ["auto", "photo"].includes(app.asked.kind);
const LEAST_BOX = 0.08;

/** Move the crop by shares of itself, and zoom about a point of it. */
function moveCrop(dx, dy, zoom = 1, x = 0.5, y = 0.5) {
  const { entry, asked: { crop: c } } = app, short = Math.min(entry.width, entry.height), side = clamp(c.side * zoom, 0.1, 1);
  app.asked.crop = {
    side,
    left: clamp(c.left + dx * c.side + (c.side - side) * x, 0, entry.width / short - side),
    top: clamp(c.top + dy * c.side + (c.side - side) * y, 0, entry.height / short - side),
  };
}

const cropButtons = () => h("div", { class: "acts tight" }, [
  ["+", 0, 0, 0.9], ["\u2212", 0, 0, 1 / 0.9], ["\u2190", -0.05, 0], ["\u2192", 0.05, 0], ["\u2191", 0, -0.05], ["\u2193", 0, 0.05],
].map(([name, dx, dy, zoom], i) => h("button", {
  class: "act", id: `crop-${i}`, "aria-label": ["closer", "wider", "move left", "move right", "move up", "move down"][i],
  onclick: () => { moveCrop(dx, dy, zoom); drawStage(); },
}, name)));

// The draft: what the engine sees, and what it would aim for, kept in step with the settings

let drafts = new Map(); // by what they were made from, so going back is immediate
let soon, looking = false;

const wishKey = () => JSON.stringify([app.entry.id, wish()]);

function see(wait = 160) {
  clearTimeout(soon);
  const known = drafts.get(wishKey());
  if (known) app.look = known;
  showDraft();
  if (!known) soon = setTimeout(seeNow, wait);
}

async function seeNow() {
  if (looking || app.screen !== "picture" || !app.entry) return;
  const key = wishKey(), { id } = app.entry, known = drafts;
  looking = true;
  const got = await ask("POST", `/api/emblems/${id}/look`, wish()).catch((error) => (error.away ? { busy: true } : { wrong: error.message }));
  looking = false;
  if (!got.busy) {
    known.set(key, { ...got, key });
    if (known.size > 60) known.delete(known.keys().next().value);
  }
  if (app.screen === "picture" && app.entry) see(got.busy ? 3000 : 0);
}

/** Bring the draft and what was found up to date, without touching anything else on the screen. */
function showDraft() {
  const now = app.look, fresh = now?.key === wishKey(), found = $("#found"), over = $("#draft");
  if (!found || !over) return;
  over.classList.toggle("stale", !fresh);
  if (now?.draft && over.dataset.key !== now.key) {
    over.dataset.key = now.key;
    over.querySelector("img").src = now.draft;
  }
  over.hidden = !now?.draft;
  $("#peel").hidden = over.hidden;
  $("#lines").replaceChildren(...(fresh && now.lines ? ["under", ""].map((c) =>
    s("path", { class: c, d: now.lines.map((l) => `M${l.map((p) => p.join(" ")).join("L")}Z`).join("") })) : []));
  const what = !now ? "looking" : now.wrong ?? { face: "a face", photo: "one subject", drawing: "a drawing", scene: "a scene, used whole" }[now.kind];
  const see_ = h("span", {}, [what, now?.glasses && "glasses"].filter(Boolean).join(", "));
  // Only spoken of where there is one, or was one until it was taken off.
  const lip = isArt() && now?.kind === "face" && (now.mustache || app.asked.mustache === false) && h("button", {
    class: "act", id: "mustache", "aria-pressed": String(now.mustache), onclick: () => {
      app.asked.mustache = now.mustache ? false : null;
      see(0);
    },
  }, "mustache");
  // The letters can be left out, if a pattern was taken for writing.
  const writes = !isPortrait() && now && (now.writing || !app.asked.letters) && h("button", {
    class: "act", id: "writing", "aria-pressed": String(app.asked.letters), onclick: () => {
      app.asked.letters = !app.asked.letters;
      see(0);
    },
  }, now.writing ? `writing: ${now.writing}` : "writing");
  const active = document.activeElement?.id, offered = ways();
  if (fresh && offered.length !== $("#ways").childElementCount) $("#ways").replaceChildren(...offered);
  found.replaceChildren(h("span", { class: "k" }, "found"), see_, ...(lip ? [lip] : []), ...(writes ? [writes] : []));
  if (active === "mustache" || active === "writing") $(`#${active}`)?.focus();
}

function pictureScreen() {
  const a = app.asked, set = (key) => (v) => (a[key] = v);
  const reset = (name, change) => h("button", { class: "act", id: "reset", onclick: () => { change(); draw(); } }, name);
  return [shelf(), [
    failure(),
    h("div", { class: "group" }, h("h1", {}, "Frame it"),
      pick("tool", Object.keys(TOOLS).map((t) => [t, t]), app.tool, (v) => (app.tool = v)),
      h("p", { class: "note" }, app.tool === "subject" && isPortrait() ? `The ${a.style} style finds the face by itself. A box is for the clean style.` : app.tool === "subject" && !boxCounts() ? `A box is for a photograph with one subject. Set shows to object to use it; it is set to ${kindName(a.kind)}.` : app.tool === "mark" && isArt() ? `${TOOLS.mark} Tap the upper lip if a mustache was missed.` : TOOLS[app.tool]),
      app.tool === "crop" && cropButtons(),
      app.tool === "crop" && reset("reset the crop", () => (a.crop = { ...app.entry.start })),
      app.tool === "mark" && a.spots.length > 0 && reset(`clear ${plural(a.spots.length, "mark")}`, () => (a.spots = [])),
      app.tool === "subject" && a.box && reset("clear the box", () => (a.box = null))),
    h("div", { class: "group" }, h("h2", {}, "Build it"),
      h("div", { id: "found", class: "row" }),
      h("div", { id: "ways" }, ...ways()),
      pick("style", [["clean", "clean"], ["cartoon", "cartoon"], ["art", "art"]], a.style, set("style")),
      a.style === "cartoon" && h("p", { class: "note" }, "For faces: whole, plain parts and larger features. Leave the hair and the shoulders in."),
      isArt() && h("p", { class: "note" }, "For faces: light and shadow in the colors of a poster. Crop close to the face. It takes a minute or two."),
      isArt() && posters(a.palette, (name) => { a.palette = name; draw(); }),
      slider("layers", "layers", 8, 32, 1, String),
      !isPortrait() && a.kind !== "face" && slider("detail", "detail", 0, 1, 0.1, (v) => (v < 0.35 ? "bold" : v > 0.65 ? "fine" : "even")),
      // One color is no emblem, so the slider's first two places both mean "choose for me".
      !isArt() && slider("colors", "colors", 1, 12, 1, (v) => (v < 2 ? "auto" : String(v))),
      !isPortrait() && pick("shows", [["auto", "auto"], ...KINDS], a.kind, set("kind")),
      !isPortrait() && a.kind !== "face" && pick("halves", [["auto", null], ["match", true], ["as is", false]], a.mirror, set("mirror"))),
    finderNote(),
    h("div", { class: "group" },
      h("button", { class: "act main", id: "build", disabled: Boolean(app.build), onclick: () => start("full") }, app.build ? "building" : "build"),
      h("div", { class: "acts" },
        h("button", { class: "act", id: "quick", disabled: Boolean(app.build), onclick: () => start("quick") }, "quick look"))),
    h("div", { class: "group" }, h("button", { class: "act", id: "remove", onclick: removeSheet }, "remove this picture")),
  ]];
}

const share = (v) => `${v * 100}%`;
const placeBox = ([l, t, r, b]) => `left:${share(l)};top:${share(t)};width:${share(r - l)};height:${share(b - t)}`;
const between = (a, b) => [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1])];

/** Whether a place is on the upper lip of the face that was found. */
function onUpperLip(x, y) {
  const lips = isArt() && app.look?.key === wishKey() && app.look.lines?.at(-1);
  if (!lips) return false;
  const xs = lips.map((p) => p[0]), top = Math.min(...lips.map((p) => p[1])), left = Math.min(...xs), wide = Math.max(...xs) - left;
  return x > left && x < left + wide && y < top + 0.08 * wide && y > top - 0.4 * wide;
}

function addMark(x, y) {
  if (onUpperLip(x, y) && !app.look.mustache) {
    app.asked.mustache = true;
    say("A mustache, then.");
    return see(0);
  }
  if (app.asked.spots.length >= 12) return say("Twelve marks is the most.");
  app.asked.spots.push({ x, y, radius: 0.08 });
  draw();
}

function pictureStage(stage, side) {
  const { size } = table(side), { entry, asked, tool } = app;
  const short = Math.min(entry.width, entry.height);
  const image = h("img", { src: `/api/emblems/${entry.id}/picture`, alt: "", draggable: "false" });
  const cross = h("div", { class: "aim" }), aim = app.aim ??= [0.5, 0.5];
  const box = h("div", { class: "box", hidden: !asked.box });
  const frame = h("div", {
    class: `window ${tool === "crop" ? "moving" : "marking"}`, style: square(side), id: "window", tabindex: 0, role: "group",
    "aria-label": `the picture. ${{
      crop: "Arrow keys move it, plus and minus zoom.", mark: "Arrow keys move the cross, enter marks the place.",
      subject: "Arrow keys move the box, with shift they size it.",
    }[tool]}`,
  }, image, s("svg", { id: "lines", viewBox: "0 0 1 1", "aria-hidden": "true" }),
  h("div", { id: "draft", hidden: true }, h("img", { alt: "", draggable: "false" })), box, tool === "mark" && cross, asked.spots.map((p, i) => h("button", {
    class: "ring", "aria-label": `remove mark ${i + 1}`, disabled: tool !== "mark",
    style: `left:${share(p.x)};top:${share(p.y)};width:${share(p.radius * 2)};height:${share(p.radius * 2)}`,
    onclick: () => { asked.spots.splice(i, 1); draw(); },
  }, h("b", {}, i + 1))));
  const lay = () => {
    const { left, top, side: zoom } = asked.crop, scale = size / zoom;
    image.style.width = `${(entry.width / short) * scale}px`;
    image.style.transform = `translate(${-left * scale}px, ${-top * scale}px)`;
    cross.style.cssText = `left:${share(aim[0])};top:${share(aim[1])}`;
    box.hidden = !asked.box;
    if (asked.box) box.style.cssText = placeBox(asked.box);
    if ($("#draft")) see();
  };
  const where = (e) => {
    const b = frame.getBoundingClientRect();
    return [clamp((e.clientX - b.left) / b.width, 0, 1), clamp((e.clientY - b.top) / b.height, 0, 1)];
  };

  const down = new Map();
  let from = [0, 0], tap = false;
  frame.onpointerdown = (e) => {
    if (e.button || e.target.closest("button")) return;
    from = where(e);
    tap = !down.size;
    down.set(e.pointerId, from);
    frame.setPointerCapture(e.pointerId);
  };
  frame.onpointermove = (e) => {
    const before = down.get(e.pointerId);
    if (!before) return;
    const now = where(e);
    if (tap && Math.hypot(now[0] - from[0], now[1] - from[1]) * size < 4) return;
    tap = false;
    if (tool === "crop") {
      const other = [...down].find(([id]) => id !== e.pointerId)?.[1];
      const gap = (p) => Math.max(0.02, Math.hypot(p[0] - other[0], p[1] - other[1]));
      if (other) moveCrop(0, 0, gap(before) / gap(now), ...other);
      else moveCrop(before[0] - now[0], before[1] - now[1]);
    } else if (tool === "subject" && Math.hypot(now[0] - from[0], now[1] - from[1]) > 0.02) asked.box = between(from, now);
    down.set(e.pointerId, now);
    lay();
  };
  frame.onpointerup = frame.onpointercancel = (e) => {
    if (!down.delete(e.pointerId) || e.type !== "pointerup") return;
    const at = where(e);
    if (tool === "mark") return addMark(...at);
    if (tool === "crop" && tap) peel.to(e);
    if (tool !== "subject") return;
    const tapped = Math.hypot(at[0] - from[0], at[1] - from[1]) <= 0.02;
    if (tapped && !app.corner) {
      app.corner = at;
      return say("Now tap the opposite corner.");
    }
    if (tapped) asked.box = between(app.corner, at);
    app.corner = null;
    const b = asked.box;
    if (b && Math.min(b[2] - b[0], b[3] - b[1]) < LEAST_BOX) {
      asked.box = null;
      say("That box is too small.");
    }
    draw();
  };
  frame.addEventListener("wheel", (e) => {
    if (tool !== "crop") return;
    e.preventDefault();
    moveCrop(0, 0, Math.exp(e.deltaY * 0.0012), ...where(e));
    lay();
  }, { passive: false });
  frame.onkeydown = (e) => {
    if (e.target !== frame) return;
    const [dx, dy] = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key] ?? [];
    const zoom = { "+": 0.95, "=": 0.95, "-": 1 / 0.95 }[e.key];
    if (tool === "crop" && (dx !== undefined || zoom)) moveCrop((dx ?? 0) * 0.02, (dy ?? 0) * 0.02, zoom);
    else if (tool === "mark" && dx !== undefined) app.aim = [aim[0], aim[1]] = [clamp(aim[0] + dx * 0.02, 0, 1), clamp(aim[1] + dy * 0.02, 0, 1)];
    else if (tool === "mark" && (e.key === "Enter" || e.key === " ")) addMark(...aim);
    else if (tool === "subject" && dx !== undefined) {
      const [l, t, r, b] = asked.box ?? [0.2, 0.2, 0.8, 0.8], x = dx * 0.02, y = dy * 0.02;
      const next = e.shiftKey ? [l, t, r + x, b + y] : [l + x, t + y, r + x, b + y];
      if (Math.min(...next) >= 0 && Math.max(...next) <= 1 && Math.min(next[2] - next[0], next[3] - next[1]) >= LEAST_BOX) asked.box = next;
    } else return;
    lay();
    e.preventDefault();
    e.stopPropagation();
  };
  lay();
  const peel = splitter(side, "peel", "how much of the picture to show beside the draft", (v) => ($("#draft").style.clipPath = `inset(0 0 0 ${v * 100}%)`));
  stage.replaceChildren(rulers(side), frame, peel);
  peel.set(app.peel);
  see();
}

// Emblem

function compare() {
  app.part = null;
  app.compare = app.compare === "none" ? "picture" : "none";
  draw();
}

/** The picture as it was cropped for this version, to fill a square of the given size. */
function sourceImage(size, unit = "px") {
  const { entry } = app, crop = (app.build ? app.asked : (version()?.asked ?? app.asked)).crop ?? { ...entry.start };
  const wide = entry.width / Math.min(entry.width, entry.height), scale = size / crop.side, out = (v) => `${v * scale}${unit}`;
  return h("img", { src: `/api/emblems/${entry.id}/picture`, alt: "", draggable: "false", style: `position:absolute;max-width:none;width:${out(wide)};left:${out(-crop.left)};top:${out(-crop.top)}` });
}

/** A handle across the square, with something to show on each side of it. */
function splitter(side, key, label, showing) {
  const { m, size } = table(side);
  const handle = h("div", {
    class: `split ${key}`, id: key, tabindex: 0, role: "slider", "aria-label": label,
    "aria-valuemin": 0, "aria-valuemax": 100, style: `top:${m}px;height:${size}px`,
  });
  handle.set = (v) => {
    app[key] = clamp(v, 0, 1);
    handle.style.left = `${m + size * app[key]}px`;
    handle.setAttribute("aria-valuenow", Math.round(app[key] * 100));
    showing(app[key]);
  };
  handle.to = (e) => handle.set((e.clientX - $("#stage").getBoundingClientRect().left - m) / size);
  handle.onpointerdown = (e) => e.isPrimary && handle.setPointerCapture(e.pointerId);
  handle.onpointermove = (e) => handle.hasPointerCapture(e.pointerId) && handle.to(e);
  handle.onkeydown = (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    handle.set(app[key] + (e.key === "ArrowLeft" ? -0.05 : 0.05));
    e.preventDefault();
    e.stopPropagation();
  };
  return handle;
}

function comparison(side) {
  const { size } = table(side), { entry } = app;
  const other = entry.versions.find((v) => v.number === app.compare);
  const over = h("div", { class: "window", style: square(side) }, other
    ? emblem(other.layers, { style: `position:absolute;left:0;top:0;width:${size}px;height:${size}px` })
    : sourceImage(size));
  const handle = splitter(side, "split", "how much of the other to show", (v) => (over.style.width = `${size * v}px`));
  over.onclick = $("#stage").onclick = (e) => e.target !== handle && handle.to(e);
  handle.set(app.split);
  return [over, handle];
}

const keyOf = (v) => v.color.map(Math.round).join();
const parts = (text) => [1, 3, 5].map((p) => parseInt(text.slice(p, p + 2), 16));
const hex = (c) => `#${c.map((v) => v.toString(16).padStart(2, "0")).join("")}`;
/** Each color once, lettered in the order the guide letters them. */
const colorsOf = (layers) => [...new Set(layers.map(keyOf))].map((key, i) => ({
  key, name: String.fromCharCode(65 + i), color: key.split(",").map(Number),
}));

function keep(layers, held = app.held) {
  app.undo.push({ edit: app.edit, held: app.held });
  app.edit = layers;
  app.held = Math.min(held, layers.length);
}

function change(layers, held) {
  keep(layers, held);
  draw();
}

function undo() {
  if (!app.undo.length) return;
  Object.assign(app, app.undo.pop(), { part: null });
  draw();
}

const removeHeld = () => change(settled().filter((_, i) => i !== app.held - 1));

function moveHeld(by) {
  const next = [...settled()], [v] = next.splice(app.held - 1, 1), to = app.held + by;
  next.splice(to - 1, 0, v);
  change(next, to);
}

/** Save the changes, if there are any, as a version of their own. False if that failed. */
let saving = null;
const saveEdit = () => (saving ??= save().finally(() => (saving = null)));

/** The same, with whatever is changed while that is on its way. */
async function saveAll() {
  while (app.edit) if (!(await saveEdit())) return false;
  return true;
}

async function save() {
  const { edit: sent, entry } = app;
  if (!sent) return true;
  let saved;
  try {
    saved = await ask("POST", `/api/emblems/${entry.id}/${app.number}`, { layers: sent, palette: posterOf(sent) });
  } catch (error) {
    say(`Not saved. ${error.message}`);
    return false;
  }
  entry.versions.push(saved);
  if (app.edit === sent) Object.assign(app, { edit: null, undo: [] });
  else {
    // Changed again in the meantime: that is now a change of the version just saved.
    const at = app.undo.findIndex((u) => u.edit === sent);
    app.edit = settled();
    app.undo = at < 0 ? [{ edit: null, held: app.held }] : app.undo.slice(at);
    app.undo[0].edit = null;
  }
  if (app.basis === app.number) app.basis = saved.number;
  app.number = saved.number;
  if (isArt()) app.asked.palette = saved.asked.palette;
  say(`Saved as version ${saved.number}.`);
  draw();
  return true;
}

async function show(number) {
  if (!(await saveAll())) return;
  Object.assign(app, { number, edit: null, undo: [], held: 0, part: null });
  if (app.compare === number) app.compare = "none";
  draw();
}

const tintHead = (name) => h("div", { class: "tint head" }, h("h2", {}, name), h("div", { class: "rgb" }, ["red", "green", "blue"].map((c) => h("span", {}, c))));

function tint({ key, name, color }) {
  const inColor = (next) => settled().map((v) => (keyOf(v) === key ? { ...v, color: next } : v));
  const recolor = (next) => {
    keep(inColor(next));
    drawSoon();
  };
  return h("div", { class: "tint" }, h("b", { class: "mono" }, name),
    h("input", { type: "color", id: `tint-${name}`, "aria-label": `color ${name}`, value: hex(color),
      oninput: (e) => preview(inColor(parts(e.target.value))),
      onchange: (e) => recolor(parts(e.target.value)) }),
    h("div", { class: "rgb" }, ["red", "green", "blue"].map((part, j) => h("input", {
      type: "number", class: "num", id: `tint-${name}-${part}`, "aria-label": `color ${name}, ${part}`, min: 0, max: 255, value: color[j],
      onchange: (e) => recolor(color.map((x, k) => (k === j ? clamp(Math.round(Number(e.target.value)), 0, 255) : x))),
    }))));
}

const PART_SIZES = [["small", 0.1], ["medium", 0.18], ["large", 0.28]];

function choosePart() {
  Object.assign(app, { part: { x: 0.5, y: 0.5, radius: 0.18, ...(app.ring ?? version().part) }, held: 0, compare: "none" });
  draw();
  $("#part").focus({ preventScroll: true });
  if (narrow()) scrollTo(0, 0);
}

function leavePart() {
  app.part = null;
  draw();
  document.getElementById("choose-part")?.focus({ preventScroll: true });
}

/** Another try at the part this version differs in, from the version it was drawn from. */
const partAgain = () => redraw(version().part, version().from);
const canTryPart = () => version().part && !app.edit && app.entry.versions.some((v) => v.number === version().from);

function emblemScreen() {
  const all = layersNow(), { entry } = app;
  const source = h("li", { class: "plate" }, h("button", {
    id: "source", "aria-pressed": String(app.compare === "picture"), disabled: Boolean(app.build), onclick: compare,
  }, h("div", { class: "none" }, sourceImage(100, "%")), h("span", {}, "picture"), h("span", { class: "soft" }, app.compare === "picture" ? "comparing" : "compare")));
  const side = h("ul", { class: "plates" }, source, entry.versions.toReversed().map((w) => h("li", { class: "plate" },
    h("button", { id: `version-${w.number}`, "aria-current": w.number === app.number && !app.build ? "true" : null, disabled: Boolean(app.build), onclick: () => show(w.number) },
      emblem(w.layers), h("span", {}, `version ${w.number}`),
      h("span", { class: "soft" }, `${plural(w.layers.length, "layer")}${w.from ? `, from ${w.from}` : ""}`)))));
  if (app.build) {
    return [side, h("div", { class: "group" }, h("h1", {}, "Building"),
      h("div", { class: "row" }, h("progress", { id: "progress", max: 1, value: app.build.done, "aria-label": "build" }),
        h("span", { class: "v", id: "percent" }, howFar())),
      h("p", { class: "note" }, "The best so far. It keeps changing until the end."),
      h("button", { class: "act", id: "stop", onclick: attempt(() => ask("DELETE", `/api/jobs/${app.build.id}`)) }, "stop"))];
  }
  if (app.part) {
    return [side, h("div", { class: "group" }, h("h1", {}, "Redraw a part"),
      h("p", { class: "note" }, "Put the ring around what came out wrong, all of it. That part is drawn again, and the rest stays nearly as it is. It takes about half a minute."),
      pick("size", PART_SIZES, app.part.radius, (radius) => (app.part.radius = radius)),
      h("button", { class: "act main", id: "redraw", onclick: () => redraw(app.part) }, "redraw it"),
      h("div", { class: "acts" }, h("button", { class: "act", id: "leave-part", onclick: leavePart }, "never mind")))];
  }
  const colors = colorsOf(all), held = all[app.held - 1], style = version().asked?.style ?? "clean", art = style === "art";
  const others = entry.versions.filter((w) => w.number !== app.number).filter((w, i, all) => i >= all.length - 2 || w.number === app.compare);
  const file = (form, name) => h("a", { class: "act", id: `save-${form}`, href: `/api/emblems/${entry.id}/${app.number}.${form}`, download: `${entry.name}-${app.number}.${form}` }, name);
  return [side, [
    failure(),
    app.edit && h("div", { class: "group" }, h("h2", {}, "Changed, not saved"), h("div", { class: "acts" },
      h("button", { class: "act", id: "save", onclick: saveEdit }, "save as a new version"),
      h("button", { class: "act", id: "undo", onclick: undo }, "undo"))),
    held
      ? h("div", { class: "group" }, h("h1", {}, `Layer ${app.held}, ${shapeName(held.shape)}`),
        places(held), tintHead("color"), tint(colors.find((c) => c.key === keyOf(held))),
        h("p", { class: "note" }, "Drag the layer on the table, or its corners and the stalk above it. A new color applies to every layer that shares it."),
        h("div", { class: "acts" },
          h("button", { class: "act", id: "take", disabled: all.length < 2, onclick: removeHeld }, "remove"),
          h("button", { class: "act", id: "lower", disabled: app.held < 2, onclick: () => moveHeld(-1) }, "lower"),
          h("button", { class: "act", id: "raise", disabled: app.held === all.length, onclick: () => moveHeld(1) }, "raise"),
          h("button", { class: "act", id: "let-go", onclick: () => hold(0) }, "let go")))
      : [
        h("div", { class: "group" }, h("h1", {}, `${all.length} of 32 layers, ${plural(colors.length, "color")}`),
          h("div", { class: "sizes" }, [96, 48].map((n) => h("figure", {}, emblem(all, { width: n, height: n }), h("figcaption", {}, `${n} px`)))),
          h("button", { class: "act main", id: "guide", onclick: () => go("guide") }, ["place it in the game", "carry on with the guide", "look through the guide"][version().done.length === all.length ? 2 : Number(version().done.length > 0)]),
          h("div", { class: "acts" }, h("button", { class: "act", id: "another", onclick: another }, "build another version"),
            !art && h("button", { class: "act", id: "choose-part", onclick: choosePart }, "redraw a part"),
            !art && canTryPart() && h("button", { class: "act", id: "part-again", onclick: partAgain }, "try that part again"),
            h("button", { class: "act", id: "again", onclick: changeSettings }, "change the settings"),
            !calm.matches && h("button", { class: "act", id: "play", onclick: assemble }, "watch it come together"))),
        art && posterOf(all) && h("div", { class: "group" }, h("h2", {}, "Poster"), posters(posterOf(all), repaint, tryPoster)),
        h("div", { class: "group" }, h("h2", {}, art ? "Drawn as art" : style === "cartoon" ? "Drawn as a cartoon" : `Drawn as ${kindName(version().kind) === "object" ? "an" : "a"} ${kindName(version().kind)}`),
          h("p", { class: "note" }, "Build it as something else. This version stays."),
          h("div", { class: "acts" },
            version().kind === "face" && ["cartoon", "art"].filter((other) => other !== style).map((other) =>
              h("button", { class: "act", id: `as-${other}`, disabled: Boolean(app.build), onclick: () => buildAs("face", other) }, other)),
            KINDS.filter(([, v]) => style !== "clean" || v !== version().kind).map(([name, v]) =>
              h("button", { class: "act", id: `as-${v}`, disabled: Boolean(app.build), onclick: () => buildAs(v) }, name)))),
        h("div", { class: "group" }, tintHead("Colors"), colors.map(tint))],
    h("div", { class: "group" }, h("h2", {}, "Look closer"),
      pick("compare", [["off", "none"], ["picture", "picture"], ...others.map((w) => [`v ${w.number}`, w.number])], app.compare, (x) => (app.compare = x)),
      pick("grid", [["on", true], ["off", false]], app.grid, setGrid)),
    h("div", { class: "group" }, h("h2", {}, "Keep"), h("div", { class: "acts" },
      !app.edit && [file("html", "guide as a page"), file("png", "png"), file("svg", "svg")],
      entry.versions.length > 1 && h("button", { class: "act", id: "forget", onclick: forget }, `remove version ${app.number}`))),
  ]];
}

function setGrid(on) {
  app.grid = on;
  localStorage.setItem("grid", on ? "on" : "off");
}

const forget = () => sure(`Remove version ${app.number}?`, app.edit ? "It cannot be brought back, and nor can the changes you have not saved." : "It cannot be brought back.", "remove", async () => {
  app.entry = await ask("DELETE", `/api/emblems/${app.entry.id}/${app.number}`);
  app.edit = null;
  show(app.entry.versions.at(-1).number);
});

// Guide

const isDone = (n) => version().done.includes(n);

/** Remember what is placed. If the computer cannot be reached, keep it and try again.
 *  One at a time and always the latest, so quick presses cannot overtake each other. */
function sendDone(v = version(), id = app.entry.id) {
  v.more = true;
  return v.sending ??= (async () => {
    while (v.more) {
      v.more = false;
      v.unsent = await ask("PUT", `/api/emblems/${id}/${v.number}`, { done: v.done }).then(() => false, () => true);
    }
    v.sending = null;
  })();
}

async function setDone(done) {
  const v = version(), before = v.unsent;
  v.done = done.sort((a, b) => a - b);
  draw();
  await sendDone();
  if (v.unsent !== before && app.screen === "guide") draw();
}

function toStep(n) {
  const v = version(), last = v.layers.length;
  app.step = clamp(n, 1, v.done.length === last ? last + 1 : last);
  draw();
  perform();
  $("#tell").textContent = app.step > last ? `all ${last} layers placed` : `layer ${app.step} of ${v.layers.length}, ${v.steps[app.step - 1].shape}`;
}

/** Show the move to make in the game: from the middle, sized, then turned, then put in its place. */
function perform() {
  const v = version()?.layers[app.step - 1], step = version()?.steps[app.step - 1], pieces = $("#stage").querySelectorAll(".piece, .held");
  if (!v || step.whole || calm.matches) return;
  const long = 0.24, own = shapeHalf(v.shape), big = Math.max(...own);
  const first = { ...v, cx: 0.5, cy: 0.5, theta: 0, sx: (long * own[0]) / big, sy: (long * own[1]) / big };
  const sized = { ...first, sx: v.sx, sy: v.sy }, turn = (step.turn * Math.PI) / 180;
  const frames = [[first, 0], [first, 0.12], [sized, 0.4], [{ ...sized, theta: turn }, 0.62], [{ ...v, theta: turn }, 1]];
  for (const p of [...pieces].slice(app.step - 1)) {
    p.animate(frames.map(([w, offset]) => ({ transform: lie(w), offset, easing: "ease-in-out" })), { duration: 1300 });
  }
}

/** The step after this one: the next layer, or one that was passed over, or the end. */
function after(n) {
  const { done, layers } = version(), open = layers.map((_, i) => i + 1).filter((k) => k !== n && !done.includes(k));
  if (n < layers.length && (open.length || done.includes(n))) return n + 1;
  return open[0] ?? layers.length + 1;
}

function doneAndOn() {
  const n = app.step, next = after(n);
  if (n > version().layers.length) return go("emblem");
  if (!isDone(n)) setDone([...version().done, n]);
  toStep(next);
}

const restart = () => sure("Start the guide again?", "Every layer is marked as not placed.", "start again", async () => {
  await setDone([]);
  toStep(1);
}, "carry on");

const finished = () => dialog(h("h2", {}, "Finished"), emblem(version().layers, { class: "big" }), h("div", { class: "acts" }, h("button", { class: "act", onclick: close }, "back to the guide")));

/** Every layer is placed: the square shows the whole emblem, to hold against the television. */
const guideEnd = (v) => h("div", { class: "step" },
  h("header", {}, h("button", { class: "leave", id: "leave", onclick: () => go("emblem") }, "leave"), h("span", { class: "soft state" }, v.unsent && "not saved yet")),
  h("div", { class: "end" }, h("h1", {}, `All ${v.layers.length} layers placed`),
    h("p", { class: "note" }, "The television should now look exactly like the square. If something is off, tap its layer in the strip and check its numbers.")),
  h("div", { class: "bar" },
    h("button", { class: "act", id: "back", onclick: () => toStep(app.step - 1) }, "back"),
    h("button", { class: "act main", id: "done", onclick: doneAndOn }, "to the emblem")),
  h("div", { class: "more" }, h("div", { class: "acts" }, h("button", { class: "act", id: "restart", onclick: restart }, "start again"))));

function guideScreen() {
  const v = version(), count = v.layers.length;
  const left = (mine) => [h("div", { class: "group" }, h("h2", {}, "Finished"), emblem(v.layers, { width: 136, height: 136 })),
    h("div", { class: "group" }, h("h2", {}, "Colors"),
      colors.map((c) => h("div", { class: c === mine ? "row mono mine" : "row mono" }, h("b", {}, c.name), chip(c.color), h("span", {}, c.color.map((x) => String(x).padStart(3, "\u00a0")).join(" ")))))];
  const colors = colorsOf(v.layers), chip = (c) => h("span", { class: "chip", style: `background:${rgb(c)}` });
  if (app.step > count) return [left(), guideEnd(v)];
  const step = v.steps[app.step - 1], { whole } = step;
  const small = (text) => h("small", {}, text);
  const flat = (value) => cells(value) === "0.0";
  const along = (value, more, less) => flat(value) ? small("on the center line") : h("span", {}, `${cells(value)} `, small(value > 0 ? more : less));
  const span = (a, b, more, less) => (a <= 0.05 && b <= 0.05) || (a >= -0.05 && b >= -0.05)
    ? `${cells(a)} to ${cells(b)} ${a + b > 0 ? more : less}` : `${cells(a)} ${a > 0 ? more : less} to ${cells(b)} ${b > 0 ? more : less}`;
  const fact = (name, ...value) => [h("dt", {}, name), h("dd", {}, value)];
  const mine = colors.find((c) => c.name === step.color);
  const missed = v.layers.filter((_, i) => i + 1 < app.step && !isDone(i + 1)).length;
  const next = after(app.step), onward = next > count ? "finish" : next !== app.step + 1 ? `go to layer ${next}` : "next";
  const state = [v.unsent && "not saved yet", missed ? `${missed} missed` : v.done.length === count ? "all placed" : `${v.done.length} placed`].filter(Boolean).join(", ");
  return [
    left(mine),
    h("div", { class: "step" },
      h("header", {}, h("button", { class: "leave", id: "leave", onclick: () => go("emblem") }, "leave"),
        h("span", { class: "count" }, `${app.step} of ${count}`), h("span", { class: "soft state" }, state),
        h("button", { class: "peek", id: "peek", "aria-label": "see it finished", onclick: finished }, emblem(v.layers))),
      h("div", { class: "what" }, h("button", { class: "plain", id: "again", "aria-label": "show the move again", onclick: perform }, shapePlain(step.shape_id)), h("div", {}, h("h1", {}, step.shape),
        h("p", {}, step.copy ? `copy layer ${step.copy}${step.copy_color ? "" : ", then recolor"}` : `Tools, row ${step.row}, place ${step.column}`))),
      h("dl", { class: "facts" },
        fact("color", chip(mine.color), h("span", { class: "triple" }, mine.color.map((x, i) => h("span", {}, h("i", {}, ["red", "green", "blue"][i]), x)))),
        whole
          ? [fact("size", small("fill the whole square, a little past its edges")), fact("turn", small("none")), fact("center", small("in the middle"))]
          : [
            fact(step.turn ? "size, unturned" : "size", h("span", {}, `${cells(step.width)} `, small("wide")), h("span", {}, `${cells(step.height)} `, small("high"))),
            fact("turn", step.turn ? [dial(step.turn), h("span", {}, `${Math.abs(step.turn)}°`), step.flip && h("span", { class: "flip" }, "flip"), small(step.turn > 0 ? "clockwise" : "counterclockwise")] : [small("none"), step.flip && h("span", { class: "flip" }, "flip")]),
            fact("center", flat(step.x) && flat(step.y) ? small("in the middle") : [along(step.x, "right", "left"), along(step.y, "up", "down")])]),
      h("div", { class: "bar" },
        h("button", { class: "act", id: "back", disabled: app.step === 1, onclick: () => toStep(app.step - 1) }, "back"),
        h("button", { class: "act main", id: "done", onclick: doneAndOn }, isDone(app.step) ? onward : "done")),
      h("div", { class: "more" },
        !whole && h("p", {}, h("span", { class: "soft" }, "edges "), `${span(step.left, step.right, "right", "left")}, ${span(step.top, step.bottom, "up", "down")}`,
          h("span", { class: "soft" }, step.free ? "; needs free scale" : "; fixed scale")),
        step.copy > 0 && h("p", { class: "soft" }, `Or take a new one: Tools, row ${step.row}, place ${step.column}.`),
        h("p", { class: "note" }, app.step % CHECK_EVERY === 0
          ? "Compare with the television after this one. It should look exactly like the square."
          : "The square shows how it should look after this layer. Lengths are grid cells from the center lines. The flags mark the edges, the cross marks the center."),
        h("div", { class: "acts" },
          isDone(app.step) && h("button", { class: "act", id: "undone", onclick: () => setDone(v.done.filter((n) => n !== app.step)) }, "not done after all"),
          v.done.length > 0 && h("button", { class: "act", id: "restart", onclick: restart }, "start again")))),
  ];
}

// The same guide may be open on the phone and here.
setInterval(async () => {
  if (app.screen !== "guide" || document.hidden || !app.entry) return;
  const { entry, number } = app, v = version();
  if (v.sending) return;
  if (v.unsent) {
    await sendDone(v, entry.id);
    if (!v.unsent && app.screen === "guide") draw();
    return;
  }
  try {
    const before = v.done.join(), fresh = (await ask("GET", `/api/emblems/${entry.id}`)).versions.find((w) => w.number === number);
    if (!fresh || app.entry !== entry || app.number !== number || v.done.join() !== before || fresh.done.join() === before) return;
    v.done = fresh.done;
    if (app.screen === "guide") draw();
  } catch { /* it is tried again in a moment */ }
}, 4000);

// Dialogs

const sheet = $("#sheet"), close = () => sheet.close();
sheet.onclick = (e) => e.target === sheet && close();

function dialog(...content) {
  if (sheet.open) close();
  sheet.replaceChildren(...content.filter(Boolean));
  sheet.setAttribute("aria-label", sheet.querySelector("h2").textContent);
  sheet.showModal();
}

const sure = (title, text, verb, action, stay = "keep it") => dialog(h("h2", {}, title), h("p", {}, text), h("div", { class: "acts" },
  h("button", { class: "act", onclick: close }, stay),
  h("button", { class: "act", id: "sure", onclick: attempt(async () => { close(); await action(); }) }, verb)));

const removeSheet = () => sure(`Remove ${app.entry.name}?`, "The picture and every version of its emblem are deleted from this computer.", "remove", async () => {
  await ask("DELETE", `/api/emblems/${app.entry.id}`);
  go("", null);
});

const openPhone = attempt(async () => {
  // The phone lands on the guide that is open here, if there is one.
  const { phone, code } = await ask("POST", "/api/phone", { emblem: version() ? app.entry.id : "" });
  app.state.phone = phone;
  phoneCode(phone, code);
});

const shutPhone = attempt(async () => {
  await ask("DELETE", "/api/phone");
  app.state.phone = "";
  close();
  say("Closed to the network.");
});

function phoneSheet() {
  if (app.state.phone) return openPhone();
  dialog(h("h2", {}, "Use the guide on a phone"),
      h("p", {}, "This opens the app to your home network, so a phone on the same Wi-Fi can reach it. Anyone there who has the address can use it. It closes when you say so, or when the app stops."),
      h("div", { class: "acts" }, h("button", { class: "act", onclick: close }, "not now"), h("button", { class: "act", id: "open-phone", onclick: openPhone }, "open it")));
}

function phoneCode(phone, code) {
  const dots = code.flatMap((row, y) => [...row].map((c, x) => (c === "1" ? `M${x} ${y}h1v1h-1z` : ""))).join("");
  dialog(h("h2", {}, "Open on a phone"),
    s("svg", { class: "qr", viewBox: `0 0 ${code.length} ${code.length}`, role: "img", "aria-label": "code for the phone's camera", "shape-rendering": "crispEdges" }, s("path", { d: dots })),
    h("p", {}, "Scan this with the phone's camera, or type the address. The phone must be on the same Wi-Fi."),
    h("code", { class: "url" }, phone),
    h("div", { class: "acts" }, h("button", { class: "act", onclick: close }, "leave it open"), h("button", { class: "act", id: "shut-phone", onclick: shutPhone }, "close it to the network")));
}

const KEYS = [
  ["1 2 3", "picture, emblem, guide"], ["← →", "layer before, layer after"], ["enter", "done, and on to the next layer"],
  ["shift ← ↑ → ↓", "move the layer in hand"], ["delete", "remove the layer in hand"], ["ctrl z", "undo a change"], ["b", "build"], ["n", "build another version"], ["p", "redraw a part"], ["g", "grid on or off"],
  ["c", "compare with the picture"], ["← ↑ → ↓", "move the ring around a part"], ["+ −", "size the ring"], ["esc", "let go of the layer or the ring"], ["?", "this list"],
];
const keysSheet = () => dialog(h("h2", {}, "Keys"), h("dl", {}, KEYS.map(([key, what]) => [h("dt", {}, key), h("dd", {}, what)])),
  h("p", { class: "note" }, "The letters and numbers can be switched off, for speech input or a cat on the keyboard."),
  h("div", { class: "acts" }, h("button", { class: "act", id: "letters", "aria-pressed": String(app.letters), onclick: () => {
    app.letters = !app.letters;
    localStorage.setItem("letters", app.letters ? "on" : "off");
    keysSheet();
  } }, app.letters ? "switch letters off" : "switch letters on"), h("button", { class: "act", onclick: close }, "close")));

// Keys

const inEmblem = () => app.entry && app.screen === "emblem" && !app.build;
const step = (by) => {
  if (app.screen === "guide") toStep(app.step + by);
  else if (inEmblem() && app.part) $("#part").focus({ preventScroll: true });
  else if (inEmblem()) hold(Math.max(1, app.held + by));
};
const PRESS = {
  "?": keysSheet,
  1: () => app.entry && go("picture"),
  2: () => version() && go("emblem"),
  3: () => version() && go("guide"),
  b: () => app.entry && app.screen === "picture" && !app.build && start("full"),
  n: () => inEmblem() && another(),
  p: () => inEmblem() && !app.part && (version().asked?.style ?? "clean") !== "art" && choosePart(),
  g: () => { setGrid(!app.grid); draw(); },
  c: () => inEmblem() && compare(),
  Escape: () => inEmblem() && (app.part ? leavePart() : app.held && hold(0)),
  Delete: () => inEmblem() && app.held && layersNow().length > 1 && removeHeld(),
  Enter: () => app.screen === "guide" && doneAndOn(),
  ArrowLeft: () => step(-1),
  ArrowRight: () => step(1),
};

addEventListener("keydown", (e) => {
  if (sheet.open || e.altKey || e.defaultPrevented) return;
  if (app.drop) return e.key === "Escape" && app.drop();
  const typing = e.target.matches("input"), arrow = e.key.startsWith("Arrow");
  if (typing && (arrow || e.target.type !== "range")) return;
  if ((e.ctrlKey || e.metaKey) && e.key === "z") {
    e.preventDefault();
    return undo();
  }
  const way = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
  if (e.shiftKey && way && inEmblem() && app.held) {
    e.preventDefault();
    return nudge(...way);
  }
  if (e.ctrlKey || e.metaKey || !Object.hasOwn(PRESS, e.key)) return;
  if (e.key.length === 1 && !app.letters && e.key !== "?") return;
  if (e.key === "Enter" && (e.repeat || e.target.closest("button, a"))) return;
  if (arrow) e.preventDefault();
  const inStrip = e.target.closest(".slot");
  PRESS[e.key]();
  if (arrow && inStrip) document.getElementById(`slot-${app.screen === "guide" ? app.step : app.held}`)?.focus();
});

// A key held down on a button would press it again and again.
addEventListener("keydown", (e) => e.repeat && e.key === "Enter" && e.target.closest("button") && e.preventDefault(), true);

addEventListener("hashchange", () => {
  $("#say").textContent = "";
  arrive();
});
addEventListener("beforeunload", (e) => app.edit && e.preventDefault());

attempt(async () => {
  setShapes(await ask("GET", "/api/shapes"));
  await arrive();
})();
