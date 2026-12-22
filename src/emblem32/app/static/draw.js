// Emblems, and the measuring table they lie on.
import { s } from "./dom.js";

let shapes = {};
export const setShapes = (all) => (shapes = all);
export const shapeName = (id) => shapes[id].name;

export const rgb = (c) => `rgb(${c.map(Math.round).join(" ")})`;
const place = (v) =>
  `translate(${v.cx * 1000} ${v.cy * 1000}) rotate(${(v.theta * 180) / Math.PI}) scale(${v.flip ? -v.sx : v.sx} ${v.sy})`;

export const layerPath = (v, attrs) =>
  s("path", { d: shapes[v.shape].path, transform: place(v), fill: rgb(v.color), "fill-rule": "evenodd", ...attrs });

export const emblem = (layers, attrs) =>
  s("svg", { viewBox: "0 0 1000 1000", "aria-hidden": "true", ...attrs }, layers.map((v) => layerPath(v)));

/** A layer's shape alone, turned as it will be, as large as the plate allows. */
export function shapeAlone(v, attrs) {
  const big = Math.max(v.sx, v.sy);
  // A sliver still has to be seen, so it is drawn no thinner than a twelfth.
  const size = (n) => Math.max(n / big, 1 / 12) * 0.36;
  const [r, g, b] = v.color;
  const plate = 0.3 * r + 0.59 * g + 0.11 * b > 115 ? "#33332f" : "#a3a59d";
  return s("svg", { viewBox: "0 0 1000 1000", "aria-hidden": "true", ...attrs },
    s("path", { d: "M0 0h1000v1000H0z", fill: plate }),
    layerPath({ ...v, cx: 0.5, cy: 0.5, sx: size(v.sx), sy: size(v.sy) }));
}

/** Where a layer's edges reach, in canvas widths, measured from the drawn outline. */
export function reach(v) {
  const c = Math.cos(v.theta), n = Math.sin(v.theta), w = v.flip ? -v.sx : v.sx;
  let [left, top, right, bottom] = [9, 9, -9, -9];
  for (const [, x, y] of shapes[v.shape].path.matchAll(/(-?\d+),(-?\d+)/g)) {
    const px = (x / 1000) * w, py = (y / 1000) * v.sy;
    const qx = v.cx + px * c - py * n, qy = v.cy + px * n + py * c;
    left = Math.min(left, qx);
    right = Math.max(right, qx);
    top = Math.min(top, qy);
    bottom = Math.max(bottom, qy);
  }
  return { left, right, top, bottom };
}

/** Grid cells from the center line, to a tenth; halves always round up, so two sides agree. */
export const cells = (value) => (Math.round(Math.abs(value) * 10 + 2e-3) / 10).toFixed(1);

/** Where the square lies on its table: flags need more room at the top and left than numbers do. */
export function table(side) {
  const m = side < 520 ? 34 : 40, size = side - m - (side < 520 ? 20 : 26);
  return { m, size, at: (share) => m + size * share };
}

/** Two flags that would touch are pushed apart; their points still mark the edges. */
function apart(a, b, room, side) {
  const short = room - Math.abs(b - a);
  if (short > 0) {
    a -= short / 2;
    b += short / 2;
  }
  const over = Math.max(0, b + room / 2 - side), under = Math.max(0, room / 2 - a);
  return [a - over + under, b - over + under];
}

/** Rulers counted from the center lines, and flags where the held layer's edges meet them. */
export function rulers(side, held) {
  const { m, size, at } = table(side), far = m + size, room = (side - far) / 2 + 2;
  const out = s("svg", { viewBox: `0 0 ${side} ${side}`, "aria-hidden": "true" });
  for (let i = 0; i <= 10; i++) {
    const main = i === 5, long = main ? 8 : 5, p = at(i / 10), label = Math.abs(i - 5);
    out.append(s("path", { class: main ? "tick main" : "tick",
      d: `M${p} ${m}v${-long}M${p} ${far}v${long}M${m} ${p}h${-long}M${far} ${p}h${long}` }),
    s("text", { x: p, y: far + room }, label), s("text", { x: far + room, y: p }, label));
  }
  out.append(s("rect", { class: "frame", x: m - 0.5, y: m - 0.5, width: size + 1, height: size + 1 }));
  if (!held) return out;

  const edge = reach(held), wide = m - 6, tall = 20;
  const across = (share, x) => s("g", { class: "flag" },
    s("path", { d: `M${x - 17} ${m - 8 - tall}h34v${tall}h-34zM${at(share)} ${m}L${x - 7} ${m - 9}h14z` }),
    s("text", { x, y: m - 7 - tall / 2 }, cells((share - 0.5) * 10)));
  const along = (share, y) => s("g", { class: "flag" },
    s("path", { d: `M0 ${y - tall / 2}h${wide}v${tall}h${-wide}zM${m} ${at(share)}L${wide - 1} ${y - 7}v14z` }),
    s("text", { x: wide / 2, y: y + 1 }, cells((share - 0.5) * 10)));
  const inside = (share) => share > -0.005 && share < 1.005;
  const [l, r] = apart(at(edge.left), at(edge.right), 36, side);
  const [t, b] = apart(at(edge.top), at(edge.bottom), tall + 2, side);
  if (inside(edge.left)) out.append(across(edge.left, l));
  if (inside(edge.right)) out.append(across(edge.right, r));
  if (inside(edge.top)) out.append(along(edge.top, t));
  if (inside(edge.bottom)) out.append(along(edge.bottom, b));
  return out;
}

/** The game's grid: each line dark beside light, so it shows on any color. */
export function grid(side, held) {
  const { m, size, at } = table(side);
  const lines = (list, by) => list.map((i) => `M${at(i / 10) + by} ${m}v${size}M${m} ${at(i / 10) + by}h${size}`).join("");
  const out = s("svg", { class: "grid", viewBox: `0 0 ${side} ${side}`, "aria-hidden": "true" });
  for (const [name, list] of [["", [1, 2, 3, 4, 6, 7, 8, 9]], [" main", [5]]]) {
    out.append(s("path", { class: `dark${name}`, d: lines(list, -0.5) }), s("path", { class: `light${name}`, d: lines(list, 0.5) }));
  }
  if (held) {
    // From each flag, a line in to the edge it speaks of; and a cross on the center.
    const e = reach(held), to = (share) => at(Math.min(1, Math.max(0, share))), x = at(held.cx), y = at(held.cy);
    const d = `M${to(e.left)} ${m}V${to(e.bottom)}M${to(e.right)} ${m}V${to(e.bottom)}M${m} ${to(e.top)}H${to(e.right)}M${m} ${to(e.bottom)}H${to(e.right)}`;
    // A small layer would vanish under a cross, so there it stands around the layer instead.
    const wide = (e.right - e.left) * size, tall = (e.bottom - e.top) * size, tiny = Math.min(wide, tall) < 28;
    const a = wide / 2 + 5, b = tall / 2 + 5;
    const cross = tiny
      ? `M${x - a} ${y}h-9M${x + a} ${y}h9M${x} ${y - b}v-9M${x} ${y + b}v9`
      : `M${x - 7} ${y}h14M${x} ${y - 7}v14`;
    out.append(s("path", { class: "reach under", d }), s("path", { class: "reach", d }),
      s("path", { class: "cross under", d: cross }), s("path", { class: "cross", d: cross }));
  }
  return out;
}

/** A shape as the game's own list shows it: not turned, not stretched. */
export function shapePlain(id, attrs) {
  const [w, h] = shapes[id].half;
  return s("svg", { viewBox: "-1060 -1060 2120 2120", "aria-hidden": "true", fill: "currentColor", ...attrs },
    s("path", { d: shapes[id].path, transform: `scale(${w} ${h})`, "fill-rule": "evenodd" }));
}

/** The layers in the square itself, with one held up by a yellow line. */
export function picture(side, layers, held) {
  const { m, size } = table(side);
  const inner = s("svg", { x: m, y: m, width: size, height: size, viewBox: "0 0 1000 1000" },
    s("path", { d: "M0 0h1000v1000H0z" }), layers.map((v) => layerPath(v)));
  if (held) {
    const edge = reach(held), thin = Math.min(edge.right - edge.left, edge.bottom - edge.top) * size < 28 ? " thin" : "";
    inner.append(layerPath(held, { fill: "none", class: `held${thin}` }), layerPath(held, { fill: "none", class: `held top${thin}` }));
  }
  return s("svg", { viewBox: `0 0 ${side} ${side}`, "aria-hidden": "true" }, inner);
}

/** The angle of a turn, as a dial. */
export function dial(turn) {
  const a = ((turn - 90) * Math.PI) / 180, x = 14 + 11 * Math.cos(a), y = 14 + 11 * Math.sin(a);
  return s("svg", { class: "dial", viewBox: "0 0 28 28", "aria-hidden": "true", fill: "none", stroke: "currentColor" },
    s("circle", { cx: 14, cy: 14, r: 12.5, opacity: 0.45 }), s("path", { d: "M14 14V1.5", opacity: 0.45 }),
    s("path", { d: `M14 14L${x} ${y}`, "stroke-width": 3 }));
}
