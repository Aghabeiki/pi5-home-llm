// One line over the last hour, with a pointer that tells the value.
import { el } from "./ui.js";

function svg(tag, attrs, text) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  return e;
}

// Round values around the data: two to five of them.
function ticks(low, high) {
  const step = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50].find((s) => s >= (high - low) / 3) || 100;
  const from = Math.floor(low / step), to = Math.max(Math.ceil(high / step), from + 1);
  return Array.from({ length: to - from + 1 }, (_, i) => (from + i) * step);
}

export function chart(box, points, unit) {
  const list = points.filter((p) => p[1] !== null);
  if (list.length < 2) {
    box.replaceChildren(el("p", "Shown after a minute.", "hint"));
    return;
  }
  const W = Math.max(box.clientWidth, 240), H = 150, L = 38, R = 8, T = 10, B = 22;
  const values = list.map((p) => p[1]), marks = ticks(Math.min(...values), Math.max(...values));
  const low = marks[0], high = marks[marks.length - 1];
  const now = list[list.length - 1][0], span = Math.max(now - list[0][0], 60);
  const x = (t) => L + (W - L - R) * (1 - (now - t) / span);
  const y = (v) => T + (H - T - B) * (high - v) / (high - low);
  const latest = list[list.length - 1][1];
  const root = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Now " + latest.toFixed(1) + " " + unit
    + ", lowest " + Math.min(...values).toFixed(1) + ", highest " + Math.max(...values).toFixed(1) });
  for (const v of marks) {
    root.append(svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "grid" }),
      svg("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(marks[1] - marks[0] < 1 ? 1 : 0)));
  }
  const label = svg("text", { x: W - R, y: H - 4, "text-anchor": "end" });
  const usual = "now " + latest.toFixed(1) + " " + unit;
  label.textContent = usual;
  const cross = svg("line", { y1: T, y2: H - B, class: "cross", visibility: "hidden" });
  const dot = svg("circle", { r: 4.5, visibility: "hidden" });
  root.append(svg("text", { x: L, y: H - 4 }, Math.round(span / 60) + " min ago"),
    svg("path", { class: "line", d: "M" + list.map((p) => x(p[0]).toFixed(1) + " " + y(p[1]).toFixed(1)).join("L") }), cross, dot, label);
  const show = (e) => {
    const r = root.getBoundingClientRect(), px = (e.clientX - r.left) * W / r.width;
    const p = list.reduce((a, b) => (Math.abs(x(b[0]) - px) < Math.abs(x(a[0]) - px) ? b : a));
    cross.setAttribute("x1", x(p[0]));
    cross.setAttribute("x2", x(p[0]));
    dot.setAttribute("cx", x(p[0]));
    dot.setAttribute("cy", y(p[1]));
    for (const mark of [cross, dot]) mark.setAttribute("visibility", "visible");
    label.textContent = Math.round((now - p[0]) / 60) + " min ago: " + p[1].toFixed(unit === "GB" ? 2 : 1) + " " + unit;
  };
  root.addEventListener("pointermove", show);
  root.addEventListener("pointerdown", show);
  root.addEventListener("pointerleave", () => {
    for (const mark of [cross, dot]) mark.setAttribute("visibility", "hidden");
    label.textContent = usual;
  });
  box.replaceChildren(root);
}
