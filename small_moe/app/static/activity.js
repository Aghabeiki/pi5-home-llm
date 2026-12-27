// What the Pi and the engine do: now, in the last hour, request by request, and the cost.
import { chart } from "./chart.js";
import { speed } from "./models.js";
import { onChange, post, readSoFar, store } from "./store.js";
import { $, clock, count, el, facts, gb, lasting, money, rate, setText, short, sure, table, toast } from "./ui.js";

const FEW = 6;                  // requests shown at first
let every = false;

function drawNow(d) {
  const p = d.pi, id = d.models.in_use || d.models.default;
  const list = [["Reading", speed(d, id, "read", "read_s"), "words/s"], ["Writing", speed(d, id, "written", "write_s"), "words/s"],
    ["Temperature", p.temp_c === null ? "–" : p.temp_c.toFixed(0), "°C"], ["Free memory", gb(d.memory.room - (d.memory.experts || 0))]];
  const own = d.requests.filter((r) => (r.model || d.models.default) === id).slice(0, 10);
  const tried = own.reduce((s, r) => s + r.draft_n, 0), right = own.reduce((s, r) => s + r.draft_ok, 0);
  list.push(["Processor load", p.load.toFixed(1), "of " + p.cores]);
  if (tried) list.push(["Good guesses", Math.round(100 * right / tried), "%"]);
  else if (d.experts) list.push(["Parts in memory", d.experts.percent, "%"]);
  for (const box of document.querySelectorAll("[data-now]")) {
    const some = box.closest(".side") ? list.slice(0, 4) : list;
    box.replaceChildren(...facts(some).children);
  }
  const far = readSoFar();
  for (const note of document.querySelectorAll("[data-reading]")) setText(note, far && "Reading now: " + far + ".");
}

function drawPi(p) {
  const parts = [p.model, p.cores + " cores"];
  if (p.mhz !== null) parts.push(p.mhz + " MHz");
  setText($("pi"), parts.join(" · ") + ". Speeds are averages of the last answers of this model.");
}

function drawMemory(m) {
  // the parts of a model with experts are the engine's memory that it can give back
  const experts = m.experts || 0, free = m.room - experts;
  const reserve = Math.max(0, Math.min(m.reserve, free));
  const own = Math.min(m.engine_own, m.total - m.available - experts);
  const items = [
    ["k-other", "Other apps", m.total - m.available - own - experts], ["k-engine", "Engine", own],
    ["k-model", "Model", m.model_resident + experts], ["k-reserve", "Kept free", reserve],
    ["k-free", "Free", Math.max(0, free - reserve)]];
  for (const bar of document.querySelectorAll("[data-memory]")) {
    bar.setAttribute("aria-label", items.map(([, name, v]) => name + " " + gb(v)).join(", "));
    bar.replaceChildren(...items.filter((i) => i[2] > 0).map(([cls, name, v]) => {
      const e = el("div", undefined, cls);
      e.style.flex = v / m.total + " 1 0";
      e.title = name + ": " + gb(v, 2);
      return e;
    }));
  }
  for (const text of document.querySelectorAll("[data-room]")) {
    setText(text, "Model " + gb(m.model_resident + experts) + ", other apps " + gb(items[0][2]) + ", free " + gb(free) + ".");
  }
  $("memory-low").hidden = m.state !== "pressure";
  $("legend").replaceChildren(...items.map(([cls, name, v]) => {
    const li = el("li");
    li.append(el("i", undefined, cls), name + " ", el("b", gb(v, 2)));
    return li;
  }));
}

function drawLayers(shares) {
  $("layers-fold").hidden = !shares;
  $("layers").replaceChildren(...(shares || []).map((v, i) => {
    const li = el("li", undefined, v >= 0.95 ? "k-model" : v <= 0.05 ? "k-card" : "k-part");
    li.title = "Layer " + (i + 1) + ": " + Math.round(100 * v) + " % in memory";
    li.setAttribute("aria-label", li.title);
    return li;
  }));
}

function drawRequests(d) {
  const list = d.requests, m = d.models;
  $("requests-all").hidden = list.length <= FEW;
  $("requests-all").textContent = every ? "Show less" : "Show all (" + list.length + ")";
  $("requests-all").setAttribute("aria-expanded", String(every));
  if (!list.length) {
    $("requests").replaceChildren(el("p", "No requests yet. Ask something in the chat, or connect a program under Settings."));
    return;
  }
  const speedOf = (n, s) => (n > 0 && s > 0 ? rate(n, s) + "/s" : "");
  $("requests").replaceChildren(table(["Model", "Known", "Read", "Wrote", "Took"],
    (every ? list : list.slice(0, FEW)).map((r) => {
      const id = r.model || m.default;
      const [think, who] = (r.think || "").split(", ");
      return [[m.all[id] ? short(m.all[id].name) : id, clock(r.t) + " · " + (r.from === "chat" ? "chat" : "program")
        + (think ? " · thinking " + think + " (" + who + ")" : "")],
        count(r.cached), [count(r.read), speedOf(r.read, r.read_s)],
        [count(r.written), [r.thought ? count(r.thought) + " thought" : "", speedOf(r.written, r.write_s)].filter(Boolean).join(", ")], lasting(r.read_s + r.write_s)];
    }), "requests"));
}

function drawCost(c, demo) {
  if (!c) return;
  $("cost-ask").hidden = c.filled;
  $("cost").hidden = $("cost-zero").hidden = $("cost-note").hidden = !c.filled;
  if (!c.filled) return;
  const row = (name, v) => [name, ...["power", "wear", "both"].map((k) => (v ? money(v[k]) : "–"))];
  $("cost").replaceChildren(table(["In " + c.currency, "Electricity", "Wear", "Together"], [
    row("Last answer", c.last), row("Since " + new Date(c.since * 1000).toLocaleDateString(), c.total),
    row("1 million words read", c.read), row("1 million words written", c.write)]));
  $("cost-note").textContent = count(c.answers) + (c.answers === 1 ? " answer, " : " answers, ") + c.hours.toFixed(c.hours < 10 ? 2 : 1)
    + " hours of work. Only the time the engine works counts, not the Pi at rest.";
  $("cost-zero").disabled = demo;
}

function drawHistory(h) {
  chart($("chart-room"), h.map((p) => [p.t, p.room / 1e9]), "GB");
  chart($("chart-temp"), h.map((p) => [p.t, p.temp_c]), "°C");
  $("history").replaceChildren(table(["Time", "Free memory", "Model in memory", "Temperature"],
    h.map((p) => [clock(p.t), gb(p.room, 2), gb(p.model_resident, 2), p.temp_c === null ? "–" : p.temp_c.toFixed(1) + " °C"]).reverse()));
}

export function drawActivity(d) {
  drawNow(d);
  drawPi(d.pi);
  drawMemory(d.memory);
  const last = d.requests[0];
  setText($("side-last"), last ? "At " + clock(last.t) + ": read " + count(last.read) + " words, wrote " + count(last.written)
    + ", took " + lasting(last.read_s + last.write_s) + "." : "None yet.");
  onChange("layers", d.layers, () => drawLayers(d.layers));
  onChange("cost", [d.cost, d.demo], () => drawCost(d.cost, d.demo));
  // demo times move with the clock; only the values matter there
  onChange("requests", [every, d.demo ? d.requests.length : d.requests], () => drawRequests(d));
  onChange("history", d.demo ? d.history.map((p) => p.room) : d.history, () => drawHistory(d.history));
}

$("requests-all").addEventListener("click", () => {
  every = !every;
  drawActivity(store.data);
});
$("cost-zero").addEventListener("click", async () => {
  if (!await sure("Start from zero?", "The cost counted so far is forgotten.", "Start from zero")) return;
  toast(await post("api/cost/reset") || "Counting from zero.");
});
