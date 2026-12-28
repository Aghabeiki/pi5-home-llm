// The settings: each one is saved as soon as it is changed. Below them the tests of the
// cores and of the Pi, the word lists and the debug log.
import { onChange, post, store } from "./store.js";
import { $, copy, count, el, gb, onChoice, setOptions, setText, table, toast } from "./ui.js";

const fields = [...document.querySelectorAll("#settings [name]")].filter((e) => !e.closest("form"));
const RESTARTS = ["context", "word_list"];
const coresName = (n) => (n ? String(n) : "Auto");

// Tells something in the row of a setting; good news goes away again.
function tellRow(field, text, bad) {
  const row = field.closest(".set");
  let e = row.querySelector(".told");
  if (!e) row.append(e = el("p", undefined, "told"));
  e.setAttribute("role", bad ? "alert" : "status");
  e.classList.toggle("bad", !!bad);
  setText(e, text);
  if (bad) field.setAttribute("aria-invalid", "true");
  else field.removeAttribute("aria-invalid");
  clearTimeout(field.hide);
  if (!bad) field.hide = setTimeout(() => setText(e, ""), 3000);
}

const range = ([low, high]) => low.toLocaleString("en") + " to " + high.toLocaleString("en");

// The value to send, or null if it is not a number inside its limits.
function valueOf(field) {
  if (field.type === "checkbox") return field.checked;
  const text = field.value.trim(), limits = store.data.limits[field.name];
  if (!limits) return text;
  const [low, high, whole] = limits;
  // 2,000 or 2.000 is two thousand where that much is allowed; else a comma is a decimal point
  const thousands = high >= 1000 && /^[1-9]\d{0,2}([.,' ]\d{3})+$/.test(text);
  const number = thousands ? text.replace(/\D/g, "") : text.replace(",", ".");
  if (!/^\d+(\.\d*)?$|^\.\d+$/.test(number)) return null;
  const value = Number(number);
  return value < low || value > high || (whole && value % 1) ? null : value;
}

async function save(field) {
  const value = valueOf(field);
  if (value === null) {
    const [low, high, whole] = store.data.limits[field.name];
    tellRow(field, "Not saved. Please enter a " + (whole ? "whole number" : "number") + " from " + range([low, high]) + ".", true);
    return;
  }
  field.dataset.saving = "1";           // the page does not put the old value back meanwhile
  const problem = await post("api/settings", { [field.name]: value });
  delete field.dataset.saving;
  tellRow(field, problem ? "Not saved. " + problem : RESTARTS.includes(field.name) ? "Saved. The engine starts again." : "Saved.", !!problem);
  drawFields(store.data);
}

function drawFields(d) {
  for (const field of fields) {
    const value = d.settings[field.name];
    if (field.dataset.saving) continue;
    if (field.type === "checkbox") {
      field.checked = value;
    } else if (field.tagName === "SELECT") {
      if (document.activeElement !== field) field.value = String(value);
    } else if (document.activeElement !== field && !field.hasAttribute("aria-invalid")) {
      field.value = value;
    }
  }
}

function drawChoices(d) {
  const m = d.models, info = current(d), now = d.settings.context;
  // a length from before that the model does not offer stays until another one is chosen
  const lengths = info.contexts.some(([n]) => n === now) ? info.contexts
    : [...info.contexts, [now, 0]].sort((a, b) => a[0] - b[0]);
  onChange("contexts", [lengths, now], () => setOptions($("s-context"), lengths.map(([n, bytes]) => [n, count(n) + " words"
    + (bytes ? ", " + (bytes < 1e9 ? Math.round(bytes / 1e7) * 10 + " MB" : gb(bytes)) : "")]), now));
  setText($("context-warning"), info.warnings[now]);
  $("set-expert").hidden = !info.experts && !m.all[m.start].experts;
  for (const e of document.querySelectorAll("[data-limits]")) setText(e, range(d.limits[e.dataset.limits]));
  const w = d.wordlists, chosen = d.settings.word_list;
  onChange("lists", [w.lists, chosen], () => setOptions($("s-list"),
    [["all", "All words"], ...w.lists.map((l) => [l.name, l.name + " (" + count(l.words) + " words)"])], chosen));
}

function drawApi(d) {
  $("api").hidden = !d.api_host;
  setText($("api-url"), d.api_host ? "http://" + d.api_host + ":8080/v1" : "");
  setText($("api-model"), d.models.in_use || d.models.start);
}

// The model the settings are about: the one in use, or the one that will be.
const current = (d) => d.models.all[d.models.in_use || d.models.start];

// ---- cores ----

function drawCores(d) {
  const c = d.cores, r = c.result, out = [];
  $("cores-start").disabled = d.demo || c.running || !["ready", "quiet"].includes(d.engine.state);
  setText($("cores-now"), c.running ? "Running: " + c.progress : "");
  setText($("cores-problem"), c.problem);
  if (r) {
    const cell = (x) => (x ? [x.rate + (x.best ? " ★" : ""), x.runs ? x.runs.join(" and ") : ""] : "–");
    out.push(table(["Cores", "Reading, words/s", "Writing, words/s"],
      r.write.map((w) => [coresName(w.cores), cell(r.read.find((x) => x.cores === w.cores)), cell(w)])));
    out.push(el("p", "★ is the fastest. " + r.notes.join(" "), "hint"));
    $("cores-use").textContent = "Use " + coresName(r.use.read) + " for reading, " + coresName(r.use.write) + " for writing";
  }
  $("cores-result").replaceChildren(...out);
  $("cores-use").hidden = !r;
  $("cores-use").disabled = d.demo;
}

// ---- word lists ----

let listProblem = "", extraShown = false;

function drawScripts(w) {
  const box = $("scripts"), old = [...box.querySelectorAll("input")];
  const ticked = old.length ? old.filter((b) => b.checked).map((b) => b.value) : ["latin"];
  const out = w.scripts.map((s) => {
    const label = el("label"), input = el("input");
    input.type = "checkbox";
    input.value = s.id;
    input.checked = ticked.includes(s.id);
    label.append(input, s.name + " (" + count(s.words) + ")");
    return label;
  });
  if (!out.length) out.push(el("p", w.scanning ? "Reading the word table…" : "Shown when a model is on the card.", "hint"));
  box.replaceChildren(box.querySelector("legend"), ...out);
}

function drawLists(d) {
  const w = d.wordlists, takes = current(d).word_list;
  $("lists").hidden = !takes;
  $("lists-other").hidden = takes;
  onChange("scripts", [w.scripts, w.scanning], () => drawScripts(w));
  $("list-start").disabled = d.demo || w.building || !w.scripts.length;
  let note = w.building ? "Building…" : w.error;
  if (!note && w.last) {
    note = "“" + w.last.name + "” keeps " + count(w.last.words) + " of " + count(w.total) + " words. "
      + (w.last.name === d.settings.word_list ? "It is in use." : "Choose it above to use it.");
  }
  setText($("list-note"), listProblem || note);
  if (!extraShown) $("list-build").elements.extra.value = w.extra;        // once: then it is the user's
  extraShown = true;
}

// ---- test of the Pi ----

function drawTests(d) {
  const t = d.tests, out = t.results.filter((x) => x.error).map((x) => el("p", x.error, "alert bad"));
  $("test-start").disabled = d.demo || t.running;
  setText($("test-now"), t.running ? "Running: " + t.progress : "");
  const rows = (name, ...keys) => t.results.filter((r) => r.test === name && !r.error).map((r) => keys.map((k) => r[k]));
  const numbers = el("div", undefined, "pair");
  const best = (list, i) => list.reduce((a, b) => (b[i] > a[i] ? b : a));
  const add = (title, name, keys, head, tell) => {
    const list = rows(name, ...keys);
    if (!list.length) return;
    const line = el("p", undefined, "hint"), one = el("div");
    line.append(el("b", title + ": "), tell(list));
    out.push(line);
    one.append(el("h3", title), table(head, list));
    numbers.append(one);
  };
  add("Memory", "ram_read", ["threads", "gbs"], ["Cores", "GB/s"],
    (l) => best(l, 1)[1] + " GB/s, best with " + best(l, 1)[0] + " core(s). This limits how fast words are written.");
  add("Writing", "write_q4", ["threads", "gbs", "gmacs"], ["Cores", "GB/s", "Billion sums/s"],
    (l) => best(l, 2)[2] + " billion sums a second, best with " + best(l, 2)[0] + " core(s).");
  add("Reading", "tile_q4", ["kb", "threads", "gmacs"], ["Piece, KB", "Cores", "Billion sums/s"],
    (l) => best(l, 2)[2] + " billion sums a second, best in pieces of " + best(l, 2)[0] + " KB on " + best(l, 2)[1] + " core(s).");
  add("Loading ahead", "prefetch", ["bytes", "gbs"], ["Bytes ahead", "GB/s"],
    (l) => "Best when data is asked for " + best(l, 1)[0] + " bytes early.");
  add("Card", "sd_read", ["kb", "mbs", "ms", "source"], ["Piece, KB", "MB/s", "ms", "From"],
    (l) => l[0][1] + " MB/s; a piece of " + l[0][0] + " KB takes " + l[0][2] + " ms.");
  if (numbers.children.length) {
    const all = el("details");
    all.append(el("summary", "All numbers"), numbers);
    out.push(all);
  }
  $("test-result").replaceChildren(...out);
}

const DEBUG = $("debug-left").textContent.replace(/\s+/g, " ");

export function drawSettings(d) {
  drawChoices(d);
  drawFields(d);
  drawApi(d);
  $("cores").hidden = !current(d).knobs;
  $("cores-other").hidden = current(d).knobs;
  onChange("cores", [d.cores, d.demo, d.engine.state], () => drawCores(d));
  drawLists(d);
  onChange("tests", [d.tests, d.demo], () => drawTests(d));
  if (!$("debug").dataset.saving) $("debug").checked = d.debug.on;
  $("debug").disabled = d.demo;
  setText($("debug-left"), d.debug.on ? "On. It turns itself off in " + Math.ceil(d.debug.left_s / 3600) + " h." : DEBUG);
  setText($("version"), "Version " + d.version);
}

// The number of cores: 0 is automatic.
for (const field of document.querySelectorAll("[data-cores]")) {
  setOptions(field, [0, 1, 2, 3, 4].map((n) => [n, coresName(n)]), 0);
}
for (const field of fields) {
  if (field.tagName === "SELECT") onChoice(field, () => save(field));
  else field.addEventListener("change", () => save(field));
  field.addEventListener("input", () => field.type === "text" && tellRow(field, ""));
}
for (const b of document.querySelectorAll("[data-copy]")) {
  b.addEventListener("click", () => copy($(b.dataset.copy).textContent));
}

// A button that starts something; what goes wrong is told at the bottom of the page.
function starts(id, path, done) {
  $(id).addEventListener("click", async () => {
    $(id).disabled = true;
    const problem = await post(path);
    if (problem || done) toast(problem || done);
    drawCores(store.data);
    drawTests(store.data);
  });
}
starts("cores-start", "api/cores/test");
starts("cores-use", "api/cores/use", "Saved.");
starts("test-start", "api/test/start");

$("debug").addEventListener("change", async (e) => {
  const on = e.target.checked;
  e.target.dataset.saving = "1";
  const problem = await post("api/debug", { on });
  delete e.target.dataset.saving;
  e.target.checked = store.data.debug.on;
  toast(problem || (on ? "The debug log is on." : "The debug log is off."));
});
$("list-build").addEventListener("submit", async (e) => {
  e.preventDefault();
  const scripts = [...$("scripts").querySelectorAll("input:checked")].map((b) => b.value);
  listProblem = await post("api/wordlist/build", { scripts, extra: e.target.elements.extra.value, use: true });
  drawLists(store.data);
});
