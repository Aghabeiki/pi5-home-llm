"use strict";
const $ = (id) => document.getElementById(id);
const gb = (b) => (b / 1e9).toFixed(2) + " GB";
const gb1 = (b) => (b / 1e9).toFixed(1) + " GB";
const NAMES = {
  ok: "OK", working: "OK", quiet: "Quiet", pressure: "Low", danger: "Very low",
};
const ENGINE = {
  no_model: "No model", converting: "Preparing", starting: "Starting", ready: "Ready", busy: "Answering",
  quiet: "Quiet", restarting: "Restarting",
};
let data = null;
let formLoaded = false;
let messages = [];
let answering = false;
let halt = null;        // stops the running answer

function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}

function table(head, rows) {
  const t = el("table");
  for (const [i, row] of [head, ...rows].entries()) {
    const tr = el("tr");
    for (const v of row) tr.append(el(i ? "td" : "th", v === undefined || v === null ? "–" : String(v)));
    t.append(tr);
  }
  const wrap = el("div", undefined, "scroll");
  wrap.append(t);
  return wrap;
}

function showProblem(text) {
  $("problem").hidden = !text;
  $("problem").textContent = text || "";
}

// onProblem(text): shows an error next to the button instead of at the top of the page
async function post(path, body, onProblem = showProblem) {
  try {
    const r = await fetch(path, {
      method: "POST",
      headers: { "X-Small-Moe": "1", "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    const answer = await r.json();
    if (!r.ok) throw new Error(answer.error || r.status);
    await refresh();
    return answer;
  } catch (e) {
    onProblem("That did not work: " + e.message);
    return null;
  }
}

function drawTiles(d) {
  const m = d.memory, p = d.pi;
  $("version").textContent = d.version;
  $("demo").hidden = !d.demo;
  $("t-engine").textContent = ENGINE[d.engine.state] || d.engine.state;
  $("t-state").textContent = NAMES[m.state] || m.state;
  $("t-room").textContent = gb(m.room);
  $("t-model").textContent = gb(m.model_resident + (m.experts || 0));
  $("t-temp").textContent = p.temp_c === null ? "–" : p.temp_c.toFixed(0) + " °C";
  drawSpeed(d.requests.filter((r) => (r.model || d.models.default) === current(d.models)));
  $("ha").hidden = !d.api_host;
  $("api-model").textContent = current(d.models);
  $("api-url").textContent = d.api_host ? "http://" + d.api_host + ":8080/v1" : "";
  const parts = [p.model, p.cores + " cores"];
  if (p.mhz !== null) parts.push(p.mhz + " MHz");
  parts.push("load " + p.load);
  if (p.throttled) parts.push("slowed down by heat or weak power (code " + p.throttled.toString(16) + ")");
  $("pi").textContent = parts.join(" · ");
}

// Averages of the last answers; only what was measured.
function drawSpeed(requests) {
  const last = requests.slice(0, 10);
  const sum = (key) => last.reduce((s, r) => s + r[key], 0);
  const rate = (words, seconds) => (words > 0 && seconds > 0 ? (words / seconds).toFixed(1) + " /s" : "–");
  $("t-read").textContent = rate(sum("read"), sum("read_s"));
  $("t-write").textContent = rate(sum("written"), sum("write_s"));
  const tried = sum("draft_n");
  $("t-guess").textContent = tried ? Math.round(100 * sum("draft_ok") / tried) + " %" : "–";
}

function drawMemory(m) {
  // experts are the engine's memory that it can give back: shown with the model
  const experts = m.experts || 0, free = m.room - experts;
  const reserve = Math.max(0, Math.min(m.reserve, free));
  const own = Math.min(m.engine_own, m.total - m.available - experts);
  const items = [
    ["k-other", "Other apps", m.total - m.available - own - experts],
    ["k-kept", "Engine", own],
    ["k-move", "Model (can be given back)", m.model_resident + experts],
    ["k-reserve", "Reserve", reserve],
    ["k-free", "Free", Math.max(0, free - reserve)],
  ];
  $("bar").replaceChildren(...items.filter((i) => i[2] > 0).map(([cls, name, v]) => {
    const e = el("div", undefined, cls);
    e.style.flex = v / m.total + " 1 0";
    e.title = name + ": " + gb(v);
    return e;
  }));
  $("legend").replaceChildren(...items.map(([cls, name, v]) => {
    const li = el("li");
    li.append(el("i", undefined, cls), name + " " + gb(v));
    return li;
  }));
}

const blocks = {};          // model: the parts of its row, built once so that the keyboard focus stays
let allModels = false;      // the whole list is shown
let removing = null;        // the model whose removal is being asked about

function modelName(id) {
  const m = data.models;
  id = id || (m && m.default);
  return m && m.all[id] ? m.all[id].name : id;
}

// The model that answers; while there is none, the start model.
const current = (m) => m.in_use || m.start;

// The app's sentence if a model may not fit this Pi with chats of that length.
function showWarning(line, info, words) {
  const text = info.warnings[words] || "";
  line.hidden = !text;
  line.textContent = text;
}

// Text in place; nothing is shown for an empty one.
function setText(e, text) {
  if (e.textContent !== text) e.textContent = text;
  e.hidden = !text;
}

function button(text, click) {
  const b = el("button", text);
  b.type = "button";
  b.addEventListener("click", click);
  return b;
}

// After a button of a row the focus goes to the model's name, as the button may be gone.
function focusRow(id) {
  (blocks[id].root.hidden ? $("m-all") : blocks[id].title).focus();
}

function action(id, path) {
  return async () => {
    if (await post(path, { model: id })) focusRow(id);
  };
}

function ask(id) {
  removing = id;
  drawModels(data);
  blocks[id].no.focus();
}

function makeBlock(id) {
  const b = { root: el("div", undefined, "model"), head: el("h3"), title: el("button", undefined, "name"),
    badges: el("span", undefined, "badges"), where: el("p", undefined, "note where"), bar: el("progress"),
    problem: el("p", undefined, "error"), warn: el("p", undefined, "error"), row: el("div", undefined, "row"),
    more: el("div", undefined, "more"), facts: el("p", undefined, "note"), note: el("p", undefined, "note"),
    box: el("div", undefined, "ask"), question: el("p") };
  b.title.type = "button";
  b.more.id = "more-" + id;
  b.title.setAttribute("aria-controls", b.more.id);
  b.title.addEventListener("click", () => {
    b.open = !b.open;
    drawModels(data);
  });
  b.head.append(b.title, b.badges);
  b.bar.max = 1;
  b.download = button("Download", action(id, "api/model/download"));
  b.stop = button("Stop", action(id, "api/model/stop"));
  b.use = button("Use", action(id, "api/model/use"));
  b.prepare = button("Prepare again", action(id, "api/model/prepare"));
  b.remove = button("Delete", () => ask(id));
  b.row.append(b.download, b.stop, b.use, b.prepare, b.remove);
  b.yes = button("Delete", async () => {
    b.yes.disabled = true;          // stopping the engine may take a moment
    await post("api/model/remove", { model: id });
    b.yes.disabled = false;
    removing = null;
    drawModels(data);
    focusRow(id);
  });
  b.no = button("Cancel", () => {
    removing = null;
    drawModels(data);
    b.remove.focus();
  });
  const answers = el("div", undefined, "row");
  answers.append(b.yes, b.no);
  b.box.append(b.question, answers);
  b.more.append(b.facts, b.note);
  b.root.append(b.head, b.where, b.row, b.bar, b.problem, b.warn, b.more, b.box);
  $("m-list").append(b.root);
  return b;
}

// In a few words where the files of a model are; `reason`: why it cannot be downloaded now.
function whereNow(info, reason) {
  if (info.preparing) return "Preparing…";
  if (info.downloading) {
    if (info.state !== "downloading") return info.state === "verifying" ? "Checking a file…" : "Asking the server…";
    return "Downloading " + Math.floor(100 * info.have / info.download) + " % of " + gb1(info.download)
      + " · " + (info.speed / 1e6).toFixed(1) + " MB/s"
      + (info.eta_s === null ? "" : " · " + Math.ceil(info.eta_s / 60) + " min left");
  }
  if (info.ready) return "On the card · " + gb1(info.on_card);
  if (info.downloaded) return "Downloaded, not prepared · " + gb1(info.on_card);
  const text = info.state === "stopped" ? "Stopped at " + gb1(info.have) + " of " + gb1(info.download)
    : "Not downloaded · " + gb1(info.download);
  return text + (reason ? " · " + reason : "");
}

function drawBadges(b, id, m, low) {
  const list = [];
  if (id === m.in_use) list.push(["In use", "badge use"]);
  if (id === m.start) list.push(["Start model", "badge"]);
  if (low) list.push(["Memory is tight", "badge bad"]);
  const key = JSON.stringify(list);
  if (b.badges.dataset.key === key) return;
  b.badges.dataset.key = key;
  b.badges.replaceChildren(...list.map(([text, cls]) => el("span", text, cls)));
}

// One slim row; a press on the name shows the sizes and the note.
function drawBlock(id, info, m, d) {
  const b = blocks[id] || (blocks[id] = makeBlock(id)), demo = d.demo;
  const used = id === m.in_use, warning = info.warnings[info.context];
  setText(b.title, info.name);
  b.title.setAttribute("aria-expanded", String(!!b.open));
  b.more.hidden = !b.open;
  drawBadges(b, id, m, !!warning);
  setText(b.facts, "Download " + gb1(info.download) + " · on the card " + gb1(info.card) + " · RAM "
    + gb1(info.ram) + (info.experts ? " and about 2 GB or more for its parts" : ""));
  setText(b.note, info.note);
  setText(b.warn, warning && (used || b.open) ? warning : "");
  setText(b.problem, info.problem);
  b.bar.hidden = !info.downloading;
  b.bar.value = info.have / info.download;
  b.bar.setAttribute("aria-label", "Download of " + info.name);

  const missing = !info.downloaded && !info.downloading;
  const partial = info.state === "stopped" || (info.state === "error" && info.on_card > 0);
  const other = Object.entries(m.all).some(([n, x]) => n !== id && x.downloading);
  let reason = "";
  if (missing && info.short) reason = gb1(info.short) + " more room is needed";
  else if (missing && other) reason = "another download is running";
  setText(b.where, whereNow(info, reason) + (used ? " · " + whoAsked(m, d.engine) : ""));
  setText(b.download, partial ? "Go on" : "Download");
  const asking = removing === id;
  b.row.hidden = asking;
  b.download.hidden = !missing;
  b.download.disabled = demo || !!reason;
  b.stop.hidden = !info.downloading;
  b.use.hidden = !info.ready || used;
  b.prepare.hidden = !info.prepare_failed || info.preparing;
  b.remove.hidden = !info.on_card || info.downloading || info.preparing;
  for (const e of [b.stop, b.use, b.prepare, b.remove]) e.disabled = demo;
  for (const e of b.row.children) e.setAttribute("aria-label", e.textContent + " " + info.name);
  b.box.hidden = !asking;
  if (!asking) return;
  let text = "Delete the files of " + info.name + "? This frees " + gb(info.on_card) + ". ";
  if (used) {
    text += "It is in use. Afterwards " + (info.next ? m.all[info.next].name + " answers."
      : "no model answers until you download one.");
  }
  setText(b.question, text.trim());
}

// Who asked for the model in use, and when.
function whoAsked(m, engine) {
  const why = {
    start: "start model", page: "chosen on this page", program: "asked for by a program",
    fallback: { deleted: "the other one was deleted", failed: "the other one did not start" }[m.why]
      || "the start model is not ready",
  }[m.by];
  const at = new Date(m.at * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  return why + ", " + at + (engine.state === "quiet" ? " · not in memory now, loaded at the next question" : "");
}

// Rows for the models of the app's table. Folded: only the one in use, and any that
// is on its way or needs a look.
function drawModels(d) {
  const m = d.models, all = Object.entries(m.all);
  if (removing && !(m.all[removing] || {}).on_card) removing = null;
  const every = allModels || !m.in_use;
  $("m-now").classList.toggle("spoken", !!m.in_use);     // the row shows it, too
  setText($("m-now"), m.in_use ? "In use: " + m.all[m.in_use].name : "No model is in use. Download one below.");
  setText($("m-problem"), m.problem);
  setText($("m-engine"), d.engine.error);
  setText($("m-free"), gb1(m.free) + " free on the card");
  setText($("chat-model"), m.in_use ? "Answers: " + m.all[m.in_use].name : "No model is in use yet.");
  for (const [id, info] of all) {
    drawBlock(id, info, m, d);
    const look = info.downloading || info.preparing || info.problem || removing === id;
    blocks[id].root.hidden = !every && id !== m.in_use && !look;
  }
  $("m-help").hidden = !every;
  $("m-all").hidden = !m.in_use;
  setText($("m-all"), every ? "Show less" : "All models (" + all.length + ")");
  $("m-all").setAttribute("aria-expanded", String(every));
}

// The same below the list of lengths, for the length shown in it.
function drawContextWarning() {
  const m = data.models;
  showWarning($("c-warn"), m.all[current(m)], $("settings").elements.context.value);
}

// The lengths of a chat the model in use can take. A length from before that is
// not in the list stays until another one is picked.
function drawContexts(contexts, now) {
  const list = $("settings").elements.context, picked = Number(list.value) || now;
  const all = contexts.some(([n]) => n === now) ? contexts : [...contexts, [now, 0]].sort((a, b) => a[0] - b[0]);
  list.replaceChildren(...all.map(([n, bytes]) => {
    const o = el("option", n.toLocaleString("en") + " words" + (bytes ? " · about " + Math.round(bytes / 1e7) * 10 + " MB" : ""));
    o.value = n;
    return o;
  }));
  list.value = all.some(([n]) => n === picked) ? picked : now;
}

// Only for a model that keeps the most used of its parts in memory.
function drawExperts(x) {
  $("experts").hidden = !x;
  if (!x) return;
  let text = "Parts of the model in memory: " + x.percent + " % (" + x.ram_mb.toLocaleString("en") + " MB).";
  if (x.last_mb !== null && x.last_mb !== undefined) {
    text += " The last answer read " + Math.round(x.last_mb).toLocaleString("en") + " MB from the card.";
  }
  $("experts").textContent = text;
}

function drawKept(k) {
  $("kept").hidden = !k || !k.on;
  if (!k || !k.on) return;
  let text = "Tool list: none kept yet.";
  if (k.words) {
    const age = k.age_s < 3600 ? Math.round(k.age_s / 60) + " min" : (k.age_s / 3600).toFixed(1) + " h";
    text = "Tool list kept: " + k.words + " words (pieces), " + (k.bytes / 1e6).toFixed(0) + " MB, " + age + " old.";
  }
  if (k.reading) text += " Reading it now.";
  if (k.problem) text = k.problem;
  $("kept").textContent = text;
}

function drawLayers(shares) {
  $("x-none").hidden = !!shares;
  $("x-map").hidden = !shares;
  if (!shares) return;
  $("layers").replaceChildren(...shares.map((v, i) => {
    const where = v >= 0.95 ? "in RAM" : v <= 0.05 ? "on the card" : Math.round(100 * v) + " % in RAM";
    const li = el("li", String(i + 1), v >= 0.95 ? "k-ram" : v <= 0.05 ? "k-card" : "k-part");
    li.title = "Layer " + (i + 1) + ": " + where;
    li.setAttribute("aria-label", li.title);
    return li;
  }));
}

function drawRequests(list) {
  if (!list.length) {
    $("requests").replaceChildren(el("p", "No requests yet.", "note"));
    return;
  }
  const rate = (n, s) => (s > 0 && n > 0 ? (n / s).toFixed(1) : "–");
  $("requests").replaceChildren(table(
    ["Time", "From", "Model", "Thinking", "Read", "Read/s", "Written", "Written/s", "Guesses right"],
    list.map((r) => [new Date(r.t * 1000).toLocaleTimeString(), r.from, modelName(r.model), r.think, r.read, rate(r.read, r.read_s),
      r.thought ? r.written + " (" + r.thought + " thought)" : r.written, rate(r.written, r.write_s), r.draft_n ? Math.round(100 * r.draft_ok / r.draft_n) + " %" : "–"])));
}

// Money values are often far below a cent: two figures that count, never an exponent.
function money(v) {
  if (!(v > 0)) return "0";
  return v.toFixed(Math.min(12, Math.max(2, 1 - Math.floor(Math.log10(v)))));
}

function drawCost(c) {
  if (!c) return;
  $("cost-ask").hidden = c.filled;
  $("cost-shown").hidden = !c.filled;
  if (!c.filled) return;
  const since = new Date(c.since * 1000).toLocaleDateString();
  const row = (name, v) => [name, ...["power", "wear", "both"].map((k) => (v ? money(v[k]) : "–"))];
  $("cost-table").replaceChildren(table(["In " + c.currency, "Electricity", "Wear", "Together"], [
    row("1 million words read", c.read), row("1 million words written", c.write),
    row("Last answer", c.last), row("Everything since " + since, c.total)]));
  const hours = c.hours < 10 ? c.hours.toFixed(2) : c.hours.toFixed(1);
  $("cost-note").textContent = c.answers + " answers, " + hours
    + " hours of work. Only the time the engine works is counted, not the Pi at rest. A word here is a word piece.";
  $("b-zero").disabled = data.demo;
}

// One box for every writing system in the word table; Latin is ticked at first.
function drawScripts(w) {
  const box = $("scripts");
  const ticked = new Set([...box.querySelectorAll("input:checked")].map((b) => b.value));
  const first = !box.querySelector("input");
  const out = [box.querySelector("legend")];
  for (const s of w.scripts) {
    const label = el("label", undefined, "check");
    const input = el("input");
    input.type = "checkbox";
    input.value = s.id;
    input.checked = first ? s.id === "latin" : ticked.has(s.id);
    label.append(input, s.name + " (" + s.words.toLocaleString() + ")");
    out.push(label);
  }
  if (!w.scripts.length) out.push(el("p", w.scanning ? "Reading the word table…" : "Shown when a model is downloaded.", "note"));
  box.replaceChildren(...out);
}

let listShown, buildProblem = "";

function drawLists(w, chosen) {
  const select = $("use-list").elements.word_list;
  // a list that was just put to use is shown, else what the user is choosing now
  const before = chosen !== listShown ? chosen : select.value || chosen;
  listShown = chosen;
  const options = [["all", "All words"], ...w.lists.map((l) => [l.name, l.name + " (" + l.words + " words)"])];
  select.replaceChildren(...options.map(([value, text]) => {
    const o = el("option", text);
    o.value = value;
    return o;
  }));
  select.value = options.some((o) => o[0] === before) ? before : "all";
  drawScripts(w);
  $("b-build").disabled = data.demo || w.building || !w.scripts.length;
  let note = w.building ? "Building…" : w.error;
  if (!note && w.last) {
    note = "Done: “" + w.last.name + "” keeps " + w.last.words + " of " + w.total + " words. "
      + (w.last.name === chosen ? "It is in use now." : "Choose it above to use it.");
    buildProblem = "";
  }
  $("build-note").textContent = buildProblem || note || "";
}

function rows(results, name, ...keys) {
  return results.filter((r) => r.test === name && !r.error).map((r) => keys.map((k) => r[k]));
}

function best(list, value) {
  return list.reduce((a, b) => (b[value] > a[value] ? b : a));
}

function drawCores(c) {
  if (!c) return;
  const name = (n) => (n ? String(n) : "Auto");
  $("b-cores").disabled = data.demo || c.running || !["ready", "quiet"].includes(data.engine.state);
  $("cores-now").textContent = c.running ? "Running: " + c.progress : "";
  $("cores-problem").hidden = !c.problem;
  $("cores-problem").textContent = c.problem;
  const r = c.result, out = [];
  if (r) {
    const cell = (x) => x ? x.rate + (x.runs ? " (" + x.runs.join(" / ") + ")" : "") + (x.best ? " ★" : "") : "–";
    const rows = r.write.map((w) => [name(w.cores), cell(r.read.find((x) => x.cores === w.cores)), cell(w)]);
    out.push(table(["Cores", "Reading, words/s", "Writing, words/s"], rows));
    out.push(el("p", "★ fastest. In brackets: the two runs, when they differ by more than 10 %.", "note"));
    for (const note of r.notes) out.push(el("p", note));
    out.push(el("p", "“Use these” sets reading to " + name(r.use.read) + " and writing to " + name(r.use.write) + "."));
  }
  $("cores-result").replaceChildren(...out);
  $("b-use").hidden = !r;
  $("b-use").disabled = data.demo;
}

function drawDebug(d) {
  if (!d) return;
  $("debug-on").checked = d.on;
  $("debug-on").disabled = data.demo;
  $("debug-left").textContent = d.on ? "On. Turns itself off in " + Math.ceil(d.left_s / 3600) + " h." : "Off.";
}

function drawTests(t) {
  $("b-test").disabled = data.demo || t.running;
  $("test-now").textContent = t.running ? "Running: " + t.progress : "";
  const r = t.results, out = [];
  const add = (title, meaning, head, body) => {
    if (!body.length) return;
    const one = el("div");
    one.append(el("h3", title), el("p", meaning, "note"), table(head, body));
    out.push(one);
  };
  for (const e of r.filter((x) => x.error)) out.push(el("p", e.error, "error"));
  const ram = rows(r, "ram_read", "threads", "gbs");
  if (ram.length) {
    add("Memory reading", "Best with " + best(ram, 1)[0] + " core(s). This limits how fast words can be written.",
      ["Cores", "GB/s"], ram);
  }
  for (const [name, bits] of [["write_q4", 4], ["write_q3", 3]]) {
    const list = rows(r, name, "threads", "gbs", "gmacs");
    if (list.length) {
      add("Writing, " + bits + "-bit model", "Best with " + best(list, 2)[0] + " core(s): "
        + best(list, 2)[2] + " billion multiply-adds a second.", ["Cores", "GB/s", "GMAC/s"], list);
    }
  }
  const tile = rows(r, "tile_q4", "kb", "threads", "gmacs");
  if (tile.length) {
    const top = best(tile, 2);
    add("Reading in tiles", "Pieces of " + top[0] + " KB on " + top[1]
      + " core(s) were fastest in this test.",
      ["KB", "Cores", "GMAC/s"], tile);
  }
  const pre = rows(r, "prefetch", "bytes", "gbs");
  if (pre.length) {
    add("Loading ahead", "Asking for data " + best(pre, 1)[0] + " bytes early was fastest.",
      ["Bytes ahead", "GB/s"], pre);
  }
  const sd = rows(r, "sd_read", "kb", "mbs", "ms", "source");
  if (sd.length) {
    add("Card reading", "Getting one piece of " + sd[0][0] + " KB back from the card takes " + sd[0][2]
      + " ms.", ["KB", "MB/s", "ms", "From"], sd);
  }
  $("results").replaceChildren(...out);
}

function svg(tag, attrs, text) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  return e;
}

function chart(box, points, unit, digits) {
  const list = points.filter((p) => p[1] !== null);
  if (list.length < 2) {
    box.replaceChildren(el("p", "Not enough data yet.", "note"));
    return;
  }
  const W = Math.max(box.clientWidth, 240), H = 140, L = 40, R = 8, T = 8, B = 20;
  const values = list.map((p) => p[1]);
  let lo = Math.min(...values), hi = Math.max(...values);
  const pad = Math.max((hi - lo) * 0.1, unit === "GB" ? 0.1 : 1);
  lo -= pad;
  hi += pad;
  const now = list[list.length - 1][0];
  const span = Math.max(now - list[0][0], 60);
  const x = (t) => L + (W - L - R) * (1 - (now - t) / span);
  const y = (v) => T + (H - T - B) * (hi - v) / (hi - lo);
  const root = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Line chart, " + unit });
  for (const v of [lo, (lo + hi) / 2, hi]) {
    root.append(svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "grid" }),
      svg("text", { x: L - 6, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(digits)));
  }
  root.append(svg("line", { x1: L, x2: W - R, y1: H - B, y2: H - B, class: "axis" }),
    svg("text", { x: L, y: H - 5 }, Math.round(span / 60) + " min ago"),
    svg("text", { x: W - R, y: H - 5, "text-anchor": "end" }, "now"),
    svg("path", { class: "line", d: "M" + list.map((p) => x(p[0]) + " " + y(p[1])).join("L") }));
  const cross = svg("line", { y1: T, y2: H - B, class: "cross", visibility: "hidden" });
  const dot = svg("circle", { r: 4, visibility: "hidden" });
  const label = svg("text", { x: W - R, y: T + 10, "text-anchor": "end" });
  root.append(cross, dot, label);
  const show = (e) => {
    const r = root.getBoundingClientRect();
    const px = (e.clientX - r.left) * W / r.width;
    const p = list.reduce((a, b) => (Math.abs(x(b[0]) - px) < Math.abs(x(a[0]) - px) ? b : a));
    for (const [n, v] of [["x1", x(p[0])], ["x2", x(p[0])]]) cross.setAttribute(n, v);
    dot.setAttribute("cx", x(p[0]));
    dot.setAttribute("cy", y(p[1]));
    cross.setAttribute("visibility", "visible");
    dot.setAttribute("visibility", "visible");
    label.textContent = p[1].toFixed(digits) + " " + unit + ", " + Math.round((now - p[0]) / 60) + " min ago";
  };
  root.addEventListener("pointermove", show);
  root.addEventListener("pointerdown", show);
  box.replaceChildren(root);
}

function drawHistory(h) {
  chart($("c-room"), h.map((p) => [p.t, p.room / 1e9]), "GB", 2);
  chart($("c-temp"), h.map((p) => [p.t, p.temp_c]), "°C", 1);
  const lines = h.map((p) => [new Date(p.t * 1000).toLocaleTimeString(), (p.room / 1e9).toFixed(2),
    (p.model_resident / 1e9).toFixed(2), p.temp_c]).reverse();
  $("h-table").replaceChildren(table(["Time", "Free GB", "Model GB", "°C"], lines));
}

let drawn = {};
function onChange(key, value, draw) {
  // Redraw a part only when its data changed, so hover and scrolling stay.
  const text = JSON.stringify(value) + window.innerWidth;
  if (drawn[key] === text) return;
  drawn[key] = text;
  draw();
}

function canChat() {
  return data && !answering && (data.demo || ["ready", "busy", "quiet"].includes(data.engine.state));
}

function draw() {
  const d = data;
  drawTiles(d);
  drawMemory(d.memory);
  drawExperts(d.experts);
  drawModels(d);
  drawKept(d.toollist);
  drawDebug(d.debug);
  $("think").checked = d.settings.thinking;
  $("b-send").disabled = !canChat();
  onChange("layers", d.layers, () => drawLayers(d.layers));
  onChange("cost", [d.cost, d.demo], () => drawCost(d.cost));
  // Demo times move with the clock; only the values matter there.
  onChange("requests", d.demo ? d.requests.length : d.requests, () => drawRequests(d.requests));
  onChange("lists", [d.wordlists, d.demo, d.settings.word_list], () => drawLists(d.wordlists, d.settings.word_list));
  onChange("cores", [d.cores, d.demo, d.engine.state], () => drawCores(d.cores));
  onChange("tests", [d.tests, d.demo], () => drawTests(d.tests));
  onChange("history", d.demo ? d.history.map((p) => p.room) : d.history, () => drawHistory(d.history));
  // the settings and the word list note follow the model in use
  const info = d.models.all[current(d.models)];
  $("x-mem").hidden = !info.experts && !d.models.all[d.models.start].experts;
  $("x-words").hidden = !info.experts;
  const contexts = info.contexts;
  onChange("contexts", [contexts, d.settings.context], () => drawContexts(contexts, d.settings.context));
  if (!formLoaded) {
    for (const form of [$("settings"), $("use-list")]) {
      for (const [k, v] of Object.entries(d.settings)) {
        const input = form.elements[k];
        if (input && input.type === "checkbox") input.checked = v;
        else if (input) input.value = v;
      }
    }
    $("build-list").elements.extra.value = d.wordlists.extra;
    formLoaded = true;
  }
  drawContextWarning();
}

$("settings").elements.context.addEventListener("change", drawContextWarning);

async function refresh() {
  try {
    const r = await fetch("api/state");
    if (!r.ok) throw new Error(r.status);
    data = await r.json();
    showProblem("");
    draw();
  } catch (e) {
    showProblem("No connection to the app (" + e.message + ").");
  }
}

function bubble(who, text) {
  const e = el("p", text, who);
  e.dir = "auto";
  $("chat").append(e);
  $("chat").scrollTop = $("chat").scrollHeight;
  return e;
}

async function send(question) {
  answering = true;
  $("b-send").disabled = true;
  $("chat-note").textContent = "Reading…";
  messages.push({ role: "user", content: question });
  halt = new AbortController();
  $("b-halt").hidden = false;
  const mine = messages;
  bubble("user", question);
  const out = bubble("model", "");
  let text = "", thought = "", error = "", done = false, thoughts = null;
  // The thoughts, closed, above the answer.
  const showThoughts = (running) => {
    if (!thought) return;
    if (!thoughts) {
      thoughts = el("details", undefined, "thoughts");
      const p = el("p");
      p.dir = "auto";
      thoughts.append(el("summary"), p);
      out.before(thoughts);
    }
    thoughts.firstChild.textContent = running && !text ? "Thinking…" : "Thoughts";
    thoughts.lastChild.textContent = thought;
  };
  const take = (line) => {
    const item = JSON.parse(line);
    if (item.text !== undefined) text += item.text;
    if (item.thought !== undefined) thought += item.thought;
    if (item.error !== undefined) error = item.error;
    if (item.done !== undefined) done = true;
  };
  try {
    const r = await fetch("api/chat", {
      method: "POST",
      headers: { "X-Small-Moe": "1", "Content-Type": "application/json" },
      body: JSON.stringify({ messages: mine }),
      signal: halt.signal,
    });
    if (!r.ok) throw new Error((await r.json()).error || r.status);
    const reader = r.body.getReader(), decoder = new TextDecoder();
    let rest = "";
    for (;;) {
      const part = await reader.read();
      if (part.done) break;
      const lines = (rest + decoder.decode(part.value, { stream: true })).split("\n");
      rest = lines.pop();
      lines.forEach(take);
      out.textContent = text;
      showThoughts(true);
      if (text || thought) $("chat-note").textContent = "";
      $("chat").scrollTop = $("chat").scrollHeight;
    }
    if (!done && !error) error = "The answer broke off.";
  } catch (e) {
    error = e.message;
  }
  if (halt.signal.aborted) error = "";      // what was written so far stays
  $("b-halt").hidden = true;
  showThoughts(false);
  if (error) {
    mine.pop();
    bubble("error", "That did not work: " + error);
  } else {
    mine.push({ role: "assistant", content: text });
  }
  $("chat-note").textContent = "";
  answering = false;
  await refresh();
}

$("ask").addEventListener("submit", (e) => {
  e.preventDefault();
  const question = $("question").value.trim();
  if (!question || !canChat()) return;
  $("question").value = "";
  send(question);
});
$("question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("ask").requestSubmit();
  }
});
// Opening the chat box starts loading before the question is finished.
$("question").addEventListener("focus", () => {
  if (data && data.engine.state === "quiet") post("api/wake");
});
$("b-halt").addEventListener("click", () => halt && halt.abort());
$("b-new").addEventListener("click", () => {
  if (halt) halt.abort();
  messages = [];
  $("chat").replaceChildren();
});
$("b-test").addEventListener("click", () => post("api/test/start"));
$("b-zero").addEventListener("click", () => {
  if (window.confirm("Count the cost from zero again?")) post("api/cost/reset");
});
$("think").addEventListener("change", async (e) => {      // counts at once, without "Save"
  const on = e.target.checked;
  const answer = await post("api/settings", { thinking: on },
    (problem) => { $("think-saved").textContent = problem; });
  if (answer) $("think-saved").textContent = on ? "Saved: on." : "Saved: off.";
});
$("debug-on").addEventListener("change", (e) => post("api/debug", { on: e.target.checked }));
$("b-cores").addEventListener("click", () => {
  $("cores-used").textContent = "";
  post("api/cores/test");
});
$("b-use").addEventListener("click", async () => {
  if (!(await post("api/cores/use"))) return;
  $("cores-used").textContent = "Saved.";
  formLoaded = false;                   // the settings form shows the new values
});
$("settings").addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = {};
  for (const input of e.target.querySelectorAll("input, select")) {
    const text = input.value.trim();
    if (input.type === "checkbox") {
      body[input.name] = input.checked;
    } else if (input.name === "currency" || input.name === "short_answer") {
      body[input.name] = text;
    } else if ("decimal" in input.dataset) {
      // a comma or a point; anything else is sent as text, which the app refuses
      const number = text.replace(",", ".");
      body[input.name] = /^(\d+(\.\d*)?|\.\d+)$/.test(number) ? Number(number) : text;
    } else {
      body[input.name] = Number(input.value);
    }
  }
  const answer = await post("api/settings", body);
  $("saved").textContent = answer ? "Saved." : "Not saved.";
});
$("settings").addEventListener("input", () => { $("saved").textContent = "Not saved yet."; });
$("use-list").addEventListener("submit", async (e) => {
  e.preventDefault();
  const answer = await post("api/settings", { word_list: e.target.elements.word_list.value });
  $("list-saved").textContent = answer ? "Saved. The engine starts again." : "";
});
$("build-list").addEventListener("submit", async (e) => {
  e.preventDefault();
  const scripts = [...$("scripts").querySelectorAll("input:checked")].map((b) => b.value);
  buildProblem = "";
  $("build-note").textContent = "Building…";
  const answer = await post("api/wordlist/build", { scripts, extra: e.target.elements.extra.value, use: true },
    (problem) => { buildProblem = problem; });
  if (!answer) $("build-note").textContent = buildProblem;
});
window.addEventListener("resize", () => data && draw());

// Parts that are seldom needed are folded; this browser remembers which ones are open.
const OPEN = "pi5-home-llm-open";
let open = [];
try {
  open = JSON.parse(localStorage.getItem(OPEN)) || [];
} catch (e) { /* no storage: all folded */ }

function remember(id, on) {
  open = open.filter((x) => x !== id).concat(on ? [id] : []);
  try {
    localStorage.setItem(OPEN, JSON.stringify(open));
  } catch (e) { /* not remembered */ }
}

for (const part of document.querySelectorAll("details.fold")) {
  part.open = open.includes(part.id);
  part.addEventListener("toggle", () => {
    remember(part.id, part.open);
    delete drawn.history;           // a chart is as wide as its place, which was hidden
    if (data) draw();
  });
}
allModels = open.includes("m-all");
$("m-all").addEventListener("click", () => {
  allModels = !allModels;
  remember("m-all", allModels);
  drawModels(data);
});

async function loop() {
  await refresh();
  setTimeout(loop, 3000);
}
loop();
