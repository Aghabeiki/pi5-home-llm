// The model in use, and the others: download, use, delete.
import { onChange, post, store } from "./store.js";
import { $, button, clock, count, el, facts, gb, memory, rate, setText, sure, toast } from "./ui.js";

const rows = {};                // model: the parts of its row, built once so that the focus stays
let all = memory.get("all models") === true;
let removing = "";              // the model that is being deleted
const switched = {};            // model: its thinking as just switched, until the app has saved it

const needs = (info) => gb(info.card) + " on the card and " + gb(info.ram) + " of memory"
  + (info.experts ? ", plus about 2 GB for its parts" : "");

function badge(text, cls) {
  return el("span", text, "badge " + cls);
}

// The words read or written a second, from the last answers of a model.
export function speed(d, id, words, seconds) {
  const last = d.requests.filter((r) => (r.model || d.models.default) === id).slice(0, 10);
  const sum = (key) => last.reduce((s, r) => s + r[key], 0);
  return rate(sum(words), sum(seconds));
}

// A button that does one thing to a model and says what went wrong.
function action(id, text, cls, path, done) {
  const b = button(text, cls, async () => {
    b.disabled = true;
    const problem = await post(path, { model: id });
    b.disabled = store.data.demo;
    if (problem || done) toast(problem || done());
    // the button may be gone now
    if (document.activeElement === document.body || b.hidden) $("models-title").focus();
  });
  return b;
}

const thinks = (id, info) => (switched[id] || { on: info.thinks }).on;

// Whether a model thinks before it answers, for the chat here and programs that do not say.
function thinkSwitch(id, name) {
  const label = el("label", undefined, "pill"), box = el("input");
  box.type = "checkbox";
  box.setAttribute("aria-label", "Think first, " + name);
  label.append(box, el("span", "Think first"));
  box.addEventListener("change", async () => {
    const mine = switched[id] = { on: box.checked };
    const problem = await post("api/settings", { think: { [id]: mine.on } });
    if (switched[id] !== mine) return;          // switched again meanwhile
    delete switched[id];
    drawModels(store.data);
    toast(problem ? "Not saved. " + problem : name + (mine.on ? " thinks first now." : " answers without thinking now."));
  });
  return { label, box };
}

async function remove(id) {
  const m = store.data.models, info = m.all[id];
  let text = "This frees " + gb(info.on_card) + " on the card. To use it again, it must be downloaded again.";
  if (id === m.in_use) {
    text += " It is in use: afterwards " + (info.next ? m.all[info.next].name + " answers."
      : "no model answers until you download one.");
  }
  if (!await sure("Delete " + info.name + "?", text, "Delete")) return;
  removing = id;
  drawModels(store.data);
  const problem = await post("api/model/remove", { model: id });
  removing = "";
  drawModels(store.data);
  toast(problem || info.name + " is deleted.");
  if (document.activeElement === document.body) $("models-title").focus();
}

// Who asked for the model in use, and when.
function whoAsked(m) {
  const why = {
    start: "The start model", page: "Chosen on this page", program: "Asked for by a program",
    fallback: { deleted: "In use because the other one was deleted", failed: "In use because the other one did not start" }[m.why]
      || "In use because the start model is not ready",
  }[m.by];
  return why + ", since " + clock(m.at) + ".";
}

function source(info) {
  const p = el("p", info.note + " ", "hint"), a = el("a", "About this model");
  a.href = info.link;
  a.target = "_blank";
  a.rel = "noopener noreferrer";
  p.append(a, " (licence: " + info.licence + ")");
  return p;
}

function toolList(k) {
  if (!k || !k.on) return "";
  if (k.problem) return k.problem;
  if (!k.words) return k.reading ? "It is reading the tool list of your program ahead." : "";
  const age = k.age_s < 3600 ? Math.round(k.age_s / 60) + " min" : (k.age_s / 3600).toFixed(1) + " h";
  return "It remembers the tool list of your program (" + count(k.words) + " words, " + age
    + " old), so it need not read it again." + (k.reading ? " It is reading the newest one now." : "");
}

function drawInUse(d) {
  const m = d.models, id = m.in_use, card = $("model-now");
  if (!id) {
    card.replaceChildren(el("h2", "No model is in use"),
      el("p", "Download one below. It runs on your Pi and needs the internet only for the download.", "hint"));
    return;
  }
  const info = m.all[id], out = [], x = d.experts, warning = info.warnings[info.context];
  const line = el("div", undefined, "top-line"), left = el("div"), name = el("h2", info.name, "name");
  name.append(badge("In use", "use"));
  if (id === m.start) name.append(badge("Start model", ""));
  left.append(name, el("p", whoAsked(m), "hint"));
  const drop = button("Delete", "quiet remove", () => remove(id)), think = thinkSwitch(id, info.name);
  const thinking = el("div", undefined, "thinking"), held = [...card.querySelectorAll("a, button, input")].indexOf(document.activeElement);
  think.box.checked = thinks(id, info);
  drop.disabled = d.demo || removing === id;
  drop.setAttribute("aria-label", "Delete " + info.name);
  line.append(left, drop);
  thinking.append(think.label, el("p", "For new chats here, and for programs that do not say it themselves.", "hint"));
  out.push(line, facts([["Reading", speed(d, id, "read", "read_s"), "words/s"], ["Writing", speed(d, id, "written", "write_s"), "words/s"],
    ["In memory", gb(d.memory.model_resident + (d.memory.experts || 0))], ["On the card", gb(info.on_card)],
    ["Longest chat", count(info.context), "words"]]), thinking);
  if (warning) out.push(el("p", warning, "alert warn"));
  if (x) {
    const parts = el("div"), meter = el("div", undefined, "meter"), fill = el("div");
    fill.style.width = x.percent + "%";
    meter.append(fill);
    parts.append(el("p", x.percent + " % of its parts are in memory (" + gb(x.ram_mb * 1e6) + ")."
      + (typeof x.last_mb === "number" ? " The last answer read " + count(x.last_mb) + " MB from the card." : ""), "hint"), meter);
    out.push(parts);
  }
  const kept = toolList(d.toollist);
  if (kept) out.push(el("p", kept, "hint"));
  out.push(source(info));
  card.replaceChildren(...out);
  if (held >= 0) card.querySelectorAll("a, button, input")[held].focus();      // the same one as before
}

function makeRow(id, info) {
  const r = { root: el("div", undefined, "model"), name: el("h3", info.name, "name"), where: el("p", undefined, "hint wide"),
    buttons: el("div", undefined, "buttons"), bar: el("div", undefined, "meter wide"), fill: el("div"),
    more: el("div", undefined, "wide"), problem: el("p", undefined, "alert bad"), warning: el("p", undefined, "alert warn") };
  r.start = badge("Start model", "");
  r.name.append(r.start);
  r.bar.append(r.fill);
  r.bar.setAttribute("role", "progressbar");
  r.bar.setAttribute("aria-label", "Download of " + info.name);
  r.download = action(id, "Download", "", "api/model/download");
  r.stop = action(id, "Stop", "", "api/model/stop");
  r.use = action(id, "Use", "", "api/model/use", () => info.name + " answers from now on.");
  r.prepare = action(id, "Prepare again", "", "api/model/prepare");
  r.remove = button("Delete", "quiet remove", () => remove(id));
  r.think = thinkSwitch(id, info.name);
  r.buttons.append(r.remove, r.download, r.stop, r.use, r.prepare);
  r.more.append(r.problem, r.warning, source(info));
  r.root.append(r.name, r.buttons, r.where, r.think.label, r.bar, r.more);
  $("model-list").append(r.root);
  return r;
}

// In a few words where the files of a model are; `why`: why it cannot be downloaded now.
function whereNow(info, why) {
  if (info === store.data.models.all[removing]) return "Deleting…";
  if (info.preparing) return "Preparing it for your Pi. This takes a few minutes.";
  if (info.downloading) {
    if (info.state === "verifying") return "Checking the download…";
    if (info.state !== "downloading") return "Asking the server…";
    return Math.floor(100 * info.have / info.download) + " % of " + gb(info.download)
      + " · " + (info.speed / 1e6).toFixed(1) + " MB/s"
      + (info.eta_s === null ? "" : " · " + Math.ceil(info.eta_s / 60) + " min left");
  }
  if (info.ready) return "On the card, " + gb(info.on_card) + ". Needs " + gb(info.ram) + " of memory"
    + (info.experts ? ", plus about 2 GB for its parts." : ".");
  if (info.downloaded) return "Downloaded, but not prepared";
  return (info.on_card ? "Stopped at " + gb(info.have) + " of " + gb(info.download)
    : "Download " + gb(info.download) + ". Needs " + needs(info)) + (why ? ". " + why : "") + ".";
}

function drawRow(id, info, d) {
  const r = rows[id] || (rows[id] = makeRow(id, info)), m = d.models;
  const missing = !info.downloaded && !info.downloading;
  const other = Object.entries(m.all).some(([n, x]) => n !== id && x.downloading);
  const why = !missing ? "" : info.short ? gb(info.short) + " more room is needed"
    : other ? "Another download is running" : "";
  r.root.hidden = id === m.in_use || !(all || !m.in_use || info.downloading || info.preparing || info.problem);
  r.start.hidden = id !== m.start;
  setText(r.where, whereNow(info, why));
  r.bar.hidden = !info.downloading;
  const percent = Math.floor(100 * info.have / info.download);
  r.fill.style.width = percent + "%";
  r.bar.setAttribute("aria-valuenow", percent);
  setText(r.problem, info.problem);
  setText(r.warning, info.warnings[info.context]);
  r.download.textContent = missing && info.on_card ? "Go on" : "Download";
  r.download.hidden = !missing;
  r.stop.hidden = !info.downloading;
  r.use.hidden = !info.ready;
  r.prepare.hidden = !info.prepare_failed || info.preparing;
  r.remove.hidden = !info.on_card || info.downloading || info.preparing;
  r.think.label.hidden = !info.ready;
  r.think.box.checked = thinks(id, info);
  for (const b of r.buttons.querySelectorAll("button")) {
    b.disabled = d.demo || removing === id || (b === r.download && !!why);
    b.setAttribute("aria-label", b.textContent + " " + info.name);
  }
}

export function drawModels(d) {
  const m = d.models, others = Object.keys(m.all).length - (m.in_use ? 1 : 0);
  onChange("in use", [removing, m.in_use, m.start, m.by, m.why, m.at, m.all[m.in_use], switched[m.in_use], d.experts, toolList(d.toollist), d.requests,
    gb(d.memory.model_resident + (d.memory.experts || 0))], () => drawInUse(d));
  for (const [id, info] of Object.entries(m.all)) drawRow(id, info, d);
  setText($("models-title"), m.in_use ? "Other models" : "Models");
  setText($("models-free"), gb(m.free) + " free");
  const open = all || !m.in_use;
  $("models-all").hidden = !m.in_use;
  $("models-all").textContent = open ? "Show less" : "Show all (" + others + ")";
  $("models-all").setAttribute("aria-expanded", String(open));
  $("models-hint").hidden = !open;
}

$("models-title").tabIndex = -1;
$("models-all").addEventListener("click", () => {
  all = !all;
  memory.set("all models", all);
  drawModels(store.data);
});
