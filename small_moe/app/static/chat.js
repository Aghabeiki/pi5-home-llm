// The chat. Its texts stay in this browser tab until "New chat" or until it is closed.
import { post, problemOf, readSoFar, refresh, send, store } from "./store.js";
import { render } from "./text.js";
import { $, button, copy, count, el, lasting, onChoice, setOptions, setText, short, toast } from "./ui.js";

const KEPT = "pi5-home-llm-chat";
const TRY = ["Write a shopping list for pancakes", "Explain a heat pump in three sentences",
  "Five ideas for a rainy day with children"];
const talk = $("talk"), question = $("question"), think = $("chat-think"), models = $("chat-model");
const touch = matchMedia("(pointer: coarse)");

let lines = [];             // {asked, said, thought, note, problem}
let running = null;         // {line, view, halt, since}
let thinkHere = null;       // the switch of this chat; null: as the model's switch
let switching = false;      // another model was just chosen

const canAsk = () => !!store.data && !running && !store.offline
  && (store.data.demo || ["ready", "busy", "quiet"].includes(store.data.engine.state));

function keep() {
  try {
    if (lines.length || thinkHere !== null) sessionStorage.setItem(KEPT, JSON.stringify({ lines, think: thinkHere }));
    else sessionStorage.removeItem(KEPT);
  } catch (e) { /* not kept */ }
}

function drawButtons() {
  const held = [$("chat-send"), $("chat-stop")].includes(document.activeElement);
  $("chat-send").disabled = !canAsk() || !question.value.trim();
  $("chat-send").hidden = !!running;
  $("chat-stop").hidden = !running;
  if (held && running) $("chat-stop").focus();
  else if (held && $("chat-send").disabled && !touch.matches) question.focus();
  $("chat-new").hidden = !lines.length;
  for (const b of $("welcome-try").children) b.disabled = !canAsk();
  $("chat-none").hidden = !lines.length || !store.data || !!store.data.models.in_use;
  $("welcome").hidden = !!lines.length;
}

// Follows the text while the reader is at the end, not when they have scrolled up.
function following(change) {
  const atEnd = talk.scrollHeight - talk.scrollTop - talk.clientHeight < 60;
  change();
  if (atEnd) talk.scrollTop = talk.scrollHeight;
}

// One question and its answer.
function addView(line) {
  const asked = el("p", line.asked, "asked"), root = el("div", undefined, "said");
  const thoughts = el("details", undefined, "thoughts"), summary = el("summary"), thought = el("p");
  const text = el("div", undefined, "text"), problem = el("p", undefined, "alert bad");
  const foot = el("div", undefined, "foot"), note = el("span", undefined, "hint");
  asked.dir = thought.dir = "auto";
  thoughts.append(summary, thought);
  const copyIt = button("Copy", "quiet", () => copy(line.said));
  const again = button("Try again", "quiet", () => {
    if (!canAsk()) return;
    lines = lines.filter((x) => x !== line);
    asked.remove();
    root.remove();
    ask(line.asked);
  });
  foot.append(note, copyIt, again);
  root.append(thoughts, text, problem, foot);
  talk.append(asked, root);
  return {
    draw() {
      const live = running && running.line === line;
      thoughts.hidden = !line.thought;
      setText(summary, live && !line.said ? "Thinking…" : "Thoughts");
      if (thought.textContent !== line.thought) thought.textContent = line.thought;
      render(text, line.said);
      setText(problem, line.problem);
      setText(note, live ? progress() : line.note);
      copyIt.hidden = live || !line.said;
      again.hidden = live || !line.problem || line.long;
    },
  };
}

function progress() {
  const { line, since, waits } = running;
  if (line.said || line.thought) return "";
  const first = waits && store.data.engine.waiting, time = lasting((Date.now() - since) / 1000);
  return first ? "Another answer comes first… " + time : ["Reading… " + time, readSoFar()].filter(Boolean).join(" · ");
}

function noteOf(done, name) {
  const parts = [name];
  const read = (done.prompt_n || 0) - (done.cached_n || 0);
  if (done.read_s > 0) parts.push("read " + count(read) + " words in " + lasting(done.read_s));
  if (done.write_s > 0) parts.push("wrote " + count(done.n || 0) + " in " + lasting(done.write_s));
  if (done.cut) parts.push("stopped at the longest answer");
  return parts.filter(Boolean).join(" · ");
}

async function ask(text) {
  const line = { asked: text, said: "", thought: "", note: "", problem: "" };
  const messages = lines.filter((x) => x.said).flatMap((x) => [
    { role: "user", content: x.asked }, { role: "assistant", content: x.said }]);
  messages.push({ role: "user", content: text });
  lines.push(line);
  const mine = running = { line, view: addView(line), halt: new AbortController(), since: Date.now(),
    waits: store.data.engine.state === "busy" };
  let done = null, frame = 0;
  const draw = () => {
    frame = 0;
    if (running === mine) following(mine.view.draw);
  };
  const take = (row) => {
    const item = JSON.parse(row);
    if (item.text) line.said += item.text;
    if (item.thought) line.thought += item.thought;
    if (item.error) line.problem = item.error;
    if (item.done) done = item.done;
  };
  mine.view.draw();
  talk.scrollTop = talk.scrollHeight;
  drawButtons();
  $("chat-now").textContent = "Reading";
  const clock = setInterval(draw, 1000);
  try {
    const body = thinkHere === null ? { messages } : { messages, think: thinkHere };
    const r = await send("api/chat", body, mine.halt.signal);
    if (!r.ok) throw new Error(await problemOf(r));
    const reader = r.body.getReader(), decoder = new TextDecoder();
    let rest = "";
    for (let part; !(part = await reader.read()).done;) {
      const rows = (rest + decoder.decode(part.value, { stream: true })).split("\n");
      rest = rows.pop();
      rows.forEach(take);
      frame = frame || requestAnimationFrame(draw);
    }
    if (!done && !line.problem) line.problem = "The answer broke off.";
  } catch (e) {
    line.problem = e instanceof TypeError ? "No connection to the app." : e.message;
  }
  clearInterval(clock);
  if (running !== mine) return;             // "New chat" was pressed
  running = null;
  if (mine.halt.signal.aborted) {           // what was written so far stays
    line.problem = "";
    line.note = "Stopped.";
  } else if (done) {
    const m = store.data.models;
    const info = m.all[done.model || m.in_use];
    line.note = noteOf(done, info && short(info.name));
    if (!line.said) line.note = "The model wrote nothing. " + line.note;
  }
  if (line.problem.includes("too many words")) {
    line.long = true;
    line.problem = "This chat is too long for the model now. Start a new chat, or allow longer chats under Settings.";
  }
  $("chat-now").textContent = line.problem ? "That did not work" : "Answer ready";
  keep();
  following(mine.view.draw);
  drawButtons();
  refresh();
}

function askNow() {
  const text = question.value.trim();
  if (!text || !canAsk()) return;
  question.value = "";
  fit();
  ask(text);
}

function fit() {
  question.style.height = "auto";
  question.style.height = question.scrollHeight + "px";
}

function drawWelcome(d) {
  const m = d.models, all = Object.values(m.all), coming = all.find((x) => x.downloading || x.preparing);
  let title = "What can I help with?", text = "";
  if (m.in_use) {
    text = short(m.all[m.in_use].name) + " answers, on this Pi. Nothing leaves your home.";
  } else if (coming) {
    title = short(coming.name) + " is on its way";
    text = coming.state === "verifying" ? "The download is being checked." : coming.preparing ? "It is being prepared for your Pi. This takes a few minutes."
      : Math.floor(100 * coming.have / coming.download) + " % downloaded. You can close this page.";
  } else {
    title = "Choose a model first";
    text = "It is downloaded once and then runs on your Pi, without the internet.";
  }
  setText($("welcome-title"), title);
  setText($("welcome-text"), text);
  $("welcome-models").hidden = !!m.in_use || !!coming;
  $("welcome-try").hidden = !m.in_use;
}

export function drawChat(d) {
  const m = d.models;
  drawWelcome(d);
  drawButtons();
  const ready = Object.entries(m.all).filter(([, x]) => x.ready).map(([id, x]) => [id, short(x.name)]);
  if (!switching) setOptions(models, ready.length ? ready : [["", "No model yet"]], m.in_use || "");
  models.disabled = d.demo || !!running || ready.length < 2;
  think.checked = thinkHere === null ? !!m.in_use && m.all[m.in_use].thinks : thinkHere;
}

onChoice(models, async () => {
  const name = models.selectedOptions[0].textContent;
  switching = true;                 // the list stays as chosen until the app has answered
  const problem = await post("api/model/use", { model: models.value });
  switching = false;
  drawChat(store.data);
  toast(problem || name + " answers from now on.");
});
think.addEventListener("change", () => {
  thinkHere = think.checked;
  keep();
});
$("ask").addEventListener("submit", (e) => {
  e.preventDefault();
  askNow();
});
question.addEventListener("input", () => {
  fit();
  drawButtons();
});
question.addEventListener("keydown", (e) => {       // on a phone, Enter makes a new line
  if (e.key !== "Enter" || e.shiftKey || touch.matches) return;
  if (e.isComposing || e.keyCode === 229) return;       // it ends a Chinese or Japanese word; 229: Safari
  e.preventDefault();
  askNow();
});
// Opening the question box starts loading before the question is finished.
question.addEventListener("focus", () => {
  if (store.data && store.data.engine.state === "quiet") post("api/wake");
});
$("chat-stop").addEventListener("click", () => running && running.halt.abort());
$("chat-new").addEventListener("click", () => {
  if (running) running.halt.abort();
  running = null;
  lines = [];
  thinkHere = null;
  keep();
  $("chat-now").textContent = "";
  for (const e of [...talk.children]) if (e.id !== "welcome") e.remove();
  if (store.data) drawChat(store.data);
  question.focus();
});
// Leaving the page ends the answer; that is no fault of the connection.
window.addEventListener("pagehide", () => {
  if (!running) return;
  const { line, view } = running;
  running = null;
  line.note = "Stopped, because the page was left.";
  keep();
  view.draw();
});
$("welcome-try").append(...TRY.map((text) => button(text, "", () => canAsk() && ask(text))));

try {
  const kept = JSON.parse(sessionStorage.getItem(KEPT));
  if (kept && Array.isArray(kept.lines)) ({ lines, think: thinkHere } = kept);
} catch (e) { /* nothing kept */ }
for (const line of lines) addView(line).draw();
drawButtons();
requestAnimationFrame(() => { talk.scrollTop = talk.scrollHeight; });
