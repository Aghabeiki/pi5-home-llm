// The frame of the page: the top bar, the four pages, and the messages above them.
import { drawActivity } from "./activity.js";
import { drawChat } from "./chat.js";
import { drawModels } from "./models.js";
import { drawSettings } from "./settings.js";
import { drawAgain, loop, onData, store } from "./store.js";
import { $, button, memory, setText, short } from "./ui.js";

const PAGES = ["chat", "models", "activity", "settings"];
// state of the engine: [colour, words]
const STATES = {
  no_model: ["", "No model yet"], converting: ["wait", "Preparing a model"], starting: ["wait", "Starting"],
  ready: ["good", "Ready"], busy: ["work", "Answering"], quiet: ["", "Asleep, wakes at a question"],
  stopped: ["bad", "Not running"], restarting: ["wait", "Starting again"],
};

function showPage() {
  const asked = location.hash.slice(2), last = memory.get("page");
  const page = PAGES.includes(asked) ? asked : PAGES.includes(last) ? last : "chat";
  for (const id of PAGES) $(id).hidden = id !== page;
  for (const a of document.querySelectorAll(".top nav a")) {
    if (a.hash === "#/" + page) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  document.body.dataset.page = page;
  memory.set("page", page);
  window.scrollTo(0, 0);
  drawAgain("history");         // charts are as wide as their place, which was hidden
}

function tellState(colour, words) {
  $("state").className = "state " + colour;
  setText($("state").lastElementChild, words);
}

function drawFrame(d) {
  setText($("offline"), store.offline);
  if (store.offline) tellState("bad", "No connection");
  if (!d) return;
  const m = d.models, name = m.in_use && short(m.all[m.in_use].name);
  if (!store.offline) {
    const [colour, words] = STATES[d.engine.state] || ["", d.engine.state];
    const waiting = d.engine.waiting ? ", " + d.engine.waiting + " waiting" : "";
    tellState(d.engine.error ? "bad" : colour, words + waiting + (name ? " · " + name : ""));
  }
  $("demo").hidden = !d.demo;
  setText($("engine-problem"), d.engine.error);
  setText($("model-problem").firstElementChild, m.problem);
  $("model-problem").hidden = !m.problem || memory.get("closed") === m.problem;
  setText($("pi-problem"), d.memory.state === "danger" ? "Very little memory is free. The model answers again when other apps need less."
    : d.pi.throttled & 15 ? "The Pi is slowed down by heat or weak power." : "");      // the higher bits: it was, before
}

$("model-problem").append(button("Close", "quiet", () => {
  memory.set("closed", store.data.models.problem);
  drawFrame(store.data);
}));
onData(followTheme);
onData(drawFrame);
for (const draw of [drawChat, drawModels, drawActivity, drawSettings]) onData((d) => d && draw(d));
onData(() => { $("broken").hidden = !store.broken; });
window.addEventListener("hashchange", showPage);
let later = 0;
window.addEventListener("resize", () => {
  clearTimeout(later);
  later = setTimeout(() => drawAgain("history"), 150);
});
showPage();
loop();
