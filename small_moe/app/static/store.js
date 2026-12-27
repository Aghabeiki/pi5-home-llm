// What the app says about itself, asked again every few seconds, and the way to change it.
import { count } from "./ui.js";

const HEADERS = { "X-Small-Moe": "1", "Content-Type": "application/json" };
const EVERY = 3000, PATIENCE = 20000;
const listeners = [];
const drawn = {};
let asked = 0, shown = 0;

export const store = { data: null, offline: "", broken: false };

export function onData(draw) {
  listeners.push(draw);
}

// A part that cannot be drawn must not stop the others, nor the next update.
function tell() {
  store.broken = false;
  for (const draw of listeners) {
    try {
      draw(store.data);
    } catch (e) {
      store.broken = true;
      console.error(e);
    }
  }
}

// Draws a part again only when its data changed, so that hover and scrolling stay.
export function onChange(key, value, draw) {
  const text = JSON.stringify(value);
  if (drawn[key] === text) return;
  drawn[key] = text;
  draw();
}

// "3,200 of 8,460 words" while the engine reads a long text, else "".
export function readSoFar() {
  const r = store.data && !store.offline && store.data.engine.reading;
  return r ? count(r[0]) + " of " + count(r[1]) + " words" : "";
}

// Draws again; `key` even without a change (a chart is as wide as its place).
export function drawAgain(key) {
  delete drawn[key];
  if (store.data) tell();
}

export async function refresh() {
  const mine = ++asked, halt = new AbortController();
  const late = setTimeout(() => halt.abort(), PATIENCE);
  try {
    const r = await fetch("api/state", { signal: halt.signal });
    if (!r.ok) throw new Error("error " + r.status);
    const data = await r.json();
    if (mine < shown) return;           // a newer answer is on the page already
    shown = mine;
    store.data = data;
    store.offline = "";
  } catch (e) {
    if (mine < shown) return;
    store.offline = "No connection to the app. Trying again…";
  } finally {
    clearTimeout(late);
  }
  tell();
}

export function send(path, body, signal) {
  return fetch(path, { method: "POST", headers: HEADERS, body: JSON.stringify(body || {}), signal });
}

// The text of an error answer of the app.
export async function problemOf(response) {
  try {
    return (await response.json()).error || "error " + response.status;
  } catch (e) {
    return "error " + response.status;
  }
}

// Changes something. Returns "" or what went wrong.
export async function post(path, body) {
  let problem = "";
  try {
    const r = await send(path, body);
    if (!r.ok) problem = await problemOf(r);
  } catch (e) {
    problem = "No connection to the app.";
  }
  await refresh();
  return problem;
}

export async function loop() {
  if (!document.hidden) await refresh();
  setTimeout(loop, EVERY);
}
document.addEventListener("visibilitychange", () => document.hidden || refresh());
