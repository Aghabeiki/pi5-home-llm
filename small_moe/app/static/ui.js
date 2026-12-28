// Small helpers for all pages: elements, numbers as text, messages.

export const $ = (id) => document.getElementById(id);

export function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}

export function button(text, cls, click) {
  const b = el("button", text, cls);
  b.type = "button";
  b.addEventListener("click", click);
  return b;
}

// Text in place; hidden while it is empty. Unchanged text is left alone, so that a
// screen reader does not say it again.
export function setText(e, text) {
  text = text || "";
  if (e.textContent !== text) e.textContent = text;
  e.hidden = !text;
}

export const count = (n) => Math.round(n).toLocaleString("en");
export const gb = (bytes, digits = 1) => (bytes / 1e9).toFixed(digits) + " GB";
export const rate = (n, seconds) => (n > 0 && seconds > 0 ? (n / seconds).toFixed(1) : "–");
// A model's name without what is in brackets; another engine than our own stays, to tell two apart.
export const short = (info) => info.name.replace(/ \(.*\)$/, "") + (info.engine ? " (" + info.engine + ")" : "");
// The time; with the day if it is not today.
export function clock(t) {
  const then = new Date(t * 1000), time = then.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  return then.toDateString() === new Date().toDateString() ? time
    : then.toLocaleDateString([], { day: "numeric", month: "short" }) + ", " + time;
}

// 8 s, 1:05 min, 2:10 h
export function lasting(seconds) {
  if (seconds < 9.95) return seconds.toFixed(1) + " s";
  const s = Math.round(seconds), two = (n) => String(n).padStart(2, "0");
  if (s < 60) return s + " s";
  if (s < 3600) return Math.floor(s / 60) + ":" + two(s % 60) + " min";
  return Math.floor(s / 3600) + ":" + two(Math.floor(s % 3600 / 60)) + " h";
}

// Money is often far below a cent: two figures that count, never an exponent.
export function money(v) {
  if (!(v > 0)) return "0";
  return v.toFixed(Math.min(12, Math.max(2, 1 - Math.floor(Math.log10(v)))));
}

// Pairs of a name and a value: [name, value, unit].
export function facts(list) {
  const dl = el("dl", undefined, "facts");
  for (const [name, value, unit] of list) {
    const div = el("div"), dd = el("dd", value);
    if (unit) dd.append(" ", el("small", unit));
    div.append(el("dt", name), dd);
    dl.append(div);
  }
  return dl;
}

// A cell is a text, or [text, small second line].
export function table(head, rows, cls) {
  const t = el("table", undefined, cls);
  for (const [i, row] of [head, ...rows].entries()) {
    const tr = el("tr");
    for (const v of row) {
      const [main, below] = Array.isArray(v) ? v : [v];
      const cell = el(i ? "td" : "th", main === undefined || main === null ? "–" : String(main));
      if (!i) cell.scope = "col";
      if (below) cell.append(el("small", below));
      tr.append(cell);
    }
    t.append(tr);
  }
  const wrap = el("div", undefined, "scroll");
  wrap.append(t);
  return wrap;
}

// The choices of a list; the one shown stays. A list without a change is left alone.
export function setOptions(select, options, value) {
  if (select.dataset.choosing) value = select.value;        // see onChoice
  const key = JSON.stringify(options);
  if (select.dataset.key !== key) {
    select.dataset.key = key;
    select.replaceChildren(...options.map(([v, text]) => {
      const o = el("option", text);
      o.value = v;
      return o;
    }));
  }
  select.value = String(value);
}

// Calls `act` when a choice in a list is settled: the arrow keys pass over others on the way.
export function onChoice(select, act) {
  let later = 0;
  const now = () => {
    if (!later) return;
    clearTimeout(later);
    later = 0;
    delete select.dataset.choosing;
    act();
  };
  select.addEventListener("change", () => {
    select.dataset.choosing = "yes";
    clearTimeout(later);
    later = setTimeout(now, 600);
  });
  select.addEventListener("blur", now);
}

let hide = 0;
export function toast(text) {
  $("toast").textContent = text;
  $("toast").classList.add("on");
  clearTimeout(hide);
  hide = setTimeout(() => $("toast").classList.remove("on"), 3000 + 50 * text.length);
}

// The clipboard of the browser needs https, which a home network often has not.
export async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {
    const box = el("textarea", text, "spoken"), before = document.activeElement;
    document.body.append(box);
    box.select();
    const done = document.execCommand("copy");
    box.remove();
    if (before) before.focus();
    if (!done) return toast("Copying is not allowed here. Select the text instead.");
  }
  toast("Copied.");
}

// Asks before something is lost. true: yes. The answer "no" has the focus.
export function sure(title, text, yes) {
  const box = $("sure");
  $("sure-title").textContent = title;
  $("sure-text").textContent = text;
  $("sure-yes").textContent = yes;
  box.returnValue = "no";
  box.showModal();
  return new Promise((done) => {
    box.addEventListener("close", () => done(box.returnValue === "yes"), { once: true });
  });
}

// This browser remembers small things of the page. Without storage nothing is remembered.
const MEMORY = "pi5-home-llm";
export const memory = {
  get(key) {
    try {
      return (JSON.parse(localStorage.getItem(MEMORY)) || {})[key];
    } catch (e) {
      return undefined;
    }
  },
  set(key, value) {
    try {
      const all = JSON.parse(localStorage.getItem(MEMORY)) || {};
      localStorage.setItem(MEMORY, JSON.stringify({ ...all, [key]: value }));
    } catch (e) { /* not remembered */ }
  },
};
