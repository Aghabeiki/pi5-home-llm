// The model's answer as a page: paragraphs, lists, tables, code. Only elements made
// here and plain text, so nothing in an answer can become part of the page itself.
import { el } from "./ui.js";

const INLINE = /(`+)(.+?)\1|\*\*(\*.+?\*|.+?)\*\*|\*([^*\s](?:[^*]*[^*\s])?)\*|\[([^\]]+)\]\((https?:\/\/[^\s()]*(?:\([^\s()]*\)[^\s()]*)*)\)/;
const ITEM = /^(\s*)(?:[-*+]|(\d{1,9})[.)])\s+(.*)$/;
const TABLE_LINE = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;

function inline(parent, text) {
  for (let m; (m = INLINE.exec(text)); text = text.slice(m.index + m[0].length)) {
    parent.append(text.slice(0, m.index));
    const [, , code, bold, slanted, name, address] = m;
    if (code) {
      parent.append(el("code", code));
    } else if (address) {
      const a = el("a", name);
      a.href = address;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      parent.append(a);
    } else {
      const e = el(slanted ? "em" : "strong");
      inline(e, slanted || bold);
      parent.append(e);
    }
  }
  parent.append(text);
}

// The direction (Persian or English) is that of the whole paragraph, list or table.
function block(tag, text, part) {
  const e = el(tag);
  if (!part) e.dir = "auto";
  text.split(/\n|<br\s*\/?>/).forEach((line, i) => {
    if (i) e.append(el("br"));
    inline(e, line);
  });
  return e;
}

const cells = (line) => line.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());

function list(items) {
  const root = el(items[0].number ? "ol" : "ul");
  if (items[0].number) root.start = items[0].number;
  root.dir = "auto";
  for (let i = 0; i < items.length;) {
    const li = block("li", items[i].text, true);
    const inner = [];
    for (i++; i < items.length && items[i].deep > items[0].deep; i++) inner.push(items[i]);
    if (inner.length) li.append(list(inner));
    root.append(li);
  }
  return root;
}

export function render(root, text) {
  const lines = text.split("\n"), out = [];
  const tableAt = (i) => lines[i].includes("|") && TABLE_LINE.test(lines[i + 1] || "") && lines[i + 1].includes("-");
  const plain = (line) => line.trim() && !/^\s*(```|#{1,6}\s|>|---+\s*$)/.test(line) && !ITEM.test(line);
  for (let i = 0; i < lines.length;) {
    const line = lines[i], heading = /^#{1,6}\s+(.*)$/.exec(line);
    if (!line.trim()) {
      i++;
    } else if (/^\s*```/.test(line)) {
      const code = [], indent = new RegExp("^\\s{0," + line.search(/\S/) + "}");
      for (i++; i < lines.length && !/^\s*```/.test(lines[i]); i++) code.push(lines[i].replace(indent, ""));
      i++;
      const pre = el("pre");
      pre.append(el("code", code.join("\n")));
      out.push(pre);
    } else if (heading) {
      out.push(block("h4", heading[1]));
      i++;
    } else if (/^\s*(-{3,}|\*{3,}|_{3,})\s*$/.test(line)) {
      out.push(el("hr"));
      i++;
    } else if (/^\s*>/.test(line)) {
      const quote = [];
      for (; i < lines.length && /^\s*>/.test(lines[i]); i++) quote.push(lines[i].replace(/^\s*>\s?/, ""));
      out.push(block("blockquote", quote.join("\n")));
    } else if (ITEM.test(line)) {
      const items = [];
      for (let m; i < lines.length; i++) {
        if ((m = ITEM.exec(lines[i]))) {
          // numbers after points, or the other way round, at the same depth: a new list
          if (items.length && m[1].length <= items[0].deep && !m[2] !== !items[0].number) break;
          items.push({ deep: m[1].length, number: m[2] ? Number(m[2]) : 0, text: m[3] });
        } else if (/^\s+(?!```)\S/.test(lines[i])) {
          items[items.length - 1].text += "\n" + lines[i].trim();
        } else if (lines[i].trim() || !ITEM.test(lines[i + 1] || "")) {
          break;
        }
      }
      out.push(list(items));
    } else if (tableAt(i)) {
      const t = el("table"), wrap = el("div", undefined, "scroll");
      for (let n = 0; i < lines.length && lines[i].includes("|"); i++, n++) {
        if (n === 1) continue;
        const tr = el("tr");
        for (const c of cells(lines[i])) tr.append(block(n ? "td" : "th", c, true));
        t.append(tr);
      }
      wrap.dir = "auto";
      wrap.append(t);
      out.push(wrap);
    } else {
      const some = [line];
      for (i++; i < lines.length && plain(lines[i]) && !tableAt(i); i++) some.push(lines[i]);
      out.push(block("p", some.join("\n")));
    }
  }
  // What is the same stays in place, so that marked text and a scrolled table do, too.
  out.forEach((e, i) => {
    const old = root.children[i];
    if (!old) return root.append(e);
    if (old.isEqualNode(e)) return;
    const across = old.scrollLeft;
    old.replaceWith(e);
    e.scrollLeft = across;
  });
  while (root.children.length > out.length) root.lastChild.remove();
}
