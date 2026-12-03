// Mutation oracle for the brace-language dedup key, using Node's bundled acorn as an independent JS parser.
// Usage: node --expose-internals js_layout_oracle.mjs <dir-with-js> <out.json> [files=150] [seed=7] [per-kind=6]
// Writes records {file, kind: "layout"|"content", op, same_ast, b} where b is the mutated source. Whether two sources are
// "the same program" is decided by comparing their acorn ASTs (positions removed, literal `raw` kept).
import { createRequire } from "node:module";
import fs from "node:fs";
import path from "node:path";

const require = createRequire(import.meta.url);
const acorn = require("internal/deps/acorn/acorn/dist/acorn");
const [dir, outPath, nFiles = "150", seed = "7", perKind = "6"] = process.argv.slice(2);

function rng(a) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rand = rng(Number(seed));
const pick = (xs) => xs[Math.floor(rand() * xs.length)];

const OPTS = { ecmaVersion: "latest", allowHashBang: true, allowReturnOutsideFunction: true, allowAwaitOutsideFunction: true,
               allowImportExportEverywhere: true };
function ast(src) {
  for (const sourceType of ["module", "script"]) {
    try {
      return JSON.stringify(acorn.parse(src, { ...OPTS, sourceType }), (k, v) => (k === "start" || k === "end" ? undefined : v));
    } catch { /* try the next source type */ }
  }
  return null;
}
function tokens(src) {
  const toks = [], comments = [];
  try {
    for (const t of acorn.tokenizer(src, { ...OPTS, sourceType: "module", onComment: (b, text, s, e) => comments.push([s, e]) })) {
      if (t.type.label !== "eof") toks.push(t);
    }
  } catch { return null; }
  return { toks, comments };
}
function files(root) {
  const out = [];
  const walk = (d) => {
    for (const e of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, e.name);
      if (e.isDirectory()) walk(p);
      else if (/\.(js|mjs|cjs)$/.test(e.name)) out.push(p);
    }
  };
  walk(root);
  return out.sort();
}

const all = files(dir).filter((p) => { const n = fs.statSync(p).size; return n >= 300 && n <= 9000; });
const chosen = [];
while (chosen.length < Number(nFiles) && all.length) chosen.push(all.splice(Math.floor(rand() * all.length), 1)[0]);

const records = [];
for (const file of chosen) {
  const src = fs.readFileSync(file, "utf8").replace(/\r\n/g, "\n");
  const base = ast(src);
  const tk = tokens(src);
  if (base === null || tk === null) continue;
  const { toks, comments } = tk;
  const gaps = [];
  for (let i = 1; i < toks.length; i++) {
    const s = toks[i - 1].end, e = toks[i].start;
    const text = src.slice(s, e);
    if (/^[ \t]*$/.test(text) && !(toks[i - 1].type.label === "template" || toks[i].type.label === "template")) gaps.push({ s, e, text });
  }
  const indents = [];
  for (let i = 1; i < toks.length; i++) {
    const s = toks[i - 1].end, e = toks[i].start;
    const text = src.slice(s, e);
    if (/^[ \t]*\n[ \t\n]*$/.test(text)) indents.push({ s, e, text });
  }
  const add = (kind, op, b) => {
    if (b === src) return;
    records.push({ file, kind, op, same_ast: ast(b) === base, b });
  };
  const tries = Number(perKind);
  for (let k = 0; k < tries; k++) {
    if (gaps.length) {
      const g = pick(gaps);
      add("layout", "space", src.slice(0, g.s) + pick(["", " ", "  ", "\t", " \t "]) + src.slice(g.e));
    }
    if (indents.length) {
      const g = pick(indents);
      const nl = g.text.lastIndexOf("\n");
      add("layout", "indent", src.slice(0, g.s) + g.text.slice(0, nl + 1) + pick(["", "  ", "\t", "      "]) + src.slice(g.e));
      add("layout", "blank-line", src.slice(0, g.s) + g.text.slice(0, nl + 1) + "\n" + g.text.slice(nl + 1) + src.slice(g.e));
      add("layout", "trailing-space", src.slice(0, g.s) + "  " + g.text + src.slice(g.e));
    }
  }
  const by = (label) => toks.filter((t) => t.type.label === label);
  const nums = by("num"), strs = by("string"), names = by("name"), tmpl = by("template");
  const edit = (t, text) => src.slice(0, t.start) + text + src.slice(t.end);
  for (let k = 0; k < tries; k++) {
    if (nums.length) { const t = pick(nums); const raw = src.slice(t.start, t.end);
      const i = Math.floor(rand() * raw.length); const c = raw[i];
      const repl = /[0-9]/.test(c) ? String((Number(c) + 1) % 10) : (c === c.toLowerCase() ? c.toUpperCase() : c.toLowerCase());
      add("content", "number", edit(t, raw.slice(0, i) + repl + raw.slice(i + 1))); }
    if (strs.length) { const t = pick(strs); const raw = src.slice(t.start, t.end);
      add("content", "string", edit(t, raw.slice(0, 1) + " " + raw.slice(1))); }
    if (names.length) { const t = pick(names); const raw = src.slice(t.start, t.end);
      add("content", "case", edit(t, raw[0] === raw[0].toLowerCase() ? raw[0].toUpperCase() + raw.slice(1) : raw[0].toLowerCase() + raw.slice(1))); }
    if (toks.length > 2) { const i = 1 + Math.floor(rand() * (toks.length - 2)); const t = toks[i];
      add("content", "delete-token", src.slice(0, t.start) + src.slice(t.end)); }
    if (gaps.length) { const g = pick(gaps); add("content", "insert-newline", src.slice(0, g.s) + "\n" + src.slice(g.e)); }
    if (indents.length) { const g = pick(indents); add("content", "join-lines", src.slice(0, g.s) + " " + src.slice(g.e)); }
    if (tmpl.length) { const t = pick(tmpl); const raw = src.slice(t.start, t.end);
      add("content", "template-space", edit(t, raw + " ")); }
    if (comments.length) { const [s, e] = pick(comments); add("content", "comment-text", src.slice(0, s + 2) + "x" + src.slice(s + 2)); }
  }
}
fs.writeFileSync(outPath, JSON.stringify({ files: chosen.length, records }));
console.log(`wrote ${records.length} mutations from ${chosen.length} files`);
