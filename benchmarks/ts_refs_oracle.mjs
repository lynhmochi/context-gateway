// Reference oracle for the JS/TS reference benchmark: the TypeScript language service (checker-based find-references).
// Usage: TS_ORACLE_DIR=<dir containing node_modules/typescript> node ts_refs_oracle.mjs <corpus-dir> <defs.json> <out.json>
// defs.json maps an identifier name to the definitions the gateway's own index holds for it: {name: [[relpath, line], ...]}.
// For each definition the oracle finds the declaration of that name on that line (a function/class/method/property/
// variable/... declaration, or a CommonJS/prototype `x.name = ...` assignment) and collects the checker's findReferences
// result; the output maps each name to the union of "relative/path:line" strings over its definitions. Only files inside
// the corpus are reported. Run it only on a copy of a corpus: it reads the files.
import { createRequire } from "node:module";
import fs from "node:fs";
import path from "node:path";

const [dir, defsFile, outFile] = process.argv.slice(2);
const require = createRequire(path.join(process.env.TS_ORACLE_DIR, "x.js"));
const ts = require("typescript");
const root = path.resolve(dir);
const defs = JSON.parse(fs.readFileSync(defsFile, "utf8"));

const EXT = new Set([".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"]);
const files = [];
(function walk(d) {
  for (const e of fs.readdirSync(d, { withFileTypes: true })) {
    if (e.name === "node_modules" || e.name.startsWith(".")) continue;
    const p = path.join(d, e.name);
    if (e.isDirectory()) walk(p);
    else if (EXT.has(path.extname(e.name)) && !e.name.endsWith(".d.ts")) files.push(p);
  }
})(root);

const host = {
  getScriptFileNames: () => files,
  getScriptVersion: () => "1",
  getScriptSnapshot: (f) => (fs.existsSync(f) ? ts.ScriptSnapshot.fromString(fs.readFileSync(f, "utf8")) : undefined),
  getCurrentDirectory: () => root,
  getCompilationSettings: () => ({ allowJs: true, checkJs: false, target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS,
    moduleResolution: ts.ModuleResolutionKind.Node10, jsx: ts.JsxEmit.Preserve, noEmit: true, skipLibCheck: true, types: [],
    maxNodeModuleJsDepth: 0, noLib: false }),
  getDefaultLibFileName: (o) => ts.getDefaultLibFilePath(o),
  fileExists: ts.sys.fileExists, readFile: ts.sys.readFile, readDirectory: ts.sys.readDirectory,
  directoryExists: ts.sys.directoryExists, getDirectories: ts.sys.getDirectories,
};
const ls = ts.createLanguageService(host, ts.createDocumentRegistry());
const program = ls.getProgram();
const inCorpus = new Set(files.map((f) => path.resolve(f)));
const rel = (f) => path.relative(root, path.resolve(f)).split(path.sep).join("/");

const DECL = new Set([
  ts.SyntaxKind.FunctionDeclaration, ts.SyntaxKind.ClassDeclaration, ts.SyntaxKind.MethodDeclaration,
  ts.SyntaxKind.PropertyDeclaration, ts.SyntaxKind.VariableDeclaration, ts.SyntaxKind.InterfaceDeclaration,
  ts.SyntaxKind.TypeAliasDeclaration, ts.SyntaxKind.EnumDeclaration, ts.SyntaxKind.GetAccessor, ts.SyntaxKind.SetAccessor,
  ts.SyntaxKind.PropertySignature, ts.SyntaxKind.MethodSignature, ts.SyntaxKind.EnumMember, ts.SyntaxKind.ModuleDeclaration,
  ts.SyntaxKind.PropertyAssignment, ts.SyntaxKind.ShorthandPropertyAssignment, ts.SyntaxKind.FunctionExpression,
  ts.SyntaxKind.ClassExpression, ts.SyntaxKind.Constructor,
]);

const byRel = new Map();
for (const sf of program.getSourceFiles()) if (inCorpus.has(path.resolve(sf.fileName))) byRel.set(rel(sf.fileName), sf);

// the declaration of `name` on `line` (the index records the line of the declaration's first token, which may be a
// modifier/decorator line above the name)
function declarationAt(sf, name, line) {
  let best = null;
  (function visit(node) {
    const nm = node.name;
    let id = null;
    if (nm && ts.isIdentifier(nm) && nm.text === name && DECL.has(node.kind)) id = nm;
    else if (ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
             ts.isPropertyAccessExpression(node.left) && node.left.name.text === name) id = node.left.name;
    if (id) {
      const at = sf.getLineAndCharacterOfPosition(id.getStart(sf)).line + 1;
      const start = sf.getLineAndCharacterOfPosition(node.getStart(sf)).line + 1;
      if ((at === line || start === line) && (best === null || at < best.at)) best = { at, pos: id.getStart(sf) };
    }
    ts.forEachChild(node, visit);
  })(sf);
  return best;
}

const out = {};
let resolved = 0;
let total = 0;
for (const [name, where] of Object.entries(defs)) {
  const lines = new Set();
  let found = 0;
  for (const [file, line] of where.slice(0, 12)) {
    total++;
    const sf = byRel.get(file);
    const decl = sf ? declarationAt(sf, name, line) : null;
    if (!decl) continue;
    found++;
    resolved++;
    let groups;
    try { groups = ls.findReferences(sf.fileName, decl.pos) || []; } catch { continue; }
    for (const g of groups) {
      for (const r of g.references) {
        if (!inCorpus.has(path.resolve(r.fileName))) continue;
        const rsf = program.getSourceFile(r.fileName);
        lines.add(rel(r.fileName) + ":" + (rsf.getLineAndCharacterOfPosition(r.textSpan.start).line + 1));
      }
    }
  }
  if (found) out[name] = { declarations: found, lines: [...lines].sort() };
}
fs.writeFileSync(outFile, JSON.stringify({ typescript: ts.version, files: files.length, symbols: out, definitions_resolved: resolved, definitions_total: total }));
console.log(`typescript ${ts.version}: ${files.length} files, ${resolved}/${total} indexed definitions resolved to a declaration`);
