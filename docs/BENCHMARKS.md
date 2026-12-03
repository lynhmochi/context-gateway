# Benchmarks

Everything below was **measured by `benchmarks/run_benchmarks.py`** on one machine, in one run, and is stored with the
machine description in [`benchmarks/results/latest.json`](../benchmarks/results/latest.json) (original run),
[`benchmarks/results/hardening.json`](../benchmarks/results/hardening.json) (follow-up) and
[`benchmarks/results/compact.json`](../benchmarks/results/compact.json) (fill vs compact assembly). Nothing here is
hard-coded or projected. Re-run it yourself; numbers will differ on your hardware and the "self" corpus changes as this
repository changes.

**Token figures are ESTIMATES.** They are not provider billing numbers, and nothing here makes any claim about a
provider's prompt-caching behaviour. "Tokens avoided" means "tokens the gateway did not put in a package compared to a
stated baseline", counted with the gateway's counter (chars/4 heuristic) and, where stated, cross-checked with an
independent tiktoken `cl100k_base` count.

## Reproduce

```powershell
# optional: lets the independent tiktoken counter work offline after the first download
$env:TIKTOKEN_CACHE_DIR = "$PWD\logs\tiktoken-cache"
python benchmarks\run_benchmarks.py                        # everything, ~5 min
python benchmarks\run_benchmarks.py --only latency,memory  # sections: indexing latency packages compliance dedup memory wire conflicts dedup-layout cold-cli watcher
# Follow-up: install tree-sitter, sqlite-vec and embeddings-local extras. Download the pretrained model separately.
$env:HF_HUB_OFFLINE = "1"
$env:CG_TEST_SENTENCE_MODEL = "C:\models\all-MiniLM-L6-v2"   # existing local model directory
python benchmarks\run_benchmarks.py --only latency,latency-vec,memory-local,dedup,packages,packages-strict --out logs\hardening.json
# fill vs opt-in compact assembly, plus the compact threshold sweep
python benchmarks\run_benchmarks.py --only packages,packages-compact,packages-compact-sweep --out logs\compact.json
```

Corpora are copied into `logs/bench/` (gitignored); nothing outside that directory is modified. `--only` merges the
sections it runs into the existing JSON. Do not run other work while it runs: it skews the latency figures.

## Machine and method

| | |
|---|---|
| OS / CPU | Windows-11-10.0.26300, Intel64 Family 6 Model 140, 8 logical CPUs, 15.8 GB RAM |
| Software | Python 3.12.16, SQLite 3.54.1, gateway 0.1.0, mcp 2.3.0, tiktoken 0.14.0 |
| Embedder | default `hashing-v1-512` (feature hashing, no model, offline) |
| Vector backend | brute-force cosine over stored vectors |
| Runs | one run per figure (latency figures are percentiles over the stated sample); no warm-up beyond what is stated |

Corpora:

* **self**: this repository (`src/`, docs, config; 74-76 files, about 0.5 MB, about 132-136k estimated tokens). It grew
  while the benchmarks ran because docs were being written, so different sections saw 74, 75 or 76 files.
* **stdlib**: the Python 3.12 standard library, excluding tests/`site-packages`/`idlelib`/etc.: 536 files seen, 532 indexed,
  9.77 MB, 8,714 chunks, 17,872 symbols, about 2.44M estimated tokens. A realistic "large-ish repo" stand-in.

Hand-labelled ground truth (written before running, in the script): 18 tasks over the self corpus, each with the source
file(s) a human would open; 27 queries over the stdlib corpus with the module expected in the results; 30 memory
facts, each with a keyword-overlap query and a paraphrase query (`benchmarks/memory_qa.json`).

## 1. Indexing

| Corpus | Cold index | of which embedding | DB size | Re-index, nothing changed | 1 file changed | 25 files changed | Path mode, 1 file |
|---|---|---|---|---|---|---|---|
| self (76 files, 474 chunks, 787 symbols) | 1.01 s (75.2 files/s, 0.54 MB/s) | 0.32 s | 6.86 MB | 0.009 s | 0.058 s | 0.325 s | 0.072 s |
| stdlib (532 files, 8,714 chunks, 17,872 symbols) | 17.51 s (30.4 files/s, 0.56 MB/s) | 6.72 s | 118.13 MB | 0.085 s | 0.107 s | 1.405 s | 0.073 s |

Incremental indexing is content-hash based: an unchanged tree costs a stat + hash pass, a single change costs about
0.1 s even on the stdlib corpus.

*Found and fixed while benchmarking:* the embedding backfill that runs after every index used a correlated
`NOT EXISTS` over the vectors table, which cost about 0.36 s on the stdlib corpus even when nothing needed embedding
(1-file path-mode index 0.41 s). Rewriting it as `NOT IN (SELECT owner_id ...)` brought the same operation to 0.07 s.
The table above is the post-fix measurement.

## 2. Query latency (stdlib corpus, in-process, 30 queries, first sight)

| Mode | p50 | p95 | max | hit@5 (27 labelled queries) |
|---|---|---|---|---|
| lexical (FTS5/BM25) | 25.27 ms | 38.22 ms | 47.94 ms | 25/27 |
| semantic (hashing embedder) | 168.48 ms | 178.17 ms | n/a | 23/27 |
| hybrid | 191.83 ms | 228.87 ms | 265.34 ms | 23/27 |
| hybrid, repeated query (cache warm) | 0.18 ms | 0.61 ms | n/a | n/a |
| `assemble`, 4000-token budget (n=10) | 294.41 ms | 331.69 ms | n/a | n/a |

Semantic cost is dominated by the brute-force scan over 8,714 stored vectors (about 150 ms). This is the known cost of
the default backend. The cache is per process and keyed on project data
version, so it is invalidated by any index/memory write.

**Native backend follow-up:** same 8,714 chunks, 30 first-sight queries per backend, same hashing provider.
Python semantic p50/p95: 172.98/180.21 ms; `sqlite-vec` 0.1.9: 77.00/86.67 ms. Hybrid p50: 188.59 vs 93.99 ms.
Both returned a labelled file in the top five for 23/27 semantic and hybrid queries. This measures exact scans,
not an ANN index, and does not imply identical floating-point scores or scaling at larger sizes.

Over real stdio (MCP round trip, self corpus): `token_estimate` p50 1.4 ms (p95 1.73 ms); `context_search` first sight
p50 43.93 ms (p95 59.94 ms); the same search repeated (cache hit) p50 2.11 ms (p95 2.95 ms).

## 3. Context packages: size vs. the whole repository (self corpus)

18 labelled tasks, `profile=coding`. "% of whole files the package drew from" compares the package with the full size of
every file it drew content from. "Gold file as content" counts tasks where the labelled file appears in the package as
content (not just a reference).

| Budget | Mean package tokens (tiktoken) | % of full repo (about 132k est.) | % of the whole files it drew from | Gold file as content | Gold file in `context_search` top 5 | Within budget |
|---|---|---|---|---|---|---|
| 2,000 | 1,767 (1,819) | 1.34% | 11.2% | 17/18 | 16/18 | 18/18 |
| 4,000 | 3,539 (3,574) | 2.68% | 16.9% | 17/18 | 16/18 | 18/18 |
| 8,000 | 6,164 (6,122) | 4.67% | 24.4% | 17/18 | 16/18 | 18/18 |

Reading this honestly:

* The gold file is present as content in 17/18 tasks at every budget (recall 0.944). A bigger budget did **not** improve
  recall; it added more material.
* A package is **10-25% of the size of the whole files it draws from**, and **1.3-4.7% of the whole repository** (all
  estimated). Compared with "send the gold files whole" (mean 3,418 tokens) the package is 107% / 213% / 379% of that: at
  2,000 tokens it is the same order as opening the right files; at larger budgets it is *bigger*, because it fills the
  budget (about 88% utilisation) rather than stopping when the relevant content is covered. If you want minimal packages,
  pass a smaller `token_budget` or use the opt-in `compact` strategy measured below.
* The saving claim that this supports is "much smaller than shipping the repository or whole files"; it does not support
  "smaller than a human who already knows which file to open".

**Stopping-rule follow-up:** on the same 18 tasks and 4,000-token budget, raising `assembly.min_relevance` from
0.15 to 0.65 cut mean package size from 3,561 to 1,578 estimated tokens. Tasks with a labelled file delivered as
content fell from 17/18 to 13/18. A stricter score threshold trades recall for size; it does not detect when
sufficient evidence has been gathered. The default has not changed.

**Opt-in `compact` strategy** (`--only packages,packages-compact,packages-compact-sweep`, same 18 tasks, one paired
run; corpus 78 files, about 151k estimated tokens, so absolute numbers differ slightly from the table above).
Defaults `compact_relative_floor=0.5`, `compact_min_novelty=0.3`. Utilisation is package tokens / usable budget.

| Budget | Strategy | Mean package tokens | Mean utilisation | Tasks < 80% utilised | Items placed (left out as low value) | % of gold files whole | Gold file as content | Within budget |
|---|---|---|---|---|---|---|---|---|
| 2,000 | fill | 1,764 | 0.980 | 0/18 | 8.3 | 98.0% | 17/18 (0.917) | 18/18 |
| 2,000 | compact | 1,759 | 0.977 | 0/18 | 7.2 (4.3) | 97.6% | 17/18 (0.917) | 18/18 |
| 4,000 | fill | 3,556 | 0.988 | 0/18 | 12.7 | 197.7% | 17/18 (0.944) | 18/18 |
| 4,000 | compact | 3,342 | 0.928 | 3/18 | 10.4 (4.5) | 179.6% | 17/18 (0.944) | 18/18 |
| 8,000 | fill | 6,509 | 0.904 | 2/18 | 16.2 | 356.7% | 17/18 (0.944) | 18/18 |
| 8,000 | compact | 4,700 | 0.653 | 13/18 | 11.1 (5.2) | 216.3% | 17/18 (0.944) | 18/18 |

Threshold sweep (mean package tokens; gold file as content was 17/18, recall 0.944, at every setting):

| floor / min novelty | 4,000 | 8,000 |
|---|---|---|
| 0.0 / 0.0 (identical to `fill`) | 3,556 | 6,509 |
| 0.4 / 0.2 | 3,512 | 5,823 |
| 0.5 / 0.3 (default) | 3,342 | 4,700 |
| 0.6 / 0.4 | 2,825 | 3,210 |
| 0.7 / 0.5 | 2,155 | 2,239 |

* Compact shrinks packages only where relevant evidence runs out or repeats: barely at 2,000 tokens, 6% at 4,000 and
  28% at 8,000. When more relevant items exist than fit, the budget is still the binding limit.
* Unlike the `min_relevance` 0.65 floor (13/18), no setting lost a labelled file. That is weak evidence: the gold
  labels are one file per task, so this benchmark cannot see whether the callers, docs or tests that compact leaves
  out were needed. `fill` therefore stays the default and `compact` is opt-in.

## 4. Budget compliance (the `token_budget` guarantee)

Sweep of 8 budgets (200-32,000) x 18 tasks on self (144 packages) and the stdlib corpus (80 packages).

| Corpus / counter mode | Within the budget by the gateway's own counter | Independent tiktoken: within requested budget | Independent tiktoken: within usable budget\* |
|---|---|---|---|
| self, heuristic (default) | 144/144 (max used/budget 0.90) | 141/144 (max 1.035x) | 108/144 |
| self, `tiktoken_mode` on | 144/144 | 144/144 (max 0.90) | 144/144 |
| stdlib, heuristic | 80/80 | 73/80 (max 1.074x) | 52/80 |

\* "usable" = requested budget minus the profile's `headroom` fraction (a safety margin the assembler keeps unused). The
assembler targets the usable figure, so the "usable" column shows how far the heuristic counter drifts from the
independent count at the point the assembler stops; the "requested budget" column is the number a caller actually cares
about.

* The gateway never exceeds the budget **as measured by its own counter**. The default chars/4 counter under-counts dense
  code: on 400 stdlib chunks the ratio heuristic/tiktoken has mean 1.089 but p5 0.67 and p95 1.355 (ratio < 1 means the
  heuristic *under*-counts, the risky direction), i.e. per-chunk error is about -33% to +36%.
* Consequence: with the default heuristic a package can exceed the requested budget by up to about 7% on dense code
  (measured 1.074x worst case on stdlib). **For a hard guarantee set `tokens.tiktoken_mode: auto`** (needs a one-time
  encoding download or a populated `TIKTOKEN_CACHE_DIR`); with it every package in the sweep was within budget.
* Every output labels token counts as `estimate` / names the counter used.

## 5. Deduplication (`context_deduplicate`, 160 items built from real stdlib chunks)

Measured twice on the same items: the code at `2da75ae` (case/whitespace-folding equivalence) and the conservative
rule (`dedup` and `dedup_baseline_case_folding_2da75ae` in `hardening.json`).

| Case | `2da75ae` (folding) | conservative, no `language` | conservative, `language="python"` |
|---|---|---|---|
| exact copies dropped | 20/20 | 20/20 | 20/20 |
| trailing spaces on every line + blank lines dropped | 10/10 | 0/10 | 6/10 |
| appended `# reviewed` comment dropped | 10/10 | 0/10 | 0/10 |
| one-number-changed variants kept | 20/20 | 20/20 | 20/20 |
| string-literal case changed (`"Foo"` -> `"fOO"`) kept | **0/10** | 10/10 | 10/10 |
| distinct originals kept | 90/90 | 90/90 | 90/90 |
| items flagged `similar_but_different` | 21 | 51 | 45 |
| tokens before -> after (estimated) | 50,878 -> 35,204 | 50,878 -> 44,624 | 50,878 -> 42,799 |

The folding rule erased a real difference in all 10 case-changed literals (data loss). Equivalence is now claimed only
when certain: byte-identical; identical after unifying line endings and dropping leading blank lines and trailing
whitespace of the whole item; or, for items
declared Python, identical Python tokens (only spacing between tokens, trailing whitespace outside literals and blank
lines differ; case, indentation, string literals, f-strings and comments are compared exactly; anything that does not
tokenize is kept). The 4 trailing-space variants still kept in the Python pass put the spaces inside docstrings, so the
string values really differ. The cost of certainty on this corpus is 9,420 (no language) or 7,595 (Python) extra
estimated tokens versus the folding rule; anything not dropped is listed in `similar_but_different` with the first
difference so a caller can decide. This is not a general test of semantic equivalence.

### Follow-up packages with `previous_context_ids` (self corpus, 6 task pairs, budget 4,000)

The self corpus is this repository's own source, so these figures move when the code changes (re-measured with the
conservative dedup; identical with the `2da75ae` dedup on the same corpus).

| Metric | Value |
|---|---|
| Package B tokens, without `previous_context_ids` | mean 3,551 |
| Package B tokens, with `previous_context_ids` | mean 3,542 |
| Tokens avoided (items already delivered, estimated) | mean 1,435 |
| Items in plain B that were already delivered in A | 5.2 of 11.8 |
| Items re-sent at the same or lower detail as before | **0** |
| Items re-sent at a *richer* detail than before | 8 (across the 6 pairs) |

The total size does not drop: the assembler refills the freed budget with new material. What the receipt provides is that
nothing already delivered is repeated at the same or lower fidelity. The 8 "richer" resends are intended behaviour: an
item delivered earlier only as a reference/condensed entry is re-sent as full content when the new task needs it.

## 6. Memory retrieval accuracy (81 memories: 30 targets + 51 distractor stdlib docstrings)

| Mode / query type | recall@1 | recall@3 | recall@10 | MRR@10 | p50 latency (tool) |
|---|---|---|---|---|---|
| lexical / keyword overlap | 1.000 | 1.000 | 1.000 | 1.000 | 4.51 ms |
| lexical / paraphrase | 0.067 | 0.133 | 0.233 | 0.108 | n/a |
| semantic / keyword overlap | 1.000 | 1.000 | 1.000 | 1.000 | 2.84 ms |
| semantic / paraphrase | 0.000 | 0.000 | 0.000 | 0.000 | n/a |
| hybrid / keyword overlap | 1.000 | 1.000 | 1.000 | 1.000 | 5.98 ms |
| hybrid / paraphrase | 0.067 | 0.133 | 0.233 | 0.108 | 8.32 ms |

**The default embedder does not understand meaning.** Feature hashing over n-grams matches surface overlap; for
paraphrases that share no vocabulary with the stored text it found none of the targets (semantic recall 0.0). When
the query shares words with the memory, retrieval is perfect on this small set. For real paraphrase recall configure an
embedding provider. In the follow-up, `sentence-transformers` 6.3.0 ran pretrained `all-MiniLM-L6-v2`
(revision `1110a243`, 384 dimensions) locally with Hub access disabled. Using the same facts, distractors and
queries, semantic paraphrase recall@1/@3/@10 was 0.633/0.700/0.700 (MRR@10 0.661); hybrid paraphrase
recall@10 was 0.633. Semantic keyword recall@1 was 1.000. These results concern one model and this small set;
the OpenAI-compatible provider is still tested only with a local fake HTTP server.

## 7. Wire size over real stdio (self corpus)

| Call | Text content block (chars) | Structured content (chars) |
|---|---|---|
| `context_search(limit=5, stage=chunk)` | 10,829 | 10,126 |
| `context_assemble(budget=3000)` | 15,740 | 14,723 |
| `project_get_state` | 1,423 | 1,099 |
| `token_estimate` | 501 | 431 |

In every call the text block was a JSON copy of the structured content. The MCP SDK emits both, so **if a host forwards
both to the model the wire cost is about 2x** the structured size. This is a property of the SDK/host, not something the
gateway's token accounting controls; the budget applies to the *package*, not the envelope. For `context_assemble` the
whole response was 1.46x the package text (receipt, budget summary, notes and omitted list are extra). The default
`output="text"` mode caps `omitted` at 10 compact entries to limit this.

## 8. Memory conflict flags (80 hand-labelled pairs, `benchmarks/conflict_pairs.json`)

Pairs were written before the rules were changed and are not relabelled to fit them: 46 genuine conflicts
(negation, numbers, antonym, choice, reversal, bounds, multi-sentence, 8 paraphrases with no lexical cue) and 34 benign
pairs (format variants, different scopes, extensions, refinements, same-direction restatements). Run with
`python benchmarks\run_benchmarks.py --only conflicts`; no services are used.

| Rule set | flagged TP / FP / FN / TN | precision | recall | false-positive rate |
|---|---|---|---|---|
| before (whole-text negation, raw number strings) | 35 / 17 / 11 / 17 | 0.673 | 0.761 | 0.500 |
| after, every finding (low-confidence included) | 37 / 5 / 9 / 29 | 0.881 | 0.804 | 0.147 |
| after, high-confidence only (what `on_conflict="reject"` blocks on) | 37 / 0 / 9 / 34 | 1.000 | 0.804 | 0.000 |

What changed: formatting variants of one value no longer count as different (`1,000`/`1000`, `5`/`5.0`, `five`/`5`,
`5 s`/`5000 ms`, `2 MB`/`2048 KB` under either decimal or binary kilo, `3.12`/`3.12.1`, `> 17`/`>= 18`, `at least 18`/`>= 18`),
while `5 seconds` vs `5 minutes` is now caught; contractions (`don't`, `aren't`) count as negation; a negation only
counts when a negated clause restates (>= 60 % of the terms of) a clause on the other side, so an extra negated
sentence about something else is an extension, not a contradiction. Findings whose titles share a head noun but carry
different qualifiers the other statement never mentions ("Billing storage" vs "Reporting storage") are still recorded
but marked `confidence: "low"` and never block `on_conflict="reject"`.

Honest residue: the 8 paraphrase pairs stay missed (no lexical cue; not claimed solvable), `cho-7` (different
title *and* wording, fewer than two shared topic terms) stays missed, and `para-3` was previously flagged only because a
negation word appeared elsewhere in the text, an accident the clause rule removes. The 5 flagged-but-low-confidence
scope pairs are the price of not suppressing true conflicts that merely have different titles. The fixture is small and
hand-made by the implementer: treat the figures as a regression floor, not as field accuracy.

## 9. Brace-language layout dedup (150 real JavaScript files, independent parser as oracle)

`python benchmarks\run_benchmarks.py --only dedup-layout` (needs `node`; corpus = the `node_modules` JS shipped with
node, or `CG_BENCH_JS_DIR`). `benchmarks/js_layout_oracle.mjs` mutates each file and parses original and mutant with
Node's bundled acorn 8.19, an independent JS parser (`same_ast` ignores positions). Layout operations (insert/remove
spaces, re-indent, insert blank lines, add trailing spaces) and content operations (change a number, string,
identifier case; delete a token; insert or join lines; add a space inside a template literal; edit a comment) give
9,370 mutants. The gateway drops a mutant only when `context_deduplicate(language="javascript")` reports a
`near_duplicate` of the original.

| Measure | Result |
|---|---|
| False drops (mutant dropped although acorn's AST differs) | **0 of 6,104 content mutants** |
| Layout mutants with an identical AST | 3,255 |
| Dropped by the previous rule (outer whitespace only, no language rule) | 0 |
| Dropped by the token key | 3,193 (98 %), about 2.15 M estimated tokens (chars/4) |
| Files whose original could be keyed | 148 of 150 (the 2 others contain nested template literals) |

Per operation (dropped / same-AST mutants): indent 758/765, blank lines 881/894, trailing spaces 881/894, spaces
673/702. Content operations: 0 drops in every category. The 62 undropped layout mutants are 2 files the lexer refuses
(nested template literals) and spaces the key deliberately keeps (inside `${ }` templates, `.#private`, `from'x'`,
next to a number such as `1 .toString()`). Insert-newline
and join-lines mutants that kept the AST (878 and 753) are correctly *not* dropped: a line break can end a statement
(ASI), so every line break is kept. Unit tests (`tests/test_dedup_layout.py`) cover the same families for Java, Go,
Rust, C, C++, C#, Kotlin and TypeScript (adversarial: numbers, case, literals, comments, templates, raw strings,
lifetimes, preprocessor lines, regex literals, `a - -b`) plus prose and unsupported languages, where indentation,
double spaces, trailing double-space line breaks, tables and code fences stay significant and are kept. Only JavaScript
has an independent-parser check; the other languages rely on those unit tests. Python figures from section 5 are
unchanged (44,624 tokens after dedup without `language`, re-run after this change).

## 10. One-shot CLI cost vs a cross-process cache, and real file-watcher latency

`python benchmarks\run_benchmarks.py --only cold-cli,watcher` (`benchmarks/ops_timing.py`). Source copy of this
repository (about 100 files), 8 distinct queries, Windows, Python 3.12.

| Measure | Value |
| --- | --- |
| `context-gateway project list` (process start + CLI import, no retrieval) | 0.43 s |
| `context-gateway search "<q>"`, one fresh process, median of 8 | 1.14 s |
| same search inside a warm process, cache miss / hit | 36 ms / 0.16 ms |
| retrieval share of a one-shot search | 3.2 % |
| one-shot overhead that is neither start-up nor retrieval | 0.68 s |

A cross-process result cache could remove at most the 36 ms retrieval (3 %) from a 1.14 s run, and would need its own
invalidation and file-permission story, so none was built. The overhead is importing the MCP SDK through
`server.tools_context` from the CLI's `search_response` import; that is not a listed weakness and was left unchanged.
Long-lived `serve` processes already have the in-process cache.

Watcher (debounce 0.3 s, real `watchdog` observer, 8 single writes, then 200 writes at 5 ms spacing):

| Observer timeout | Single write to searchable (median / max) | 200-file burst |
| --- | --- | --- |
| watchdog default 1.0 s (before) | 1.33 s / 1.36 s | 1-2 index runs, 200/200 indexed |
| 0.1 s (now) | 0.45 s / 0.47 s | 1 index run, 200/200 indexed, 0 errors |

On Windows watchdog's emitter holds events for its timeout before delivering them (trace: event delivered 1.00 s
after the write at the default, 0.11 s at 0.1 s); our scheduling adds the debounce and a 13 ms single-file index. The
deterministic scheduling tests (`tests/test_watcher_clock.py`) use an injected clock; one real-time test keeps the
single-write delay under 1.2 s and fails (1.33 s) if the old timeout returns.

## 11. `code_find_references`: lexical vs Python syntax analysis, scored against Jedi

`python benchmarks\run_benchmarks.py --only refs` (`benchmarks/refs_eval.py`). Three real corpora indexed with the
gateway: this repository (`src`, `tests`, `benchmarks`), the installed `_pytest` and the installed `mcp` package. 60
symbols per corpus (hash-ordered Python definition names of length >= 4 that the old lexical search matched on at least
3 lines), 180 in total, of which 27 are names defined in more than one place. Ground truth is Jedi 0.20.1
`get_references` run at **every** definition of the name, scored per `(path, line)`. Jedi is an imperfect oracle (it
cannot always infer receivers), so precision figures are a lower bound; they are for comparison between the two methods,
not absolute accuracy. "code lines" are the types `definition`, `import`, `call`, `reference`; strings and comments are
returned separately, typed and ranked last.

| | lexical (before) | syntax analysis, code lines |
| --- | --- | --- |
| lines returned (180 symbols) | 3,108 | 1,352 (+ 1,069 typed string/comment lines) |
| precision, micro | 23.1 % | 53.1 % |
| precision, macro (mean per symbol) | 57.9 % | 73.4 % |
| recall vs Jedi, micro / macro | 100 % / 100 % | 100 % / 100 % |
| true lines lost by the filters | n/a | 0 |
| median latency, cold / warm | 0.6 ms | 14-22 ms / 11-14 ms |

Where the filter acted (23 symbols) precision went from 5.5 % to 37.8 % micro with no lost line; where it had nothing to
remove (157 symbols) it is unchanged in kind (44.8 % to 56.6 %: only strings and comments left the code list). The
first run lost 5 Jedi-proven lines (a function-local `from m import name` that was treated as a shadow of the module
symbol); that case is fixed and covered by a test, and the figures above are from the re-run. Latency is the cost of
re-reading and parsing the candidate files from disk (so results reflect edits made after indexing); parses are cached by
content hash. Without `root`, or for files that do not parse, the previous chunk-regex path is used and the output says
so in `syntax_analysis`.

## 12. Warm vs per-request language server (`code.lsp_idle_s`)

`python benchmarks\run_benchmarks.py --only lsp-warm` (`benchmarks/lsp_warm.py`). python-lsp-server 1.15.0 / Jedi 0.20.1,
Python 3.12 on Windows. For two corpora (this repository and the installed `_pytest`), 12 hash-ordered symbols each with
exactly one indexed Python definition (and at least 3 lexical matches) are resolved position-less through the index,
once with `lsp_idle_s = 0` (the previous behaviour: a new server process for every request) and once with a warm session
(`lsp_idle_s = 300`).

| | this repo (12 symbols) | `_pytest` (12 symbols) |
| --- | --- | --- |
| per-request median / p90 / max | 987 / 1,577 / 3,518 ms | 1,094 / 2,174 / 2,646 ms |
| warm, first request | 832 ms | 968 ms |
| warm, later requests median / p90 / max | 148 / 307 / 1,601 ms | 111 / 523 / 574 ms |
| identical result sets, warm vs per-request | 12 / 12 | 12 / 12 |
| processes started: per-request / warm | 12 / 1 | 12 / 1 |
| server resident memory after the first request / after all 12 | 52.8 / 113.0 MB | 57.3 / 100.0 MB |
| server lines vs syntax analysis | 36 vs 68 (server missed 0 that the syntax analysis found; syntax returned 32 more) | 74 vs 89 (0 missed; 15 more) |

Reading: the warm session removes the process start and Jedi project load (about 0.85 s); later requests still cost
0.1-0.5 s because Jedi resolves references over the project on each call (this is not a cache of results). Memory is
whatever Jedi holds for the corpus: it is bounded in lifetime (idle expiry, 30 min age, at most 2 sessions) and was
measured at about 100-113 MB here, not capped in size. The "syntax lines the server does not return" are the string,
comment and unresolved-receiver lines that Section 11 types separately; the server is stricter by design. Staleness
is covered by tests (`tests/test_lsp_sessions.py` with a stand-in server; `tests/test_lsp.py` with the real server:
edits, new files and deletions between requests are observed) and by a probe in which one initialised pylsp saw all five
on-disk changes made between requests. Timing is one run on one machine.

## 13. `code_find_references` for JavaScript/TypeScript: lexical vs tree-sitter syntax analysis, scored against the TypeScript checker

`python benchmarks\run_benchmarks.py --only js-refs` (`benchmarks/jsrefs_eval.py`, `benchmarks/ts_refs_oracle.mjs`; needs
`node` + `npm`, installs the public `typescript` 5.9.3 package into the work directory). Four real corpora indexed with
the gateway, none written for the benchmark: the JavaScript of the npm CLI that ships with Node (`lib` 137 files,
`@npmcli/arborist` 64, `semver` 50) and the TypeScript sources of rxjs 7.8.1 (`src`, 251 files). 60 hash-ordered symbols
per corpus (indexed JS/TS definition names of length >= 4 that the old lexical search matched on at least 3 lines), 240
in total (180 JS, 60 TS), 31 of them names defined in more than one place. Ground truth is the TypeScript language
service `findReferences` at **every definition of the name that the gateway's own index holds** (so a local variable
that merely reuses the name is not part of the truth), scored per `(path, line)`. The checker works on plain
JavaScript only through inference, so precision is a lower bound for JS; the figure to read is recall (does a filter drop
a line the checker proves is a reference?).

| | lexical (before) | syntax analysis, code lines | + typed string/comment lines |
| --- | --- | --- | --- |
| lines returned (240 symbols) | 6,058 | 2,925 | 5,189 |
| precision, micro | 23.2 % | 47.6 % | 27.1 % |
| precision, macro (mean per symbol) | 63.2 % | 79.4 % | 64.0 % |
| recall vs the checker, micro / macro | 100 % / 100 % | 98.9 % / 99.1 % | 99.9 % / 99.9 % |
| true lines lost by the filters | n/a | 0 | 0 |
| JS only (180 symbols): precision micro / recall micro | 19.2 % / 100 % | 36.4 % / 100 % | 23.5 % / 100 % |
| TS only (60 symbols): precision micro / recall micro | 34.3 % / 100 % | 93.4 % / 97.3 % | 35.6 % / 99.8 % |
| median latency per query | 0.3-0.6 ms | 3.7-22.8 ms per corpus (parse cache warm across the run) | |

"Code lines" are `definition`, `import`, `call`, `reference`; strings, template/JSX text, regex literals and comments are
typed and ranked last. The 1.0 % of checker-proven lines that only the last column returns are references inside string
literals or comments (JSDoc `@param`, `keyof`-style string keys); they are still returned, typed `string`/`comment`.
Where the syntax filter acted (67 symbols) precision rose from 10.8 % to 26.0 % micro with nothing lost. The first
version lost 3 checker-proven lines (`const { target } = this` and `{ error, complete }` shorthand properties read the
property as well as binding a local); both are now handled and pinned by tests (`tests/test_jsrefs.py`). Without a
grammar, for a file with syntax errors, a lone `\r` line break or a file over 600 kB, the chunk-regex path is used and
`syntax_analysis` reports `js_files_regex_fallback`. This is name-based scope analysis, not type inference: same-named
members of different classes are not distinguished, and a property whose receiver is not `this`, an imported module
or a `module.exports`/`exports` object is dropped only when no class/interface/object member of that name is declared in
the candidate files.

## Known limits of these benchmarks

* One machine, one run per figure; no confidence intervals. Differences of a few percent are noise.
* The self corpus is a moving target (74-76 files across sections) and tasks were labelled by the implementer.
* Hand-labelled retrieval sets are small (18 tasks, 27 queries, 30 memory facts).
* No comparison against other tools or against an LLM actually answering with/without the package: answer quality is
  **not** measured, only package size, gold-file presence and budget compliance.
* Estimated token counts only; no provider billing data was used.
