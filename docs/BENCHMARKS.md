# Benchmarks

These are **historical measurements**, made by `benchmarks/run_benchmarks.py` and the named oracle/experiment
harnesses below. The original run is stored with its machine description in
[`benchmarks/results/latest.json`](../benchmarks/results/latest.json),
[`benchmarks/results/hardening.json`](../benchmarks/results/hardening.json) (follow-up) and
[`benchmarks/results/compact.json`](../benchmarks/results/compact.json) (fill vs compact assembly); later results and
counterexamples are recorded in the sections below. Consolidation did not rerun these benchmarks or change their
numerical results. Restored experiments are opt-in, not new performance claims. Re-run the harnesses yourself;
numbers will differ on your hardware and the "self" corpus changes as this repository changes.

**Token figures are ESTIMATES.** They are not provider billing numbers, and nothing here makes any claim about a
provider's prompt-caching behaviour. "Tokens avoided" means "tokens the gateway did not put in a package compared to a
stated baseline", counted with the gateway's counter (chars/4 heuristic) and, where stated, cross-checked with an
independent tiktoken `cl100k_base` count.

## Reproduce

```powershell
# optional: lets the independent tiktoken counter work offline after the first download
$env:TIKTOKEN_CACHE_DIR = "$PWD\logs\tiktoken-cache"
python benchmarks\run_benchmarks.py                        # everything, ~5 min
python benchmarks\run_benchmarks.py --only latency,memory  # sections: indexing latency packages compliance dedup memory wire agent-wire conflicts cold-cli watcher refs lsp-warm js-refs packages-secondary memory-http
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

*Historical:* measured before keyword ranking became project-local. A single-project database still ranks through the
persistent FTS table, but a shared database builds a connection-local index for each searched project on first use. These
numbers were not rerun for that change.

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
  (measured 1.074x worst case on stdlib). **For budgets counted with a real tokenizer set `tokens.tiktoken_mode: auto`**
  (needs a one-time encoding download or a populated `TIKTOKEN_CACHE_DIR`); with it every package in the sweep was within
  budget. That count is exact only for models using the configured encoding (default cl100k_base); for other models it
  is still an estimate, and it never includes the MCP/JSON envelope or provider billing.
* tiktoken counts every text whatever its size (the former 2,000,000-character cut-over to chars/4, which kept the
  tiktoken label, was removed; measured ~0.12 s for 2,000,001 chars and ~1 s for 8.1M chars of code).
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

The folding rule erased a real difference in all 10 case-changed literals (data loss). Default dedup claims equivalence only
when certain: byte-identical; or, for prose only, identical after unifying line endings and dropping leading blank
lines and trailing whitespace of the whole item. (At the time of this table a Python token-stream rule also applied to
items declared Python; it was removed by the audit remediation because blank-line variants return different
`f_lineno`, so declared-Python items are now compared byte for byte.) The cost of certainty on this corpus is 9,420 (no language) or 7,595 (Python) extra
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
at that checkpoint the OpenAI-compatible provider had only a local fake-server check. The later real loopback HTTP
runs are recorded below under "Real HTTP embedding provider"; no vendor endpoint was exercised.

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

### Agent-side cost: what lands in the agent's context

What matters to an agent is what its host puts in the model's context, because every token there is re-read on each
later turn. That is not the size of the SDK result. A probe server ([`benchmarks/host_forwarding_probe.py`](../benchmarks/host_forwarding_probe.py))
was run through Copilot CLI 1.0.126-4 (`copilot -p`, debug log) and the `tool_result` the host sent to the model was read:

| Tool returned | Sent to the model |
|---|---|
| text block = compact JSON of `structuredContent` | one compact copy of the JSON |
| text block = pretty-printed JSON of `structuredContent` | one compact copy of the JSON |
| text block `PACKAGE-RAW-TEXT-ZZZ`, `structuredContent` `{"v":"x","n":1}` | `PACKAGE-RAW-TEXT-ZZZ\n\n{"v":"x","n":1}` (text, then compact structured) |

So on this host the duplicated JSON of the table above is not paid twice, and the cost of a default `context_assemble`
reply is its structured envelope, in which the package is JSON-escaped (about +16% size) and followed by a receipt, an
omitted list and timings. Other hosts (VS Code, other CLIs) were not measured and may forward only one of the two.
`server.response_detail: lean` therefore returns the package as the raw text block plus a footer and a minimal
`structuredContent`. It is opt-in because a host that forwards only `structuredContent` would then not show the package.

`python benchmarks\run_benchmarks.py --only agent-wire --out benchmarks\results\agent_wire.json` measures the two
listed effects with the independent tiktoken `cl100k_base` count (ESTIMATES), using the forwarding rule above, on the
self corpus: `context_assemble(task, token_budget=3000, strategy="compact")` for the first 8 labelled tasks, and the
`tools/list` payload with and without the pydantic `title` annotations (the "titles kept" run patches `strip_titles` out).

| Measurement | Before | After | Change |
|---|---|---|---|
| `tools/list` payload, 26 tools (input schemas 8,326 → 7,172; output schemas 14,049 → 11,069; descriptions 2,144 unchanged) | 24,894 | 20,761 | −4,133 (−16.6%) |
| `context_assemble` reply in the agent's context, mean of 8 tasks (package text alone: 2,653) | 4,091 (`full`) | 2,760 (`lean`) | −1,331 (−32.5%) |

Lean adds about 107 tokens to the package (footer and the minimal structured copy). A single run on one machine; answer
quality and provider billing (including prompt caching) are not measured.

**Observational, not a benchmark:** sessions of one user (45 days) show what agents actually do, which is where the
"fewer turns" half of this change comes from. Per session, ceremony calls (`project_register`, `project_update_state`,
`project_get_state`, `project_record_decision`) were 112 against about 32 retrieval calls; `project_register` took p50
7.7 s and p90 41.6 s, and 5 of 44 failed; every `context_assemble` call used `token_budget=3000, strategy=compact`;
agents re-read 72 of the 119 files a package delivered, and 83% of their later reads were outside the package. These
numbers come from one person's workflow and confound task type with tool use; they motivate `context_assemble(root_path=...)`
(removes the separate register turn) but do not prove a saving.

## 8. Memory conflict flags (80 hand-labelled pairs, `benchmarks/conflict_pairs.json`)

Pairs were written before the rules were changed and are not relabelled to fit them: 46 genuine conflicts
(negation, numbers, antonym, choice, reversal, bounds, multi-sentence, 8 paraphrases with no lexical cue) and 34 benign
pairs (format variants, different scopes, extensions, refinements, same-direction restatements). Run with
`python benchmarks\run_benchmarks.py --only conflicts`; no services are used.

| Rule set | flagged TP / FP / FN / TN | precision | recall | false-positive rate |
|---|---|---|---|---|
| before (whole-text negation, raw number strings) | 35 / 17 / 11 / 17 | 0.673 | 0.761 | 0.500 |
| after | 37 / 5 / 9 / 29 | 0.881 | 0.804 | 0.147 |

What changed: formatting variants of one value no longer count as different (`1,000`/`1000`, `5`/`5.0`, `five`/`5`,
`5 s`/`5000 ms`, `2 MB`/`2048 KB` under either decimal or binary kilo, `3.12`/`3.12.1`, `> 17`/`>= 18`, `at least 18`/`>= 18`),
while `5 seconds` vs `5 minutes` is now caught; contractions (`don't`, `aren't`) count as negation; a negation only
counts when a negated clause restates (>= 60 % of the terms of) a clause on the other side, so an extra negated
sentence about something else is an extension, not a contradiction.

Tried and removed: a `confidence: "low"` mark for findings whose titles carry different qualifiers, exempting them from
`on_conflict="reject"`. On this fixture it turned the 5 benign flags into non-blocking ones, but title adjectives are not
evidence of different scopes: "Reliable storage: Use PostgreSQL for all application persistence." against "Durable
storage: Use MySQL for all application persistence." is one scope and a real conflict, and the mark let it past the
reject gate that the previous rules enforced (reproduced). Every finding therefore stays blocking;
`tests/test_memory.py` pins Reliable/Durable, Billing/Reporting and a Redis negation as rejected.

Honest residue: the 5 flagged benign pairs (`scope-1,2,4,5,6`: different title scopes) are the price of the reject
contract; the 8 paraphrase pairs stay missed (no lexical cue; not claimed solvable); `cho-7` (different title *and*
wording, fewer than two shared topic terms) stays missed; `para-3` was previously flagged only because a negation
word appeared elsewhere in the text, an accident the clause rule removes. The fixture is small and written by the
implementer: treat the figures as a regression floor, not as field accuracy.

## 9. Brace-language layout dedup: unsafe opt-in experiment

An experiment keyed JS/TS/Java/Go/Rust/C/C++/C#/Kotlin text by its token stream so that spacing, indentation and
blank-line variants could be dropped as duplicates. Against an independent parser (acorn 8.19 on 150 real JavaScript
files, 9,370 mutants) it dropped 3,193 of 3,255 same-AST layout variants (98 %, about 2.15 M estimated tokens) with 0
drops of AST-changing mutants. It was removed at that checkpoint, because "same AST" is not "same meaning" for a dedup that
discards text:

| Observer of source layout | Reproduced result |
|---|---|
| JavaScript `Function.prototype.toString` (Node 24) | `function f(){ return f.toString(); }` and `function f(){return f.toString();}` print themselves, so they evaluate differently |
| C# `[CallerArgumentExpression]` (dotnet 6) | `Cap(a + b)` returns `"a + b"`, `Cap(a  +  b)` returns `"a  +  b"` |
| C# `[CallerLineNumber]` | `Line()` returns 9 before a blank line was inserted and 11 after |
| C/C++ `#define STR(x) #x`, `__LINE__` | spacing inside the call and blank lines change the produced string/number; the macro can live in an include outside the chunk |
| Rust `line!()`, `stringify!` | same observation of line numbers and spelling |

Whether a chunk's layout is observable depends on code outside the chunk, so no per-language rule short of a
semantic oracle is safe. Consolidation restores `assembly/bracekey.py`, its layout helper and the experiment harnesses,
but gates their use behind `assembly.experimental_brace_dedup: false`. Opting in returns a warning and can collapse
observably different programs; the flag does not restore Python token equivalence or relax config comparison.
The conservative default drops only identical bytes and, for prose, line-ending/outer-whitespace variants.
`tests/test_dedup_layout.py` keeps the adversarial pairs (the four above,
numbers, case, literals, comments, templates, preprocessor lines, indentation) as **never dropped with the flag off**;
reformatted but equivalent code is kept and flagged `similar_but_different`. The token cost of that safety is the
baseline's (section 5 records it; this pass did not change it), and about 2.15 M tokens of layout-only variants in the 150-file JavaScript experiment that stay in a package when
such variants are submitted. The Python token-stream rule had the same flaw (`sys._getframe().f_lineno` returned 3, 4
and 4 for three variants it merged) and was removed by the audit remediation.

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
returned separately, typed and ranked last. The filter drops parameters, keyword-argument names, import-path
components, shadowing locals, `global` declarations and `except ... as` names; **attributes (`x.name`) are never dropped**.

| | lexical (before) | syntax analysis, code lines |
| --- | --- | --- |
| lines returned (180 symbols) | 3,108 | 1,416 (+ 1,062 typed string/comment lines) |
| precision, micro | 23.1 % | 50.7 % |
| precision, macro (mean per symbol) | 57.9 % | 72.6 % |
| recall vs Jedi, micro / macro | 100 % / 100 % | 100 % / 100 % |
| Jedi truth lines (718): returned as code / typed as text / dropped by the filter / not returned | n/a | 718 / 0 / 0 / 0 |
| median latency, cold / warm | 0.6-0.7 ms | 14.6-21.8 ms / 11.9-14.1 ms |

Where the filter acted (20 symbols) precision went from 5.0 % to 28.1 % micro; where it had nothing to remove (160
symbols) it went from 44.7 % to 56.8 % (only strings and comments left the code list). Latency is the cost of
re-reading and parsing the candidate files from disk (so results reflect edits made after indexing). Without `root`,
or for files that do not parse, the previous chunk-regex path is used and the output says so in `syntax_analysis`.

Three defects of earlier versions of this work were found by review or measurement and fixed:

* The first run lost 5 Jedi-proven lines (a function-local `from m import name` treated as a shadow of the module
  symbol); fixed and covered by a test.
* An attribute rule dropped `x.name` when the receiver looked unrelated and the files declared no member `name`. It lost
  no Jedi-proven line on these corpora, but a reproduced counter-example shows the hazard: with `a.py` defining
  `target` and `b.py` containing `import a as mod`, `alias = mod`, `alias.target()`, the call was dropped although it
  is a real reference (parameter receivers, returned modules and `importlib` results behave the same). The previous
  lexical search kept all of them. Without type inference that cannot be told apart safely, so the rule was removed:
  precision fell from 53.1 % to 50.7 % and recall stayed 100 %. `tests/test_pyrefs.py` pins the alias case.
* The analysis cache judged freshness from size and mtime but reused the stored content hash: a same-size edit with a
  restored mtime was served the old analysis against the new text (`bar()` shown as a call of `foo`). The hash of the bytes
  actually read now decides; `test_a_same_size_edit_with_a_restored_mtime_is_not_served_a_stale_analysis`.

## 12. Warm vs per-request language server (`code.lsp_idle_s`)

`python benchmarks\run_benchmarks.py --only lsp-warm` (`benchmarks/lsp_warm.py`). python-lsp-server 1.15.0 / Jedi 0.20.1,
Python 3.12 on Windows. For two corpora (this repository and the installed `_pytest`), 12 hash-ordered symbols each with
exactly one indexed Python definition (and at least 3 lexical matches) are resolved position-less through the index,
once with `lsp_idle_s = 0` (a new server process for every request) and once with a warm session (`lsp_idle_s = 300`).
Results are from the final code, which clears Jedi's parse cache on every request (see below).

| | this repo (12 symbols) | `_pytest` (12 symbols) |
| --- | --- | --- |
| per-request median / p90 / max | 1,046 / 1,559 / 3,560 ms | 1,080 / 2,168 / 2,805 ms |
| warm, first request | 844 ms | 993 ms |
| warm, later requests median / p90 / max | 263 / 839 / 2,323 ms | 336 / 1,104 / 1,478 ms |
| identical result sets, warm vs per-request | 12 / 12 | 12 / 12 |
| processes started: per-request / warm | 12 / 1 | 12 / 1 |
| server resident memory after the first request / after all 12 | 52.4 / 93.8 MB | 56.9 / 86.6 MB |
| server lines vs syntax analysis | 36 vs 68 (server missed 0 that the syntax analysis found; syntax returned 32 more) | 74 vs 89 (0 missed; 15 more) |

Reading: the warm session removes the process start and Jedi project load (about 0.8 s); later requests still cost
0.25-1 s because Jedi resolves references over the project on each call (this is not a cache of results). Memory is
bounded in lifetime (idle expiry, 30 min age, at most 2 sessions) and measured at about 87-94 MB here, not capped in
size. The "syntax lines the server does not return" are the string, comment and unresolved-receiver lines that
Section 11 types separately; the server is stricter by design.

**Staleness, reproduced and fixed.** parso (Jedi's parser) keeps parse trees in memory keyed by file mtime, so a warm
server answered from a stale tree after an edit that kept size and mtime (rsync -t, copy with preserved times): with `a.py`
defining `target` and `b.py` calling it, rewriting `b.py` to the same length with the call turned into a comment (mtime
restored) still returned `b.py:4` from the warm server while a per-request server correctly returned only `a.py:1`.
The server wrapper now clears the parse cache at the start of every request, so each request reads what is on disk;
`tests/test_lsp.py::test_a_warm_server_is_not_served_a_stale_tree_after_an_edit_that_keeps_size_and_mtime` fails
without the clear and passes with it. Cost: an earlier run without the clear measured later-request medians of 148
ms (this repo) and 111 ms (`_pytest`); they are 263 and 336 ms now, still about 3-4x faster than a process per request.
Warm sessions remain opt-in (`code.lsp` is off by default; `lsp_idle_s` applies only when it is on). One boundary is
shared with the cold path and the whole index: the indexer treats a file with unchanged size and mtime as unchanged,
so search chunks and the index epoch do not see such an edit until `index --force`.

## 13. `code_find_references` for JavaScript/TypeScript: lexical vs tree-sitter syntax analysis, scored against the TypeScript checker

`python benchmarks\run_benchmarks.py --only js-refs` (`benchmarks/jsrefs_eval.py`, `benchmarks/ts_refs_oracle.mjs`; needs
`node` + `npm`, installs the public `typescript` 5.9.3 package into the work directory). Four real corpora indexed with
the gateway, none written for the benchmark: the JavaScript of the npm CLI that ships with Node (`lib` 137 files,
`@npmcli/arborist` 64, `semver` 50) and the TypeScript sources of rxjs 7.8.1 (`src`, 251 files). 60 hash-ordered symbols
per corpus (indexed JS/TS definition names of length >= 4 that the old lexical search matched on at least 3 lines), 240
in total (180 JS, 60 TS), 31 of them names defined in more than one place. Ground truth is the TypeScript language
service `findReferences` at **every definition of the name that the gateway's own index holds**, scored per
`(path, line)`. The checker works on plain JavaScript only through inference, so precision is a lower bound for JS; the
figure to read is recall.

| | lexical (before) | syntax analysis, code lines | + typed string/comment lines |
| --- | --- | --- | --- |
| lines returned (240 symbols) | 6,058 | 2,929 | 5,193 |
| precision, micro | 23.2 % | 47.6 % | 27.1 % |
| precision, macro (mean per symbol) | 63.2 % | 79.2 % | 63.9 % |
| recall vs the checker, micro / macro | 100 % / 100 % | 99.0 % / 99.2 % | 100.0 % / 100.0 % |
| JS only (180 symbols): precision micro / recall micro | 19.2 % / 100 % | 36.4 % / 100 % | 23.5 % / 100 % |
| TS only (60 symbols): precision micro / recall micro | 34.3 % / 100 % | 93.4 % / 97.5 % | 35.6 % / 100 % |
| median latency per query | 0.3-0.6 ms | 4.0-21.6 ms per corpus (parse cache warm across the run) | |

Where every checker-proven line went (1,408 truth lines): **1,394 returned as code, 14 returned but typed as
string/comment (JSDoc `@param`, `keyof`-style string keys), 0 dropped by the filter, 0 not returned at all.** "0 proven
lines lost" is the filter statement (a line present unfiltered and absent filtered); the 1.0 % between the code-only and
all-lines recall is *classification* (the line is returned, typed `string`/`comment`), not omission. An earlier version
had a genuine omission: `typeof TestScheduler.prototype.createTime` in rxjs returned `prototype` twice and never
`createTime`, because tree-sitter-typescript's aliased `member_expression` inside a `type_query` answers
`child_by_field_name("property")` with the wrong child; the analyzer now reads the field of each child, which makes
all-lines recall 100.0 % (the old regex path had that line). Where the syntax filter acted (67 symbols) precision rose
from 10.8 % to 25.9 % micro with nothing lost.

Without a grammar, for a file with syntax errors, a lone `\r` line break or a file over 600 kB, the chunk-regex path
is used and `syntax_analysis` reports `js_files_regex_fallback`. This is name-based scope analysis, not type inference:
same-named members of different classes are not distinguished. Only object-literal keys and JSX attribute names (a
purely syntactic property name; a shorthand `{ x }` also emits the variable read) are dropped when no class/interface/
object member of that name is declared in the candidate files; **property accesses are never dropped**, for the reason
shown in section 11. Earlier versions lost 3 checker-proven lines (`const { target } = this` and `{ error, complete }`
shorthand properties read the property as well as binding a local); both are fixed and pinned by `tests/test_jsrefs.py`.

## 14. Other measurements from the hardening pass

Data: [`benchmarks/results/hardening-pass.json`](../benchmarks/results/hardening-pass.json) (conflicts, refs, js-refs,
lsp-warm, packages-secondary, memory-http). One machine, one run.

**Regex symbol extraction vs real parsers** (`benchmarks/treesitter_symbol_eval.py --lang L --corpus DIR`, tree-sitter
grammars as oracle; for Java the JDK compiler tree API and for Go `go/parser`, run in containers on public source
corpora). Recall is the share of oracle declarations the regex extractor finds, "extras" are names the extractor
reports that the oracle does not. Before = `dfccc5f`.

| Language | Recall before -> after | Extras before -> after | Note |
|---|---|---|---|
| Java | 0.474 -> 1.000 | -> 0 | 41,591 declarations; comments, strings, generics, annotations, constructors |
| Go | 0.990 -> 1.000 | 390 -> 0 | 51,718 declarations |
| Scala | 0.763 -> 0.998 | 147 -> 0 | |
| Kotlin | 0.789 -> 0.996 | | oracle unreliable on `annotation class` |
| Swift | 0.732 -> 1.000 | | |
| Dart | 0.693 -> 0.963 | | |
| C# | 0.859 -> 0.9996 | 241 -> 4 | |
| C | 0.882 -> 1.000 | | thin oracle (51 declarations) |
| C++ | 0.336 -> 0.494 | | thin oracle; gtest `TEST(...)` macros are a boundary |
| Ruby | 0.990 -> 0.999 | 5,407 -> 10 | heredoc bodies masked; `class << x`, `{ def foo; end }`, `module ::Foo` remain |
| Rust, PHP, Lua, Shell | 0.968, 1.000, 1.000, 0.985 | | measured, unchanged |

The change is `code/lexmask.py` (comments, strings, heredocs masked before the patterns run), `code/jvm_members.py` and
per-language pattern fixes in `code/symbols.py`; `tests/test_symbol_patterns.py` pins one small case per language. No new
grammar dependency was added: where a grammar would be the only way to improve a language, that is recorded as a boundary.

**Compact vs fill, with secondary evidence** (`--only packages-secondary`, `benchmarks/secondary_eval.py`). 18 tasks
with the original primary-file labels plus hand-labelled secondary evidence: 28 callers, 20 tests, 20 docs files.
"secondary" is the share of those files whose content is in the package. Token figures are the package counter's
estimates (`budget.used` with this harness's chars/4 heuristic, `tiktoken_mode=off`, averaged over the 18 tasks); they
exclude the MCP response envelope and any host-side duplication and are not tokenizer-backed or provider-billed counts.

| Budget | fill: tokens / secondary | compact: tokens / secondary | primary (both) |
|---|---|---|---|
| 2,000 | 1,766 / 0.392 | 1,757 / 0.410 | 0.861 |
| 4,000 | 3,576 / 0.638 | 3,365 / 0.574 | 0.917 |
| 8,000 | 6,508 / 0.744 | 4,967 / 0.664 | 0.944 |

At 4,000 and 8,000 tokens compact saves 6 % and 24 % of the tokens and loses 0.064 and 0.080 of the secondary files,
so `fill` stays the default; compact is useful when tokens matter more than callers/tests/docs coverage. Labels were
written by the implementer.

**Real HTTP embedding provider** (`--only memory-http`, `CG_BENCH_OLLAMA_MODEL`). `OpenAICompatibleProvider` against a
local Ollama on `http://127.0.0.1:11434/v1` serving real models on the 81-memory set (30 paraphrase targets):

| Model | semantic recall@1 | recall@10 |
|---|---|---|
| nomic-embed-text | 0.700 | 0.967 |
| all-minilm | 0.633 | 0.700 |

(hashing: 0.00 on paraphrases.) Hybrid scoring is worse than pure semantic with both neural models (the lexical term
dilutes it); changing the weighting is out of scope here. Only the two public model weights were downloaded; no
project content left the machine.

**Vector backends and an approximate index** (real all-minilm vectors over loopback; the restored harness is
`benchmarks/vector_index_eval.py`). Exact scan per query: Windows 45,582 vectors, Python 375 ms vs sqlite-vec 282 ms;
10,000 vectors 73 vs 52 ms; WSL2 Linux 8,714 vectors 132 vs 15.6 ms. An inverted-file (IVF) index with 25 % of the
cells probed reached recall@10 0.968 at 184 ms (45,582 vectors; 108 s to build) and 0.951 at 25 ms (10,000 vectors), but on
Linux the exact sqlite-vec scan (15.6 ms) beat it (27.2 ms) and with hashing vectors recall was only 0.48-0.78. It needed
four settings and about 400 lines for a latency win that exists only against the pure-Python backend at tens of
thousands of vectors, so it was removed at that checkpoint. Consolidation restores it as the explicitly experimental
`embedding.vector_backend: ivf`; the default stays `bruteforce`. The cheap part was kept: the pure-Python exact scan
uses `math.sumprod` (1.66x faster, identical top-10 and scores). The Python and sqlite-vec backends still scan every
eligible vector; IVF trades recall for fewer candidates.

**MCP SDK range.** The whole suite including the real stdio subprocess test passed on `mcp` 2.0.0, 2.0.1, 2.1.1 and
2.2.0 (a throwaway virtual environment per release, run on an earlier tree of this branch before its final audit
commits: 277 passed, 9 skipped of 286) and on 2.3.0 at the third-round checkpoint (318 passed / 1 skipped with all extras; 299 / 10
on a minimal install and in a Linux container). That checkpoint was not re-run on 2.0.0-2.2.0. `mcp` 1.30.0 cannot run the suite (different client API), so 1.x
is unsupported. `pyproject.toml` declares `mcp>=2.0,<3` (it was `>=2.3`). Releases after 2.3.0 were not available when
that matrix was run. Current consolidation verification is recorded separately in `PROJECT_STATE.md`.

**Output tokens.** `CreateMessageResult` in mcp 2.3.0 has no usage field, so a server cannot observe model output tokens;
this is a protocol boundary, not a missing feature.

## Known limits of these benchmarks

* One machine, one run per figure; no confidence intervals. Differences of a few percent are noise.
* The self corpus is a moving target (74-76 files across sections) and tasks were labelled by the implementer.
* Hand-labelled retrieval sets are small (18 tasks, 27 queries, 30 memory facts, 80 conflict pairs, 68 secondary files).
* Reference oracles (Jedi, the TypeScript checker) are imperfect, so precision is a lower bound; the symbol oracles for
  Kotlin, C and C++ are thin or unreliable; Linux numbers come from a WSL2 virtual machine.
* No comparison against other tools or against an LLM actually answering with/without the package: answer quality is
  **not** measured, only package size, gold-file presence and budget compliance.
* Estimated token counts only; no provider billing data was used.

## Paired agent outcomes: offline harness only

This is a check of the experiment, **not evidence of model quality or savings**. From the repository root with
Python 3.12+, the project dependencies, Git and the pinned commit in local history, use a **new** output directory:

```powershell
python benchmarks\agent_eval.py run --scripted oracle --seed 7 --repeats 2 --out logs\paired
python benchmarks\agent_eval.py replay --out logs\paired
$env:PYTHONPATH = "$PWD\src"  # if using dev dependencies without an editable install
python -m pytest tests\test_agent_eval.py
```

The [v1 manifest](../benchmarks/agent_tasks/manifest.json) pins the pre-seed Git revision, source allowlist,
issues and exact mutations. These are three **synthetic** regressions in the identifier and hashing code, not
independent production issues. `git archive` supplies just the three Python modules. No history, tests, solution
notes, manifest or grader go into the visible tree or index. Before any adapter runs, the seeded tree must fail
its target but pass the other checks; the unmodified reference must pass both groups. The trusted `oracle` script
reverses the seed using the private manifest. Other controls: `noop`, `test-tamper`, `timeout` (use `--timeout 1`)
and `infra-error`. None uses a model or supplies provider measurements.

Each task/repeat gets two fresh processes and trees in seeded random order. **A** gets just the issue and common
instructions. **B** gets the same prompt plus one literal `coding`/`fill` package (4,000 estimated tokens,
chars/4), built locally from the seeded files with hashing and a fresh temporary database. No host memories or
additional Gateway calls. The package includes variable IDs and a timestamp: the trace hashes the exact injected
bytes, not an assumption that reassembly is byte-identical. The same wall timeout (default 10 seconds) applies
to both adapters, excluding package preparation and grading.

### Trusted adapter contract

Instead of `--scripted`, put `--adapter EXE ARG ...` **last**, using absolute script paths. No shell is used.
The adapter runs in the workdir and receives a UTF-8 JSON object on stdin: `workdir`, `prompt`, `timeout_s`,
`tools_path` and `usage_path`. Give the prompt to a fresh agent once. Leave only edits to existing sources.
Return zero for a completed attempt (including no solution), nonzero for infrastructure failure. No retries by
the harness. Write these files outside the workdir at the provided paths:

* `tools.json` (required): `{"calls":["read","edit","test"],"turns":3,"usage_complete":true}`. Record calls
  as they occur, starting with an explicit `[]` for no calls. Map only ordinary native tools to `list`, `read`,
  `search`, `edit`, `test`; preserve all other names. Any other tool, including any direct Gateway use, invalidates
  **either** arm. Missing or malformed logs are unknown, not clean. Optional `turns` counts final-attempt
  assistant responses, not tool calls or requests. This does **not** measure the first passing turn.
* `usage.jsonl`: one provider record per request, including retries, with distinct request IDs. For example
  (illustrative units, **not** a measurement):

  ```json
  {"request_id":"r1","model":"fixture","input_tokens":100,"cache_read_tokens":60,"cache_write_tokens":10,"output_tokens":5,"cost_usd":0.001}
  ```

  Input includes both disjoint cache buckets by default (105 total tokens here). Set `cache_in_input:false` if
  input excludes **both**; normalize mixed conventions before logging. Use actual provider charges, not list
  prices or package estimates. Omit or null unknown fields; only set `usage_complete:true` once all requests are
  accounted for. Empty, missing, incomplete or invalid logs give unknown totals; a missing measure propagates
  `null` for that measure and its dependents. Raw logs remain available even for failed attempts.

**Trust boundary:** cwd, a tool allowlist and self-reports are not a sandbox. Adapter and submitted code run on
the host. Do not run untrusted code. A real adapter needs independent process/filesystem and cache isolation,
no inherited MCP or history access, reliable metering, identical model/settings and caps, and child cleanup.
Keep output private: it includes prompts, patches and any raw telemetry.

### Grading, replay and accounting

`attempts.jsonl` records execution order, task/repeat/arm, package and patch hashes, final grade, status, time,
turns and measured usage. Each attempt folder holds `prompt.txt`, logs when supplied, and the harness-computed
`patch.diff`. The grader applies that diff (`git apply -p2`) to a pristine seeded tree, rejects changes to the
file set, restores private tests and runs target and regression checks separately in isolated Python interpreters.
Both must pass. Invalid patches and cleanly logged timeouts count as failures. Replay needs the original output
directory and pinned revision, not an adapter or Gateway service. It checks the schedule, suite and patch hashes,
writes `replay.json` and exits nonzero on a grade mismatch. Regrading never promotes a timed-out or invalid run.

`summary.json` reports both/A-only/B-only/neither and B minus A in percentage points. Invalid and infrastructure
pairs are excluded as a whole (reason counts can overlap); `all_attempts` retains statuses and spend across
**all** attempts. Arm metrics use eligible pairs only, including failures. Agent times are median and nearest-rank
p95; cold package time is separate. Joint final-turn medians require both arms to pass and report turns. Cost per
solve divides arm spend including failures by solves; unknown spend or zero solves gives `null`.

Next: a metered adapter, 12 predeclared tasks and an opt-in budget-capped pilot. Turn checkpoints, discretionary
MCP use, `compact` and held-out comparisons are separate experiments.
