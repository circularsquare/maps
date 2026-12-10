# T-6061 plan: launches share a file when they edit different functions

Written 12-10 against master a2e7c6dff, read-only. Her 12-10 yes: "let a launch through when two tasks edit different
functions of the same file". Why it matters: five P1 track tasks queue on wasm/lines.rs, and several blocks come from
one- or two-line edits (artifacts/trainworld/review/track-order-2026-12-10.md, section 4). Nothing here was run except
read-only `git diff` on master's history.

## Simplest model and invariant
- **Invariant: two owners may hold one code file at once only when no named part of it is held by both.** A named
  part is a function (or struct, enum, trait, top-level TS item), or the file's `use`/`import` lines, called `use`.
  Anything that can't be named counts as the whole file, so the check only ever errs towards refusing.
- **Nothing new is stored but the declaration**, as today (T-5761). A launch declares `path#fn1#fn2`; a bare `path`
  still means the whole file. An open tree's parts are read from git on every call (`git diff -U0 <merge base> -- f`
  in its tree), so they can't go stale. The main tree stays whole-file ("commit it first").
- **Why git's hunk headers alone are not enough** (checked on master's last lines.rs commit, ad25cc6ad): every method
  of lines.rs sits inside one `impl TrackApi` block, so git's default header names `impl TrackApi {` for every hunk.
  The Rust diff driver fixes that only through a gitattributes setting; TS has no driver; and both put a doc-comment
  edit under the function above it, while it abuts the one below. The launch must also check that a declared name
  exists. So one small line rule, used for both sides, is simpler than git's rule plus a second rule that must agree
  with it. It is a line scan, not a parser.
- **The line rule (one helper, `itemName(line, file)`):**
  - `.rs`: a line indented at most 4 spaces, matching optional `pub(...)`/`async|const|unsafe|extern`, then
    `fn|struct|enum|union|trait|mod|macro_rules!` and a name, not ending in `;`. The indent limit keeps the 13
    nested helper fns in sim/src/track (complexes.rs:125, net/move_plan.rs:92, ...) inside their outer function.
    A 4-space item counts only when the nearest unindented `impl`, `trait` or `mod` line above it is nearer than the
    nearest unindented `fn`: else it is a helper inside that fn (world/impact.rs:114-115 `op_info` > `walk`, also
    world/ops.rs:1085, world/reroute.rs:394), and its lines and its name count as the outer fn.
  - `.ts .tsx .mjs .js`: an unindented line, optional `export`/`default`/`async`, then
    `function|class|const|let|var|interface|type|enum` and a name. A class method is not an item: its edits count as
    the class, and declaring a method name finds nothing, so it counts as the whole file.
  - Any other extension (py, json, css): whole file only, as today.
  - `use` lines: unindented only (249 indented `use` lines sit inside function bodies and count as their function):
    `.rs` lines starting `use`, `pub use`, `pub(...) use` (lines.rs:6 `pub(super) use`) or `mod x;`; TS `import` lines.
- **A hunk's parts** (`partsOf(dir, file)` over `-U0` hunks, the tree's working file for the scans):
  - `use` if any changed line is a use line;
  - for the other changed lines: the item at or above the hunk's start (none, above the first item: whole file),
    every item named on a changed line (added, renamed or deleted functions), and the item below the hunk when only
    comment, attribute (`#[`, `@`) or blank lines lie between (a doc-comment edit belongs to its function).
  - An untracked, added, deleted or renamed file is the whole file, and so is an empty diff for a file the owner
    lists as changed (never an empty set). Split text on `\r?\n`.
- **Same function** = the same name in the same file (two methods called `new` in different impls are one; that only
  refuses more). A new function counts as the one it is written after: declare that one.
- **Why the second landing's rebase stays cheap:** parts that differ are separated by at least one unchanged line
  (a closing brace, or a signature counted with its doc comment), so git's 3-way merge sees no overlapping or touching
  hunks; `use` lines, the usual one-line conflict, are a part of their own. What remains is a meaning clash (the first
  landing changed a function the second calls), the same risk two different files carry today, caught by the
  landing's compile check and full Rust run on the rebased tree (agent-tree.mjs finish, unchanged).

## Changes
- **checks/overlap.mjs**
  - `declEntry(entry)` -> `{ file, fns | null }`; `normPath`, `meets` and `isDoc` apply to the path part (`isDoc`
    must not see `x.md#a`). `boardTrees` keeps the `#...` suffix it stores today (board rows already store the raw
    `--files` entries, tasks.py `take`).
  - `itemName`, `fileItems(text, file)` (the named items of a file) and `partsOf(dir, file)` as above.
  - `owners()` gives each tree its `dir`.
  - `launchRefusals` takes `root` (from `--maps`, default `twMaps()`) so its `git show master:<file>` reads the test's
    repo in test_overlap.py, not the real one. For each file both the launch and an owner hold, the owner's parts are
    its declared parts (whole for a bare declaration) plus `partsOf` its changed copy; the launch's are its declared
    names. Both sides' declared names are checked against `git show master:<file>` with `fileItems` (`use` always
    exists; a name not found, or a file master lacks, makes the whole file), so an owner's earlier typo can't let a
    launch through. Refused when either side is whole or the sets share a name. The refusal names the shared
    parts: "t6024 already holds wasm/lines.rs (order_gaps, order_fault): wait for it to land, or declare other
    functions"; for an unknown name: "lines.rs#order_gap: no such function in master's file, so the whole file counts".
  - `clashes()`: a file two trees changed is a clash only when their `partsOf` (plus declared names) share one, and
    the clash carries `fns` (omitted on a whole-file clash, so test_overlap.py:96-99's JSON stays as it is; an owner
    with no `declared`, as agent-tree.mjs:1297 passes, reads as `[]`); the main tree stays whole. `clashLine` prints `wasm/lines.rs (order_gaps) changed by ...`.
  - Header comment: the `#fn` form and the rule, in two lines.
- **tools/tasks.py**
  - `PLANNED_PATH` also takes `(#\w+)+` after a path; `planned_paths` merges a file's `#` forms and, when a plan names
    a file with `#` anywhere, drops its bare mentions (readers tables cite files as `path:line`).
  - `--files` help and the module doc's launch paragraph: the `path#fn#fn` form.
- **checks/agent-tree.mjs** `overlaps()`: the landing tree's own entry gets `dir`, so its warning is per function too.
- **board/watch.py** `clash_lines`: the key text carries `c["fns"]` when present.
- **tools/test_overlap.py** (copy its setUp: real repo, two worktrees, `write`, `board`, `launch`). Each test shows:
  - tree a changes method `b_fn` inside one `impl` block of `sim/x.rs`; launch `x.rs#c_fn` starts; `x.rs#b_fn`,
    bare `x.rs` and `x.rs#nope` are refused, the last naming `nope`;
  - an edit to the doc comment right above `c_fn` holds `c_fn`; a `use` line edit holds only `use`;
  - a tree that declared `x.rs#c_fn` and changed nothing holds `c_fn` only; one that declared `x.rs#typo` holds the
    whole file;
  - an edit below a 4-space helper inside an unindented `fn outer` holds `outer`; an indented `use` inside a function
    body holds that function, not `use`;
  - clashes: two trees changing different methods of one file list none; the same method lists it with `fns`;
  - TS: a top-level function is a part; a declared class method makes the whole file.
- **board/test_watch.py**: the clash text with functions (beside :151), and a plan with `lines.rs#a#b` in its
  production list gives a `--files` with `#a#b` in the start line (beside :101).
- **Docs**: docs/orchestrator-ref.md "Overlap" (the form; refusals and clash lines name functions; a tree that shared a
  file by functions and is still running is told to `agent-tree.mjs rebase` itself when the other lands);
  docs/orchestrator.md "Track core lane" ("production file lists don't overlap" -> "share no function of a production
  file"); docs/code-map.md overlap.mjs line; DECISIONS.md one entry (functions, not files; her 12-10 yes).

## Readers, from a search
| Thing | Reader (file:line) | Owner |
|---|---|---|
| `launchRefusals` / `overlap.mjs launch` | tools/tasks.py:682-694 `overlap_refusal` (from `cmd_launch` :666, watch `next_launch` board/watch.py:106) | overlap.mjs |
| `clashes`, `clashLine` | agent-tree.mjs:1295-1298 `overlaps` (printed at :1455, :1700); overlap.mjs:150 CLI -> board/watch.py:192-214 `clash_lines` | overlap.mjs |
| `owners()` | agent-tree.mjs:1296; overlap.mjs:138, :150 | overlap.mjs |
| board row `files` | written tasks.py:601-603 `take`; read only overlap.mjs:68-78 `boardTrees` (brief.py:126-140 and build.py read trees' git status, not `files`) | tasks.py |
| `planned_paths` / `PLANNED_PATH` | board/watch.py:105 `next_launch` (builds the `--files` it suggests) | tasks.py |
| `treeFiles`, `mainBlockers`, `HOTSPOTS`, `work` | agent-tree.mjs:759, :948, :1418, :1678; remove.test.mjs:41 | unchanged |
| hunk-header parsers that a gitattributes change would touch | checks/keep_hunks.py:15 (none added: this plan adds no gitattributes) | n/a |

## Deletes
- None. Bare-file declarations keep today's meaning, so running trees' board rows need nothing.

## What the player will see
Nothing. The orchestrator can run two track tasks side by side when they change different functions of one file, so
fixes reach the game sooner (T-6030 beside T-6024, T-5683 beside T-5862, per the 12-10 track order).

## What changes for the orchestrator and workers
- **Orchestrator:** plans list hotspot code files as `path#fn#fn` in "Production files" (add to planner-brief.md
  item 8: "for a code file, name every function the task edits as `path#fn1#fn2`; `#use` for its use/import lines;
  a new function counts as the one it follows"). The watch's start line copies them into `--files`, e.g.
  `tasks.py launch t6030 --task T-6030 --tree t6030 --files sim/src/track/wasm/lines.rs#open_loop#line_visits,...`.
  A refusal or `clash:` line now names the functions. On a `clash:` line, act as today (pause one or `hold` a landing).
- **Workers:** type nothing new. An edit outside their declared functions is allowed; if another tree changed the
  same function, the watch's `clash:` line reports it, else the landing's rebase and tests cover it.

## Edit time
No game code. Launch and watch add one `git diff -U0` and one file read per shared file per owner (tens of ms).

## Derived state
None. Parts are read from git on every call; only the declaration sits on the board row, as today.

## Production files
checks/overlap.mjs, tools/tasks.py, checks/agent-tree.mjs, board/watch.py, tools/test_overlap.py,
board/test_watch.py, docs/orchestrator-ref.md, docs/orchestrator.md, docs/code-map.md, DECISIONS.md.
(planner-brief.md is the orchestrator's: it edits item 8 after the landing.)

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/test_overlap.py` and `venv/Scripts/python.exe trainworld/board/test_watch.py`
- `node trainworld/checks/overlap.mjs --json` on the real maps folder: runs, and lists no clash today's file rule
  did not (stop rule: compare with master's overlap.mjs output in the same run; fewer or equal, never a new one).
- `node trainworld/checks/gates.mjs --change tooling`

## Estimate
- Similar finished tooling on the same module: T-5761 (overlap.mjs created, +207/-41) launch to landing 40 min;
  T-5841 (+133) 10 min; T-6008 (+530) 19 min (launches.jsonl, landings.jsonl). About 150 lines with tests.
- **45-60 min, Gemini Neon.** Budget row: Tooling.

## Open
- TS is in at top-level granularity (class methods count as the class). Rust is what the queue needs; if TS edge
  cases cost the builder time, drop TS to whole-file and keep `.rs` only.

Neon's check (notes/T-6061-check.md): all four fixes were right against the code (impact.rs:114-115, 249 indented
`use` lines, lines.rs:6, overlap.mjs:66 and :102, test_overlap.py:96-99, agent-tree.mjs:1297) and are folded in above;
none rejected. About 5 min more on the estimate: still 45-60 min.

VERDICT: simplest
