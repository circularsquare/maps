# T-6087 plan: workers explain files changed outside their plan

Read-only round (Opus, 2026-12-10), against master 79e5e61ff plus T-6086's uncommitted tree (.tw-trees/t6086), which
this task follows: overlap.mjs, watch.py, test_watch.py and orchestrator-ref.md are in both, so launch after T-6086
lands and re-read those files then. Line numbers below are from the t6086 tree. One probe was run in a scratch repo
(partsOf, below). Tooling under the freeze; her yes (12-10) lifts it for this task.

## 1. Simplest model and invariant
**Invariant:** every non-doc file a tree has changed is covered by the declaration stored on its board row, or is
reported once to the orchestrator and listed by gates.mjs for a one-line why. A whole-file entry (`path#*`, a stored
bare path, any non-code file by path) covers the file; a function entry (`path#fn1#fn2`) covers it when every item
the tree changed in it, imports aside, is named. Docs never count (overlap.mjs `isDoc`). A tree whose row declares
nothing is skipped: it has no plan to compare against.

**Why this is the simplest:** both halves already exist in overlap.mjs. The declaration is stored once (board row
`files`, read by `boardTrees`), and what a tree changed is read from git each call (`owners`: `treeFiles`, `partsOf`).
Coverage is one comparison of those two, in one new function, `unplanned`, which the watch (through a CLI subcommand)
and gates.mjs both call. Nothing new is stored except the watch's usual "told" set, so a file is sent once. Neon
workers, Claude workers and Opus builders all get a board row from `tasks.py launch` and all run gates.mjs before
reporting (brief.py `gate_line`), so one path covers all three; the watch messages the orchestrator, never the worker.

**Function level is kept, with one fix.** The probe (scratchpad t6087/probe.mjs on overlap.mjs's `partsOf`) shows a
new function credits its neighbours: inserting `d_fn` between `b_fn` and `c_fn` gives parts `d_fn, b_fn, c_fn`;
adding `helper` at a file's end gives `helper, c_fn`. git's `-U0` hunk starts at the doc comment (so "above" finds the
previous item) and ends on a blank line (so the trailing-comment rule finds the next one). Unfixed, nearly every
added helper would be reported. The fix in `partsOf`: "above" scans from the hunk's first added line that is not
blank, comment or attribute (when it has one), and the "below" rule looks at the last changed line that is not
blank. This also stops clash lines and launch refusals naming a neighbour that wasn't touched. If this fix had been
costly, file-level coverage would have been the fallback; it is a few lines in one function.

**Not taken:** blocking the report or the landing (her call: deter). Running the look every minute: the clash group
runs every 5 minutes (`QUIET_EVERY`), overlap.mjs takes about 3 s (timed on master 12-10), and workers report tens of
minutes apart, so 5 minutes is "at once" in practice.

## 2. Changes, by file and function
- **checks/overlap.mjs**
  - `partsOf`: the two attribution changes above. The rest of the hunk walk is unchanged.
  - New `unplanned(o)`, after `ownerPartsFor`: for an owner with a non-empty `declared`, each non-doc file in
    `o.changed` not covered by the rule, as `{ file, fns }` (`fns`: the uncovered items, `use` dropped; omitted when
    the file is undeclared and its parts can't be named, or when a function-declared file's parts are null). Main tree
    and undeclared trees give [].
  - `main`: new subcommand `unplanned`, printing JSON `[{ tree, file, fns? }]` for every board tree (from `owners`).
  - Header comment: one line for the new subcommand.
- **checks/gates.mjs**
  - New exported `unplannedLines(dir)`: the tree name is `dir`'s folder name when it sits under `<maps>/.tw-trees/`;
    finds that owner in `owners(maps())` and formats `unplanned(o)`. Outside a tree, or no row: [].
  - The CLI block prints those lines before running the gates, so they show whether the gates pass or fail, and the
    exit code is unchanged. Wording (worker-facing, not player text): "Changed outside your launch's --files:
    `<file> (<fns>)`, ..." then "That is fine when a cleaner way needed it: give one line each in your report on why."
  - Header comment: mention the listing. `sourceGates` (the landing's copy) is unchanged.
- **board/watch.py**
  - New `tree_tasks(root)`: the board's tree and agent names to task ids, moved out of `clash_lines`, which then calls it.
  - New `unplanned_lines(told, root=None)`: `overlap(["unplanned"], root)`; one line per tree and file, keyed
    `unplanned: <tree> <file>` so a file is sent once whatever its function list does later; a file that is no
    longer reported leaves `told` (as `clash_lines`). Line: "unplanned: `<tree>` (`<tasks>`) changed `<file>`
    (`<fns>`), outside its launch --files; its report owes one line on why".
  - `tick`: ("unplanned", unplanned_lines) joins the quiet/clash/land tuple, routed by `actions.task_roles` like them.
  - Module docstring: one "unplanned:" bullet in "Looks and cadences".
- **docs/orchestrator-ref.md** "Overlap": one sentence: an `unplanned:` line is a tree changing a file or function
  its launch didn't declare; allowed (her 12-10), read the why in its report, and act only when a `clash:` line also
  names it.
- **trainworld/CLAUDE.md** (the orchestrator's edit, not the worker's), the "Before starting" bullet becomes:
  > **Before starting**, `git status` and the "taking" marks; leave other agents' files alone. You may change a file
  > or function your launch didn't list when a cleaner way needs it; gates.mjs lists those and asks for one line on
  > why in your report (her 12-10).

## 3. Readers, from grep, with the owner
| Moved or shared | Readers (file:line) | Owner |
|---|---|---|
| `partsOf` (overlap.mjs:148) | overlap.mjs:238 `ownerPartsFor` (clashes, launch refusals); new `unplanned`; not imported elsewhere (agent-tree.mjs:47 and remove.test.mjs:9 import other names) | overlap.mjs |
| `owners` (overlap.mjs:256) | overlap.mjs:364, :376 `main`; agent-tree.mjs:1296; new: gates.mjs `unplannedLines`, `main`'s `unplanned` | overlap.mjs |
| Board row `files` | written tasks.py:593 `take` (from `cmd_launch` :654, :667); read overlap.mjs:249 `boardTrees` only | tasks.py `take` |
| `overlap()` (watch.py:173) | watch.py:188 `clash_lines`, :218 `with_work`; new `unplanned_lines` | watch.py |
| by-tree task map (inline in `clash_lines`, watch.py:191-202) | `clash_lines` only; moves to `tree_tasks`, read by `clash_lines` and `unplanned_lines` | watch.py |
| The look tuple in `tick` (watch.py:473) | test_watch.py:224, :245, :262 mock each look; each must also mock `unplanned_lines` | watch.py |
| gates.mjs CLI block | every worker (brief.py:336 `gate_line`); agent-tree.mjs:49 imports `sourceGates` only, unchanged | gates.mjs |
| The "didn't list" rule | trainworld/CLAUDE.md:123-125 only (no copy in gemini_agent.py, builder.py, brief.py or the tw-builder agent) | CLAUDE.md |

## Deletes
```
## Deletes
- board/watch.py clash_lines' inline board-to-task map: moved to tree_tasks
- trainworld/CLAUDE.md "a Neon worker asks at once" and "name it in your report ... other trees": gates.mjs asks, the watch tells the orchestrator (orchestrator's edit)
```

## 5. What the player will see
Nothing; this is agent tooling. No player text, no changelog item.

## 6. Edit time
Not game code: nothing per edit, preview or save. The watch adds one `overlap.mjs unplanned` call (about 3 s) every
5 minutes; gates.mjs adds one `owners` read (the same 3 s) per worker run.

## 7. Derived state
None. Coverage is worked out from the stored declaration and git on each call. The watch's `told["unplanned"]` is
the same send-once memory as `told["clash"]`.

## 8. Production files
- `trainworld/checks/overlap.mjs#*` (`partsOf`, new `unplanned`, `main`, header comment; the header hunk and a new
  name count as the whole file anyway, and no open tree after T-6086 edits it)
- `trainworld/checks/gates.mjs#*` (new `unplannedLines`, the CLI block, header comment: same reason)
- `trainworld/board/watch.py` (`tree_tasks` new, `clash_lines`, `unplanned_lines` new, `tick`, module docstring)
- Tests: `trainworld/tools/test_overlap.py`, `trainworld/board/test_watch.py`
- Docs: `trainworld/docs/orchestrator-ref.md`
- Orchestrator, at landing: `trainworld/CLAUDE.md` (the wording above)

## 9. Done command and tests
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_overlap.py trainworld/board/test_watch.py`
- `node trainworld/checks/overlap.mjs --json` before the first edit and at the end: the same clash list, or fewer
  where a clash named only an untouched neighbour (name each such drop). Stop rule: a clash the end run adds.
- `node trainworld/checks/overlap.mjs unplanned` on the live board: paste it; for each entry, check the tree's board
  row. Stop rule: an entry whose row declares the file whole, or names every listed function.
- `node trainworld/checks/gates.mjs --change tooling` in its own tree: with the launch declared as in section 8 it
  prints no "Changed outside" lines; paste the output.

**Tests** (fixtures: test_overlap.py `FunctionOverlap` setUp, with `RS_BASE` and `TS_BASE`; test_watch.py
`ClashAndTickTest`):
- `FunctionOverlap`: inserting a new `d_fn` (doc comment, blank line) between `b_fn` and `c_fn` in tree a gives
  `partsOf` exactly `d_fn`; a `helper` appended at the end gives exactly `helper`; the existing doc-comment and
  `use` tests keep their results.
- `FunctionOverlap`: with a's row declaring `sim/x.rs#b_fn`, `unplanned` lists nothing for a `b_fn` body edit,
  `sim/x.rs (c_fn)` when `c_fn` is also edited, nothing with `#*`; an undeclared `app/y.ts` edit is listed; a `.md`
  edit is not; tree b, with no declaration, lists nothing.
- `ClashAndTickTest`: `unplanned_lines` with `overlap` mocked sends one line per tree and file with the row's task
  ids, nothing on a second call, nothing when only the function list grows, and the file again after it left the
  answer once. The three tick tests mock `unplanned_lines` beside the other looks.
- No gates.mjs test: `unplannedLines` only formats `unplanned`, and the done command shows it in the tree.

## 10. Estimate and builder
Similar tooling landings: T-5701 (gates.mjs for workers, +130/-72) 18 min launch to landing; T-5761 (overlap.mjs and
the clash look, +207/-41) 40 min; T-6086's plan, the same files, estimated 30-35 min. This is about +110/-20 across
three code files and two test files: **about 40-45 min**. Builder: **Gemini Neon** (`-m unittest` and
`node trainworld/checks/*.mjs` are in its allowlist).

**For the orchestrator:** a launch with no `--files` is still allowed and gets no unplanned check (nothing to compare
with). Requiring `--files` on every writing launch, which T-6086's plan left out, would close that; file it only if
an undeclared tree goes somewhere it shouldn't.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing
