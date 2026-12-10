# T-6086 plan: launch refuses a whole code file or folder by default

Read-only round (Opus, 2026-12-10), against master 818715e1f. Sources: TASKS.md T-6086, checks/overlap.mjs,
tools/tasks.py (`cmd_launch`, `overlap_refusal`, `planned_paths`), board/watch.py (`idle_line`, `next_launch`),
docs/orchestrator-ref.md "Overlap", notes/T-6061-plan.md, notes/T-6062-plan.md, notes/T-5861-plan.md. Nothing was run.
Tooling under the freeze; her yes lifts it for this task.

## 1. Simplest model and invariant
**Invariant:** a tree holds only what it changed plus what was declared for it, and every declared code file
(.rs, .ts, .tsx, .mjs, .js) names its functions (`path#fn1#fn2`, `#use`) or says whole on purpose (`path#*`). A
folder is never declared. Docs never count (unchanged). Other files (.py, .json, ...) are declared as today. Nothing
guesses a declaration from prose.

**Why the stalls happened:** `declEntry` turns a bare code path into "whole file", and `meets` lets `x/` hold every
file under it, so `sim/src/track/` or a bare `runs.rs` held far more than the tree edits (t6030's board row today holds 8
whole .rs files). Refusing those two forms at launch, with an error that names both accepted forms, makes the narrow
form the only way in. Nothing is stored that wasn't before; the board row keeps the declaration as typed.

**Why the watch offered tooling files for T-6062:** `next_launch` (board/watch.py) builds `--files` from
`tasks.planned_paths`, which runs `PLANNED_PATH` over the whole plan text: readers tables, done commands, everything.
notes/T-6062-plan.md writes its production files relative to `sim/src/track/` (`world/remap.rs#TrackRemap::home...`),
which the pattern can't match, so all it found were the done commands' `trainworld/tools/agent_cargo.py`,
`trainworld/checks/load-invariants.mjs` and `trainworld/checks/gates.mjs`. Every plan's done commands name
`checks/gates.mjs`, so the scrape was polluted for every plan, and under the new rule a bare `gates.mjs` would get every
suggested line refused. Plans' production lists are free prose (annotations like "(station block)", `Type::method`,
shorthand folders), so no scrape can be right. **The watch leaves `--files` out** and says where they come from; the
orchestrator copies them from the plan's production files (planner brief item 8), and the launch check now refuses a
bad form with an error naming the fix.

**Nothing simpler:** keeping the scrape but filtering it would need a second copy of the code-extension rule in Python
and still pick up done commands. Requiring `--files` on every writing launch (which would let `HOTSPOTS` go) is a
separate call, not taken here: today's undeclared launch and its hotspot refusal stay as they are.

## 2. Changes, by file and function
- **checks/overlap.mjs**
  - `declEntry`: a `*` among the names means the whole file (fns null), so `#*` and a stored bare path read the same.
  - New `declProblems(declared, root)`, beside `declEntry`: one line per bad entry, skipping docs (`isDoc`) first:
    - a folder (trailing `/`, or a directory on disk under `root`): "`<p>` is a folder: name its files (code files as
      `<p>x.rs#fn1#fn2`, or `#*` for a whole file)";
    - a code file (`supportsParts`) with no names: "`<p>` is a code file: declare the functions it edits as
      `<p>#fn1#fn2`, or `<p>#*` to hold the whole file".
  - `launchRefusals`: return `declProblems`' lines first when there are any (no owner checks on a malformed list).
  - `meets` goes: with folders refused, every comparison is plain equality (`ownerPartsFor`, `launchRefusals`, the
    `HOTSPOTS` filter). `ownerPartsFor`'s and `launchRefusals`' "different path, so a folder" branches go with it.
  - Comments: the header's declaration sentence and `normPath`'s ("or with a trailing / a folder") say the new forms.
- **tools/tasks.py**
  - `PLANNED_PATH` and `planned_paths` go (one reader, the watch).
  - Module docstring's launch paragraph and `main`'s `--files` help: `path#fn1#fn2` or `path#*` for code files, no
    folders, other files as today.
- **board/watch.py** `next_launch`: asks `tasks.overlap_refusal(r, tree, [])` (the hotspot check only, as an
  undeclared launch would be asked) and adds "--files from its plan" to the line's notes; no `--files` in the line.
  Docstring: "top task ... that no shared hotspot file blocks".
- **docs/orchestrator-ref.md**: "Overlap" (the forms, folders refused, the error) and "How many" (the idle line's
  launch line has no `--files`; take them from the plan's production files).

## 3. Readers, from grep, with the owner
| Moved or shared | Readers (file:line) | Owner |
|---|---|---|
| `declEntry` (overlap.mjs:65) | overlap.mjs:72 `isDoc`, :210 `ownerPartsFor`, :286 and :296 `launchRefusals` | overlap.mjs |
| `meets` (overlap.mjs:70, goes) | overlap.mjs:211, :301, :320; not imported anywhere (agent-tree.mjs:47 and remove.test.mjs:9 import other names) | overlap.mjs |
| `launchRefusals` (overlap.mjs:283) | overlap.mjs:345 `main`; through `overlap_refusal` tasks.py:691, called from `cmd_launch` tasks.py:675 and `next_launch` watch.py:106 | overlap.mjs |
| `planned_paths` / `PLANNED_PATH` (tasks.py:434, :326, go) | watch.py:105 `next_launch` only; tests test_watch.py:145, :155, :169-182, test_upnext_short.py:61 | tasks.py |
| `plan_texts` (tasks.py:424, stays) | tasks.py:353 `plan_problem` (its other reader, :439, goes) | tasks.py |
| `next_launch` (watch.py:96) | watch.py:92 `idle_line`; test_running_now.py:206 (snapshot, equal before and after: unchanged) | watch.py |
| Board rows' `files` | overlap.mjs:229 `boardTrees`; no row holds a folder today (board-live.json read 12-10: t6030, t6077, t6085) | tasks.py `take` |
| `overlap_refusal` mocks | test_watch.py:141, :180, :205; test_upnext_short.py:57, :141; test_brief.py:221 (unchanged) | tasks.py |

## Deletes
```
## Deletes
- tools/tasks.py PLANNED_PATH and planned_paths: the watch no longer guesses --files from plan text
- checks/overlap.mjs meets and the folder branches in ownerPartsFor and launchRefusals: folders can't be declared
- board/watch.py next_launch's files lookup and the --files suffix
- board/test_watch.py test_start_carries_fn_suffixes_from_plan_and_drops_bare_mentions
```

## 5. What the player will see
Nothing; this is the orchestrator's launch tooling. No player text, no changelog item.

## 6. Edit time
Not game code: nothing per edit, preview or save. The watch's idle line makes the same number of node calls as
before (one `overlap.mjs launch` per tried task) and reads no plan text for files any more.

## 7. Derived state
None. The declaration is stored once, on the board row, as typed; owners and parts are still read from git each call.

## 8. Production files
- `trainworld/checks/overlap.mjs#declEntry#declProblems#meets#normPath#ownerPartsFor#launchRefusals`
  (`declProblems` is new, after `declEntry`; the header comment edit makes `partsOf` count the whole file once
  changed, which is fine: no open tree edits overlap.mjs)
- `trainworld/tools/tasks.py`, `trainworld/board/watch.py`
- Tests: `trainworld/tools/test_overlap.py`, `trainworld/board/test_watch.py`, `trainworld/tools/test_upnext_short.py`
- Docs: `trainworld/docs/orchestrator-ref.md`

## 9. Done command and tests
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_overlap.py trainworld/board/test_watch.py trainworld/tools/test_upnext_short.py trainworld/board/test_running_now.py trainworld/tools/test_brief.py`
- `node trainworld/checks/overlap.mjs --json`, before the first edit and at the end: the same clash list (any
  difference is a board change between the runs, named in the report). Stop rule: a clash only one of the two runs
  has, with no board change to explain it.
- `node trainworld/checks/overlap.mjs launch t6086probe --files sim/src/track/runs.rs` refuses naming both forms;
  with `--files sim/src/track/` refuses as a folder; with `--files docs/` passes. Paste the three outputs.
- `node trainworld/checks/gates.mjs --change tooling`

**Tests** (fixtures: test_overlap.py's `Overlap` and `FunctionOverlap` setUps, test_watch.py's `IdleTest` root):
- `Overlap.test_launch_refuses_...`: the `sim/src/track/` launch is refused as a folder (not by b's hold);
  `sim/src/track` without the slash too (a directory on disk); a bare `sim/src/track/save.rs` is refused with both
  forms in the message; `sim/src/track/save.rs#*` is refused by b's hold of the whole file. `tools/c.py`, `tools/b.py`
  and `tools/a.py` keep their current results (other files as today).
- `test_docs_never_count_as_overlap` and `test_a_tree_still_being_made_...`: unchanged, `docs/` still passes.
- `FunctionOverlap.test_impl_methods_...`: bare `sim/x.rs` now gets the form refusal; `sim/x.rs#*` gets "a already
  holds sim/x.rs".
- `IdleTest.test_start_ranks_...` and test_upnext_short `test_watch_idle_below_target_only`: the start lines carry no
  `--files` and do carry "--files from its plan"; the overlap mock is called with an empty file list.
- No other new tests.

## 10. Estimate and builder
Similar finished tooling landings on overlap.mjs and the watch: T-6049 (one predicate, +8/-6) 23 min launch to
landing; T-6072 (+3/-3) 13 min; T-6064 (+9/-4) 13 min. This is about +35/-45 lines across code and tests, three test
files: **about 30-35 min**. Builder: **Gemini Neon** (every command above is in its allowlist: `-m unittest`,
`node trainworld/checks/*.mjs`).

**For the orchestrator:** after landing, t6030 (8 bare .rs) and t6077 (4 bare .ts) still hold whole files from rows
stored before the rule; they keep holding until they land. Not taken here: refusing a writing launch with no
`--files` at all (it would let `HOTSPOTS` and the undeclared-launch refusal go); file it only if an undeclared launch
causes a stall.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing
