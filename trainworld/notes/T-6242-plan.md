# T-6242 plan: Astra workers can run every routine step Neon workers run

## Settled after the stage 1 spike (orchestrator 21, 12-11; facts in notes/T-6242-spike.md)
- G4 is dropped: `:workspace` already grants `:tmpdir`. The sandbox writing her whole temp folder is accepted (Neon
  workers' write guard allows the temp folder too); `":tmpdir"="read"` is not tried.
- Write roots (scratch, run folder, G1's `.vite-temp`) go as absolute "write" keys in the permissions profile on every
  call, fresh and resume; `--add-dir` goes. Bookkeeping read entries use absolute keys, never `":workspace_roots"`.
- No bare `--` anywhere an allow rule must match: fix the test:ts rule and every prompt line and probe that writes one;
  agent_cargo forms that need `--` get another spelling or are documented as running sandboxed. cores.py#Locked's
  message names `--` as well as chaining.
- G1 stands as planned. Stage 1 is done; the build starts at the grants.

Written 12-11 against master 8257fd92b by an Opus planner. Builds on notes/T-6231-plan.md, whose "Settled 12-11" list
stands: model A (an execpolicy `allow` match runs outside the sandbox), rules in `<tree>/.codex/rules/`, the permissions
profile for bookkeeping, localhost reachable from the sandbox, the job object kept, no read limits sought. Nothing here
reopens them. Evidence: T-6240's log (artifacts/trainworld/codex/agents/t6240-20261211-214745/codex.jsonl, item_10).

## What actually failed in T-6240
- The run had no `--game` (state.json `game_arg: null`), but brief.py told it "Vite port 6240: node
  trainworld/checks/dev-nowatch.mjs 6240" and "Stop your Vite". So Astra wrote one PowerShell script: `Start-Process
  node dev-nowatch.mjs`, then wait.mjs, play.mjs start/do/stop in `try/finally`. A script is not one segment that
  matches an `allow` rule, so all of it ran inside the sandbox, where Vite's config loader writes
  `app/node_modules/.vite-temp/` (the shared junction) and got EPERM.
- Every one of its 9 commands was chained (`;`, `|`, script blocks), so none took the `allow` path. The typecheck
  and gates.mjs passed anyway: they write nothing outside the tree.
- Side finding: the read-only profile (`":workspace_roots"={...}`) applies to every writable root, and Codex created
  the missing ones as empty folders: `scratch/t6240/trainworld/TASKS.md/`, `.git/`, `.claude/` and the like, in the
  scratch folder and the run folder.
- Side finding: `codex_audit.codex_cmd` passes `--add-dir` only on a fresh `exec`, never on `exec resume`, so a held
  report or an orchestrator resume may lose the scratch and run folders as writable roots (unseen).

## Simplest model and invariant
- **Invariant: an Astra step runs where a Neon step runs.** Steps that touch the shared ledger, the git dir or a game
  run outside the sandbox as entry points, alone in their command (as agy already forces: one command per call). The
  game itself (Vite and Chrome) is hosted by the runner, as for Neon. Everything else runs inside the sandbox and needs
  only the tree plus the folders in one list, `worker_allowlist.sandbox_roots`.
- Codex differs from agy in one way: an unmatched command runs sandboxed instead of being refused. So a chained entry
  point fails late with a confusing error. The fix is not more grants but (a) the game hosted by the runner whenever
  the brief's Kind needs one, (b) the prompt saying "each entry point as a command of its own", and (c) the one shared
  write that cannot move, the cores ledger, failing at once with a message that names that fix.
- **Why nothing simpler works.** Granting the folders the chained steps write (maps root for cores.json, the tree's
  git dir, the temp folder) opens the maps root, the git config git acts on, and every Claude scratchpad. Model B
  (all inside) was ruled out in T-6231 for the same ledger. Allowing read-only cmdlets (Select-Object, Get-Content)
  so chains stay outside would run more outside the sandbox, and Select-Object/Sort-Object take script blocks.

## Survey: every routine step, what it needs, Codex today
| Step | Writes outside tree | Network, processes | Today |
|---|---|---|---|
| git reads (status, diff, grep) | none (index refresh skipped) | git | ok sandboxed; warns it can't read ~/.config/git/ignore (harmless) |
| typecheck `npm run check` | none | node tsc | ok either way (seen) |
| gates.mjs | none | git | ok sandboxed (seen) |
| `npm run test:ts` (vite-node) | `app/node_modules/.vite-temp` (bundled config), maybe `.vite` | node | alone: allow, ok (unseen). Chained: EPERM, as T-6240 |
| `node --test` tools/board/checks tests | temp (some) | node | not allowed for Codex (Neon has it): sandboxed; ok only if the sandbox's TEMP is writable (unseen) |
| own Vite (dev-nowatch.mjs) | `.vite-temp`, temp `tw-vite-cache` | listens 6100-6199, proxies 8800 | not a worker step: the runner hosts it with `--game`. Blocked only because the launch had no `--game` |
| play.mjs start/stop | temp `tw-play`, Chrome profile, ledger | detached serve + Chrome | runner's job (`--game`), as for Neon |
| play.mjs do/sim/reload, shot | count file in run folder; the shot is written by the runner's serve process | localhost to serve | alone: allow, ok (unseen). Chained: reads temp `tw-play` state (unseen if readable) |
| wait.mjs | none | none | ok either way |
| agent_cargo.py check/test/wasm | ledger, `_seed` lock and readers, git-dir `tw-sim-*`, tree target | cargo, rustc, wasm-pack; crates.io if a dep is new | alone: allow, outside under the venv guard, as Neon (unseen live). Chained: waits 10 s on `cores.json.lock`, then says the lock is held (wrong advice) |
| cores.py claim/release/list | ledger | none | same as agent_cargo |
| python -m unittest/pytest, ruff, py_compile | temp (testroot), tree caches | none | allow, ok |
| scratch scripts (`python -I <scratch>/x.py`, node) | scratch | none | sandboxed, ok; node's tmpdir may fail (unseen) |
| agent-tree.mjs rebase/continue | git dir | git | allow, ok alone |
| notes/T-xxxx.md, report | tree; the runner files the report | none | ok |
Ports: nothing to grant. Localhost works from the sandbox (settled point 6); Vite and Chrome are the runner's; Playwright
talks to Chrome by pipe inside the serve process. Benchmarks stay the orchestrator's builder's (her 11-28, 12-08).

## Stage 1: settle five unseen facts (20-30 min, Opus helper outside the worker rules, as T-6231 stage 1)
Two tiny `codex exec` calls on a throwaway tree with T-6231's command plus a runner-hosted game; results to
notes/T-6242-spike.md. 1) An allowed `node trainworld/checks/play.mjs do "<js with ; and quotes>"` matches its allow
rule. 2) TW_WORKER_RUN and TW_WORKER_TREE reach both allowed and sandboxed commands (Codex's env policy). 3) The TEMP
a sandboxed command sees, whether it can write there and read `<her temp>/tw-play/*.json`. 4) Whether
`permissions.astra.filesystem` takes absolute-path keys ("<tree>/trainworld/TASKS.md"="read", "<scratch>"="write")
and whether `exec resume` keeps writable roots, with or without `--add-dir`. 5) Whether sandboxed `npm run test:ts`
passes once `.vite-temp` is a writable root, or also writes `node_modules/.vite`.

## Grants (each needs her second look before it goes in)
- **G1 `trainworld/app/node_modules/.vite-temp`** (the main tree's real folder) as a sandbox root, only if fact 5
  says it is all test:ts needs. Allows: Vite's bundled-config temp file from a chained test:ts. Could write or delete:
  files in that one folder, which holds only those temp files (each lives for one config load, any tree's); at worst a
  deleted one fails another tree's Vite start once. Not node_modules, not `.vite`. Codex's setup helper leaves the
  ACE on the folder after the run. The runner makes the folder if it is missing before passing it.
- **G2 the run folder** (exists today, moves into the list). Allows: play.mjs's call count, the warned flag. Could
  write: its own state.json and logs, which the runner rewrites at the end.
- **G3 the scratch folder** (exists today, moves into the list). Allows: screenshots, notes, scratch scripts.
- **G4 `node --test trainworld/...test.mjs` as allow rules**, only if fact 3 shows sandboxed temp is not writable.
  Runs outside the sandbox, the same class as the `node trainworld/checks/<x>.mjs` rules already there (a worker can
  edit either); parity with Neon's `node_test_form`. One `["node", "--test", <file>]` rule per existing test file
  under NODE_TEST_DIRS (as checks_scripts does for checks), never a bare `["node", "--test"]`, which would run any file
  outside the sandbox.
- Kept on resume (fact 4): G2 and G3 on every call, through the profile if it takes absolute keys, else `--add-dir`.
- Not granted: the maps root (cores.json), the tree's git dir (config.worktree, hooks, index), the temp folder (Claude
  scratchpads; agy and Claude deny it too), all of node_modules or `.vite` (raced by every tree, T-5133), network.

## Changes
- **worker_allowlist.py#sandbox_roots** (new): the folders outside the tree a sandboxed worker command writes:
  scratch_dir(tree), the run folder, and G1; each with a one-line reason. **#codex_rules**: G4 if fact 3 needs it.
- **codex_agent.py#build_codex_cmd** takes the roots from sandbox_roots; **#PROMPT**: "run each entry point as a
  command of its own, nothing before or after it with ; | && or a script block, no Start-Process: chained, it runs in
  the sandbox and can't reach the ledger". Its node line, today "(a Vite of your own on a port in 6100-6199, never
  8800)", becomes the checks with no Vite of its own (the game, when there is one, is the runner's, per the game
  text); **#run** sets the marker env for its commands.
- **codex_audit.py#codex_cmd**: the profile's read-only entries keyed by the tree's absolute paths (no stub folders in
  other roots) and the write roots carried on resume too (fact 4 picks profile or `--add-dir`).
- **gemini_agent.py#parse_agent_cli**: for `run`/`start` with no `--game`, the brief's Kind (`agent_tokens.kind_of`)
  picks one: UI, App logic and Edit speed open `nyc`; the others none. Not on `--resume` (a run that had no game
  keeps none), and a brief that can't be read (OSError: test_claude_agent.py mocks `is_file` with no file on disk)
  means no default. All three runners use this parser, builder.py
  does not, so Claude builders keep their own Vite. Neon launches gain the default too (their skill already says pass
  `--game` for browser checks).
- **brief.py#build**: the "Vite port N: dev-nowatch.mjs" sentence and "Stop your Vite" only for Claude builders
  (`builder.MODELS`); runner-hosted workers get the runner's game text instead of a contradiction. A claude_agent.py
  fallback run with opus or sonnet still gets the line; acceptable while builder.py is the Claude path.
- **cores.py#Locked**: the marker reaches allowed (outside) commands too, so it alone proves nothing. Exit at once only
  on a PermissionError while the lock file does not exist (never on FileExistsError, nor a PermissionError while the
  file is there, which is ordinary contention or a pending delete), under the marker, with the fix ("run cores.py or agent_cargo.py as a command of its own"), not the 10 s wait and
  "delete it" advice. **twpaths.py**: the marker's name, one constant beside WORKER_TREE.

## Readers (from a search)
| Thing | Readers | Owner after |
|---|---|---|
| Codex write roots | codex_agent.py:147 add_dirs; codex_audit.py:96 `--add-dir` | worker_allowlist.sandbox_roots |
| Read-only profile | codex_agent.py:151; codex_audit.py:85-91; twpaths.py:38 BOOKKEEPING; gemini_agent.py:123 PROTECTED | unchanged owner (twpaths.BOOKKEEPING) |
| codex_cmd | codex_agent.py:143, :148; codex_audit.py:358 (audits: no roots, unchanged) | codex_audit.codex_cmd |
| Game default | gemini_agent.py:1227 `--game`; :433-460 prepare_run; :1113 run_args; builder.py:478 (own prep, unaffected) | gemini_agent.parse_agent_cli |
| Game text | gemini_agent.py:299-301; claude_agent.py:341; codex_agent.py:221 | unchanged |
| Brief's Vite line | brief.py:387, :396; builder.py:57 (refers to it) | brief.build |
| Scratch folder | worker_allowlist.py:216, :341, :521; claude_agent.py:232; builder.py:204; gemini_agent.py:449 | unchanged (scratch_dir) |
| Ledger lock | cores.py:222 Locked; cores.py:362 update | cores.Locked |

## Deletes
- The inline `add_dirs` tuple in codex_agent.build_codex_cmd; the `":workspace_roots"` form in codex_cmd's profile
  (if fact 4 allows absolute keys).

## What the player will see
Nothing. Orchestrator tooling only.

## Edit time and derived state
Not touched. Derived state: none; the rules file and the Codex command are rendered fresh at each start and resume.

## Production files (--files)
trainworld/tools/worker_allowlist.py#sandbox_roots#codex_rules, trainworld/tools/codex_agent.py#build_codex_cmd#PROMPT#run,
trainworld/tools/codex_audit.py#codex_cmd, trainworld/tools/gemini_agent.py#parse_agent_cli, trainworld/tools/brief.py#build,
cores.py#Locked, trainworld/tools/twpaths.py#SANDBOXED_RUN, trainworld/tools/test_codex_agent.py#*, trainworld/tools/test_codex_audit.py#*,
trainworld/tools/test_worker_allowlist.py#*, trainworld/tools/test_brief.py#*, trainworld/tools/test_cores.py#*,
trainworld/notes/T-6230.md (the "How to run" lines).

## Done commands and tests
- Tests (fixtures only, no Codex): the command carries the scratch and run roots on exec and on resume; the profile's
  read-only keys are the tree's paths; sandbox_roots holds every folder twpaths.writable() gives a worker except the
  temp folder and `_seed/readers` (reached only through agent_cargo, an entry point), so the guard's list and the
  sandbox's can't drift (the tree itself is in writable() but reaches Codex as `-C`, not as a root); a UI-kind brief
  with no `--game` parses to `nyc`, a Tooling one, a `--resume` and an unreadable brief to none; brief.py writes the
  Vite line for `opus` and not for `gpt-6.3-astra`; cores.Locked under the marker exits at once when the lock can't be
  made and isn't there, and still waits on FileExistsError. test_codex_agent.py's two asserts on the old relative
  read-only key and on no `--add-dir` at resume change to the new form.
  `venv/Scripts/python.exe -m unittest trainworld/tools/test_codex_agent.py trainworld/tools/test_codex_audit.py trainworld/tools/test_worker_allowlist.py
  trainworld/tools/test_brief.py trainworld/tools/test_cores.py trainworld/tools/test_gemini_agent.py
  trainworld/tools/test_claude_agent.py`, then `node trainworld/checks/gates.mjs --change tooling`.
- Landing check (the orchestrator's, about 30 min of Astra, a few % of the window): two probe briefs, each listing
  exact commands to run alone, then one chained form. **UI class**: `codex_agent.py run t6242u --brief <Kind: UI>
  --new-tree --timeout 20` with no `--game` (the default must open nyc): typecheck, gates.mjs, test:ts on one small
  test alone and with `; git status`, a play.mjs shot of `#dock` into scratch, wait.mjs on a log, cores.py claim and
  release, then `cores.py claim 1 <tree>; git status` (must show the named-fix message at once), and one refused
  Add-Content into trainworld/data. **Sim class**: `--timeout 35`, Kind sim: agent_cargo.py check, one filtered
  agent_cargo.py test, agent_cargo.py wasm; then `codex_agent.py resume` once and a file written in scratch.
  Done when both reports show every step ran, only the planted write refused, and no stub folders in scratch or the
  run folder.

## Estimate
- Comparables: T-6230 (Codex audit runner, +414) 39 min, Opus; T-6231 stage 3 (codex_agent, +701) one Neon run;
  tooling median 12 min, App-logic 18 (agent_tokens stats). This is about 150 lines over 8 files plus tests.
- Stage 1 spike 20-30 min (Opus helper, calls Codex). Build 45-60 min (Neon or Sonnet; the spike answers its open
  calls). Landing probes 30 min (orchestrator). **About 100-120 min, one landing.**

Folded 12-11 from the Neon check (notes/T-6242-check.md item 5): Locked's fast exit only when the lock can't be made
and isn't there; no game default on resume or an unreadable brief; the prompt's own-Vite line; test_codex_audit.py and
the tree-as-`-C` case in the tests; per-file `node --test` rules; G1's folder made first; the claude_agent fallback note.

VERDICT: simplest. The grants are two folders that exist today plus at most one more (G1) and one parity rule (G4),
each conditional on the spike; the rest makes the existing model reachable (runner-hosted game, one command per entry
point) and makes the one unreachable write say so.
