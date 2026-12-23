# Orchestrator: code reviews, landing and commits

Read on a "Code written" report, and before a review, `finish` or a commit (before the session's first landing at the latest). Both
orchestrators.

Development is the default: less review and testing while not ready to ship. Land each change on master as its own commit once its
builder's tests (typecheck, budget row, one game run) pass. No long-lived branches: new behaviour lands on master switched off, a model
or save-format rework lands in slices (bridge-only slices may merge when keeping master working after every slice slows a chain down;
8800 waits until master works again), and crash rounds, the Asia edit bench and reference saves are publish checks.

## Code reviews

Which model reviews: `docs/orchestrator.md` "Current settings".

- **Every finished App or Python code task** gets one adversarial review before landing. Exempt: UI/CSS-only changes, text-only changes
  (a Neon text pass instead), docs and notes, and agent tooling or checks outside world data (world-data tooling writes shared data and
  gets the review). Her must-haves: track and stations, the demand model and trip choice, saves, money and fares, pipeline data joins.
- Run `venv/Scripts/python.exe trainworld/tools/close_check.py T-123 --review` in the background (add `--tree <name>` for a tree other than t123).
  Sim workers report "Code written" before the closing full suite. The command runs both Helium reads together for that report
  and gives them to the reviewer to judge. Add the row to notes/T-7323.md. At landing the close check reads what came after.
- FIX sends the findings to the worker to verify; PASS leaves a final report unread for `agent-tree.mjs finish` (a "Code written"
  builder: "The landing agent" below). Send the printed message yourself for an Agent-tool builder. Settle PLAN CHANGE in the plan before
  resuming by hand. A failed or incomplete review sends nothing. Choose `--reviewer opus|neon|astra` to retry a failed reviewer.
- Use `--hold` for a fresh worker or a `--left` landing (review only), `--ask "<question>"` to force another look.
  Screenshot and text reviews stay separate.
- **The review checks the diff against the plan's readers list.** If a landed bug is ever traced to code an early review passed, tell her.
- **Fix review findings when found**: a real finding gets a fix agent, batched by area; `notes/release-findings.md` holds only those not yet
  handed out. On an already-green multi-stage branch, land it and file the non-blocking findings as separate `[P1]` tasks instead of
  editing them in first (save-corruption and crash bugs still block). The fixing agent checks a finding against the code first; no
  re-review unless the fix touches saves or money. A master bench that moves when the batch didn't touch speed is noted, not chased.
- **Never wait on a quota-limited reviewer during development**: skip it, or fall back to the other model for a saves review.

## The landing agent

One agent takes each finished change from its builder's report to master, one at a time (Anita 12-22: "land: yes"), so the
orchestrator doesn't. The orchestrator forwards it one line per report and resumes it by id.

- It sweeps the reports and runs the review when the code has had none since its last change (`--hold --ask`).
- After the review passes it resumes a "Code written" builder once: the builder fixes the findings, rebases, runs every remaining
  check itself and reports "ready to land" with the landing sentence and outcome. The landing agent doesn't run or read those checks.
- It then compares New York's figures for a simulation change, lands and marks the report read.
- Its only command that may commit is `agent-tree.mjs finish`: no other commit, no push, publish, 8800 rebuild or code edits.
- Back to the orchestrator: lines that moved over 0.1% without a known reason, a finding that changes a rule, an expected test
  result or what a player sees beyond the plan, new player text, a refused command, and files left uncommitted.

## Commits

- **Commit without asking**: explicit `trainworld/` paths (and root `serve.py` for board changes), one plain sentence
  (`git commit -m "..." -- <paths>`, `git add` new files first). Check the staged diff of shared docs right before. Push maps master a
  couple of times a session.
- **Game json** is never committed by hand: runs, joins and queue jobs sync master's from the newest passing freeze
  (`pipeline/run_commit.py sync`); sync by hand (`run_commit.py sync [--freeze STAMP]`) only when a report says sync was skipped or refused.
  `agent-tree.mjs` refuses direct edits to `freeze.GAME` files, and the next sync overwrites any stray commit.
- **Shared files** (`notes/handoff.md`, `notes/handoff-world.md`, `TASKS.md`, `ARCHIVE.md`, `LINES.md`, `DECISIONS.md`): stage only your own lines
  (`checks/keep_hunks.py`); the other orchestrator may have uncommitted lines there. After keep_hunks commit with no `--` paths.
- **Uncommitted on purpose**: `TODO.md` (hers), `notes/asks-log.jsonl`, `board-live.json`, `orch-messages.jsonl`, `agent-rounds.json`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`.
- **Figure-diff scripts in a tree** end with `git -C .tw-trees/<t> checkout -- trainworld/app/src/game/` before the tree remove line, or `agent-tree.mjs remove` refuses the dirty tree.
- **Taking back a rule or doc change**: retype the lines by hand; revert a file only when it is many lines.

## Land and archive a tree

`node trainworld/checks/agent-tree.mjs finish <name> "<sentence>" --task T-1,T-2 --outcome "..." --change <kind>` (its header lists every
option, the checks it runs and what it refuses; `--dry-run` first when unsure, `--coauthor` for a contributor's PR, `--and` for a round).

- Each tree rebases, rebuilds the wiki when needed and makes its finished commit before running the applicable
  checks. An app tree waits for the main WASM before testing. Under `landing.lock`, checks stand if the tree
  stayed clean at that commit and none of the paths master touched could affect this landing's checks
  (`restarts` in `checks/landing-checks.mjs`). Otherwise the checks run
  again. A changed simulation hash for a simulation landing releases the lock for another full run.
  The fast-forward targets the verified commit id. Use `--skip-checks` only for a known failure on master.
- **Simulation grouping trial until 12-24, T-7324** (three days from landing). Hold the first ready simulation
  tree for at most 30 minutes to collect others. Send up to four together with `--and`. App trees never wait
  for a group. Land a fix Anita is waiting for immediately. To stop the trial, send one simulation tree per call.
  Start with two and check the log for one full run, one `master is now`, and a commit and ledger row per tree.
- During the trial, a round lands trees without simulation changes first, individually. A lone simulation tree
  uses its own build. With two or more, each rebases and passes its own gates and compile check. No simulation
  tree in a group can use `--skip-checks`. The detached `.tw-trees/round-bench` stacks the commits in order,
  tests the top outside the lock and publishes the whole chain in one fast-forward. Send approvals with their trees.
- A failed tree is set aside. Read the final failures even when other trees landed. A failing combined check
  must fail again on the top before a search by halves and one retry of the remaining group. An inconclusive search or another failure
  leaves the simulation group unlanded. Retry conflicts against the new master. Before publication a retry
  can reuse the bench. After publication use the `publishing` line to recover missing ledger rows, check
  parked changelogs and approvals, then finish any outstanding WASM, removal and task steps. A failed ledger write
  warns and archiving continues. If a tree gains edits after publication, `finish` names the files, keeps the tree
  and archives the landed task. Inspect those files before removing it.
- Changes to save levels, conversions or load repair run `checks/held-saves.mjs --landing` on ten saves.
  Approvals always recheck the verdict under the lock because the reference lives outside Git.
  Release prep checks all 40. Dry runs print the trigger.
  A refusal lists losses, affected lines and the verdict file. Compare
  with `--new <main tree's app/src/wasm/track>` to see whether master already fails. The reference preserves routes
  from before T-6551 plus the approved changes recorded in its pin history. With approval for specific routes,
  retry the printed `finish` command with `--pin "<held.save>:<id,id,...>" --why "<decision and reason>"` per save.
  Only running lines with unchanged stop counts qualify for `--pin`. For approved lines whose sole failure is
  `stopped`, use `--stopped "<held.save>:<id,id,...>" --why "<decision and reason>"` to remove them from the
  reference. For an approved loss over 1 m, repeat `--rail-loss "<held.save>" --why "<decision and reason>"`
  per affected save. This updates only that save's rail total. Other failures still block landing.
  The landing writes approvals after master fast-forwards, while
  it still holds the lock. Standalone `held-saves.mjs pin` takes one save per run (a repeated `--lines` keeps only the last) and accepts main or archived WASM with `--lines` for routes
  or `--stopped` for removals. It also accepts the same repeated `--rail-loss` and `--why` pairs.
  A missing rail total warns. Use `--rail` with master's WASM to fill only missing totals.
  Use `--all` only when Anita approves
  replacing the entire reference.
- If `docs/track-rules.md` gains rule rows or words, tell Anita directly in the message reporting that landing.
  Include the before and after counts for both rule rows and words for that tree, even in a round.
  Growth alone never blocks a landing.
- Quote the final changelog ids it prints; check each change has its item, with an area. A moved item that repeats or contradicts an
  unpublished one: merge or hide it yourself (`changelog.py reword`, `hide`), tell her in one line, no question. A `WARNING overlap` names
  another board tree that changed the same files: tell its agent.
- **Not done stops it**: `--task` is refused before anything changes while the worker's report ends `Fate: left: ...` (older reports: a line
  starting "Not done") or the task's notes have a "not done" heading. Land with `--left T-x "<what is left>"`, or file the rest and add
  `--rest T-y` (the archive line names it).
- **The close check** starts for every open `--task` once finish validates the round. It runs alongside preparation.
  Only trees with passing answers can enter the landing. A refusal can leave a tree rebased and its changelog parked for retry.
  `tools/close_check.py` asks Neon (Opus when it fails) to read the goal, newest worker report, later agent reports, notes and diff.
  When the task had a "Code written" review, it runs on the other model than the builder (Astra for Neon work, Opus when Astra fails) and also checks what was
  added after that review for new special cases, changed rules, or unplanned additions. `"not done: <item>"` blocks landing (`--rest T-y`
  adds T-y's Goal to the brief, as evidence for the reviewer, never bypassing a refusal), both reviewers failing refuses unless
  `--no-close-check "<why>"`, and the answer ends the archive line. A `--task`'s notes with a `## Deletes` block are the `--deletes` file
  without the flag.
  The runner asks the other model to check the first `Fate: done` draft once per task per run. Finish reuses a pass
  while trainworld/ is unchanged (including untracked files, excluding copied game JSON). A changed tree, failed
  draft check, `--rest` or `--goal-ok` requires a fresh review.
  Only for a `further away` verdict, pass `finish --goal-ok <ask id>` with her answered ask approving the trade. The archive and commit record the id.
- **A not-done refusal is answered, never routed around**: do the rest, or file each unfinished item as its own task for `--rest`; never
  `tasks.py close` a landed code task. Where the left step is one only you can run, run it and resume the worker to check it and report
  `Fate: done`.
- **Live worker guard**: `finish`, `land` and `remove` refuse while the tree's worker runs or has run since the finish began. Wait for its
  report, then finish again.
- The watch's `land together:` line groups unread trees ready for finish into one `--and` round. Fill its placeholders.
  A new round needs a new report, even when a temporary hold lifts.
- **Merge window**: `agent-tree.mjs hold <name> "<why>"` keeps master still while a long merge is resolved, for that tree (`release` ends it).
- **Two trees adding names to the same track-rules row** conflict on rebase: merge the code column by hand, then `agent-tree.mjs continue <t>`.
- **Land first, thank after**: a SendMessage to a builder, even a thanks, reopens its session, and `finish` refuses its tree until it hands back.
- **What no gate catches**: a country rebuild updates `docs/data-register.md`.
- Don't commit `notes/T-x.md` on master while a tree is open on T-x; it lands with the tree.
- **The landing's NYC figure diff** (trainworld/CLAUDE.md budget table) and `perf_bench.mjs build` are yours:
  `agent_cargo.py figures --zones nyc --save C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7385/bus30.net --save-level 34 --market "," --rounds 3 --lines <csv>`
  (extracted from `artifacts/trainworld/t3924/bus30.save`, 109 rail + 30 bus lines; take before and after on this same file),
  from Bash (pattern: `artifacts/trainworld/scratch/fdtrack/run5.sh`). Workers are refused `perf_bench.mjs build`: build both dists yourself
  and brief the bench worker with `compare <base dist> <tree dist>` only.
- **Complexity**: note landings whose complexity line went up as one line in the day's summary.
