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
- The landing agent runs `venv/Scripts/python.exe trainworld/tools/close_check.py T-123 --review` in the background (`--tree <name>` for a tree other
  than t123).
- FIX sends the findings to the worker to verify; PASS leaves a final report unread for `agent-tree.mjs finish`. Send the printed message
  yourself for an Agent-tool builder. Settle PLAN CHANGE in the plan before resuming by hand. A failed review sends nothing: choose
  `--reviewer opus|neon|astra` to retry. `--hold` for a fresh worker or a `--left` landing, `--ask "<question>"` for another look.
  Screenshot and text reviews are separate.
- **The review checks the diff against the plan's readers list.** If a landed bug is ever traced to code an early review passed, tell her.
- **Fix review findings when found**: a real finding gets a fix agent, batched by area; `notes/release-findings.md` holds only those not yet
  handed out. On an already-green multi-stage branch, land it and file the non-blocking findings as separate `[P1]` tasks instead of
  editing them in first (save-corruption and crash bugs still block). The fixing agent checks a finding against the code first; no
  re-review unless the fix touches saves or money. A master bench that moves when the batch didn't touch speed is noted, not chased.
- **Never wait on a quota-limited reviewer during development**: skip it, or fall back to the other model for a saves review.

## The landing agent

One agent takes each finished change from its builder's report to master, so the
orchestrator doesn't. The orchestrator forwards it one line per report and resumes it by id.

- It sweeps the reports and runs the review when the code has had none since its last change (`--hold --ask`).
- After the review passes it resumes a "Code written" builder once: the builder fixes the findings, rebases, runs every remaining
  check itself and reports "ready to land" with the landing sentence and outcome. The landing agent doesn't run or read those checks.
- It then compares the players' saves' figures for a simulation change, lands and marks the report read.
- **A tree without sim/ changes doesn't wait for simulation work** (Anita, 12-27; notes/T-7976-plan.md). Once it is ready and not held, start its
  `finish` in the background as soon as no other `finish` is still before its commit: also while you test a sim/ tree, and while master's full
  tests run after a landing. Add no check the builder or `finish` already runs. Simulation trees still go one landing (or one `--and` round) at a time.
- Its only command that may commit is `agent-tree.mjs finish`: no other commit, no publish, 8800 rebuild or code edits, and no push
  but a `tw/` branch's for the full Rust tests ("Land and archive a tree").
- Back to the orchestrator: lines that moved over 0.1% without a known reason, a finding that changes a rule, an expected test
  result or what a player sees beyond the plan, new player text, a refused command, and files left uncommitted.

## Commits

- **Commit without asking** in the main tree with `node trainworld/checks/agent-tree.mjs commit -m "<one plain sentence>" -- <paths>`
  using explicit `trainworld/` files (and root `serve.py` for board changes). Check the staged diff of shared docs right before.
- **Game json** is never committed by hand: runs, joins and queue jobs sync it (`pipeline/run_commit.py sync`); by hand only when a report says sync was
  skipped or refused.
- **Shared files** (`notes/handoff*.md`, `TASKS.md`, `ARCHIVE.md`, `LINES.md`, `DECISIONS.md`): small edits, never rewritten wholesale; stage only
  your own lines (`checks/keep_hunks.py`), then use `agent-tree.mjs commit --staged -m "..." -- <all staged paths>`. The other orchestrator may have uncommitted lines there.
- **Uncommitted on purpose**: `TODO.md` (hers), `notes/asks-log.jsonl`, `board-live.json`, `orch-messages.jsonl`, `agent-rounds.json`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`.
- **A figure-diff script in a tree** ends with `git -C .tw-trees/<t> checkout -- trainworld/app/src/game/`, so finish can remove the tree.
- **Taking back a rule or doc change**: retype the lines by hand; revert a file only when it is many lines.

## Land and archive a tree

`node trainworld/checks/agent-tree.mjs finish <name> "<sentence>" --task T-1,T-2 --outcome "..." --change <kind>` (its header lists every
option, the checks it runs and what it refuses; `--dry-run` first when unsure, `--coauthor` for a contributor's PR, `--and` for a round).

- Rebase or build in a builder's tree only after its final report; when the newest review is newer than the report, ask the orchestrator first.
- Each tree rebases, makes its commit and runs the checks that apply by itself; `finish` prints when it runs them again and why. Use
  `--skip-checks` only for a known failure on master.
- **Before landing any other sim/ change** than those in the next point, run `agent_cargo.py test` with no test names in the rebased tree before
  `finish`, or name the run that passed on that exact code. Cover every module the change touches, even those the builder left out.
- **A change to how lines, stops or saves work runs the full Rust tests before the merge** (Anita, 12-25: "can run all the tests before merging changes to those";
  twice that night the full run failed after a merge and held up every other landing), after the review. Once the tree has had its
  last rebase, push its branch once (`git push origin tw/<name>`) if it needs a first full run. Run `agent_cargo.py test --full` in the tree.
  It completes a GitHub or cloud pass with the save tests here. Without a remote pass it runs the full suite here.
  If a full run failed here on that same sim/, retry here immediately with the same command and skip the push. After another rebase push under a new name
  (`git push origin tw/<name>:refs/heads/tw/<name>-2`), never forced. When unsure whether a change is one of these, it is. Finished changes may be stacked in one tree's run. If master's sim/ moved meanwhile, run it again.
- Before landing a change to any file `finish` uses, run `node --test trainworld/checks/chain.test.mjs` (about 5 minutes).
- **A sim/ landing completes the Rust tests after it is on master** (notes/T-7780.md), in its last tree. A full pass here suffices. A GitHub or cloud pass needs the `kept_save` tests here on that exact sim/ too.
  Read the cloud builder's report yourself. Check the pushed `claude/` branch, full commit, workflow Rust version and zero failures in both runs before recording
  `venv/Scripts/python.exe trainworld/tools/master_tests.py cloud <commit> --passed <with-demand> --without-demand <without-demand>`.
  `finish` pushes master to `tw/master-tests` for GitHub only for a first full run. Tasks, reports and the board are done by then. On success `finish` removes the tree as usual. On failure it prints the path and keeps the tree for repairs.
  A failure messages the main orchestrator, and while master
  has that sim/ no sim/ change lands but the fix, alone, with `--fixes-master`. After a `finish` that died, or a revert by hand to a sim/ that never
  passed: `agent_cargo.py test --full` in the main tree.
- **Trees without sim/ changes land meanwhile.** Take them out of a stack that holds a sim/ tree and land them as soon as the preceding `finish` has committed.
- **GitHub runs the full Rust tests at most 20 times a day** (New York time), counting every push of a `tw/` branch that touches sim/, refused and
  cancelled runs too. The limit is `MAX_RUNS_A_DAY` in `.github/workflows/sim-tests.yml` and changes only on Anita's word.
- **Several simulation trees in one landing** (`--and`, up to four): hold the first for at most 30 minutes to collect others; app trees and a fix
  Anita waits for never wait. No tree in a group can use `--skip-checks`; send each tree's approvals with it. A failed tree is set aside: read the final failures even when
  others landed. After publication, `finish` prints what is left to do (missing ledger rows, parked changelogs, WASM, removals); a tree
  that gained edits is kept and named: look before removing it.
- After rebase, the gates require each new or renumbered numeric `*_LEVEL` in `sim/src/track/save.rs` to match the tree's save level, except for TWT7's independent `BODY_LEVEL` and `*_BODY_LEVEL`.
- **Order of a sim/ change's last round**: the full Rust run first, held saves beside it, then edit-work and riders on the typical save. A tree has one
  build folder, so a riders run holds up the full run. Riders on the big save only when the change can move riders on a line that save holds.
- Changes to save levels, conversions or load repair run `checks/held-saves.mjs --landing` including the typical save. Release prep checks all held saves.
  Every line that runs on opening needs an entry in the reference; `--pin` adds a missing one.
  A drop of more than 2% in peak trains an hour needs its own approval per line, even alongside a route change.
  Use `--fewer-trains "<held.save>" <id> --why "<decision and reason>"`. A refusal lists the losses,
  the lines and the verdict file, and prints the command to approve specific routes (`--pin`, `--stopped`, `--rail-loss`, each with
  `--why "<decision and reason>"`; one save per flag) or one line's changed stop count (`--stop-count`, one line per flag). Compare with `--new <main tree's app/src/wasm/track>` to see whether master already
  fails. Approve only what Anita or a decision covers; `--all` only when she approves replacing the whole reference. Every flag: the
  script's top.
- Quote the final changelog ids it prints; check each change has its item, with an area. A moved item that repeats or contradicts an
  unpublished one: merge or hide it yourself (`changelog.py reword`, `hide`), tell her in one line, no question. A `WARNING overlap` names
  another board tree that changed the same files: tell its agent.
- **Not done stops it**: `finish` refuses while the newest builder report (including a Claude hand-back) ends `Fate: left: ...`
  or the notes have a "not done" heading, and the close check
  (the other model reads goal, report, notes and diff) refuses what it finds unfinished. Answer it, never route around it: do the rest,
  land with `--left T-x "<what is left>"`, or file the rest and add `--rest T-y`. Never `tasks.py close` a landed code task. A left step
  only you can run: run it, and resume the worker to check it and report `Fate: done`.
- `--no-close-check "<why>"` only when both reviewers fail. `--goal-ok <ask id>` only for a `further away` verdict, with her answered ask.
- `--rules-ok "<her words>"` or `--rules-ok <answered ask id>` when the tree adds, rewords or drops a `docs/track-rules.md` row: show her the rows first.
- A `--task`'s notes with a `## Deletes` block are the `--deletes` file without the flag.
- **Joint trees** (`stack<n>`, `looks<n>`) are rebased and their app tests run again when master moved in `app/` or `sim/` since they ran.
- **Live worker guard**: `finish`, `land` and `remove` refuse while the tree's worker runs or has run since the finish began. Wait for its
  report, then finish again.
- The watch's `land together:` line groups unread trees ready for finish into one `--and` round. Fill its placeholders.
  A new round needs a new report, even when a temporary hold lifts.
- **Merge window**: `agent-tree.mjs hold <name> "<why>"` keeps master still while a long merge is resolved, for that tree (`release` ends it).
- **Two trees adding names to the same track-rules row** conflict on rebase: merge the code column by hand, then `agent-tree.mjs continue <t>`.
- **Land first, thank after**: a SendMessage to a builder, even a thanks, reopens its session, and `finish` refuses its tree until it hands back.
- **What no gate catches**: a country rebuild updates `docs/data-register.md`.
- Don't commit `notes/T-x.md` on master while a tree is open on T-x; it lands with the tree.
- **The landing's figure diff** (trainworld/CLAUDE.md budget table) and `perf_bench.mjs build` are yours: before and after,
  `agent_cargo.py figures --player typical --rounds 3 --lines <csv>`, then the same with `--player big`, from Bash (`--own-rows` reads a tree's own `app/src/game`; the figure diff stays on master's rows).
  The comparison includes each save's fares and leaves out sandbox borders. Workers are refused `perf_bench.mjs build`: build both dists yourself
  and brief the bench worker with `compare <base dist> <tree dist>` only.
- **Complexity**: note landings whose complexity line went up as one line in the day's summary.
