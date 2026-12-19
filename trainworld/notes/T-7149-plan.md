# T-7149 plan: an agent's game run fails on any banner no open task names

Planner p7149, 12-19, against master 44ce0832b. Paths under `trainworld/` unless they say otherwise. One probe was run
(below); the plan itself was not.

## For the orchestrator first
- **This landing builds half of the task.** It builds the play.mjs half: a banner fails the run unless it names an open task.
  The held-save half (a landing that adds a banner on a held save is refused) is split out as L2, below. I would build L2 as a
  hidden run after each 8800 build, not as a landing step. The figures are in "L2" below. So this landing leaves the Goal's
  second half undone, on purpose.
- **Found on master, with no owning task:** the clock worker's sweep, run in Node on the 8 landing held saves, gives 222
  "I5 drawn gap" places on 5 of them. Four are her Tallinn saves (helsinki-day-5, -77, -99, -121) and one is
  new-york-boblovespi-day-489. All are pair ends at banded z15.3-15.9: 106 at 2.00 px against a 1.995 px threshold, and the rest
  at 2.85-3.50 px, mostly joins within one piece (for example piece 83 on Line 1, day-77). They are now T-7183; start agents
  on those saves with `--banner-task T-7183`. L2 is T-7182 (after T-7149 and T-7183).
- Track rules: 0 rows added, 0 removed. Goals: none made less true (GOALS.md names no checks). Nothing a player sees.
- docs/orchestrator.md has no section "Checks must earn their load". I used CLAUDE.md "A new rule pays its way" and the brief's
  wording (weigh delay, complexity and failure risk; no big new gates).

## Simplest model and invariant
- **Invariant: a play.mjs game answers ok only while every red banner it shows was there at opening and the game was
  opened with `--banner-task` naming an open task. Any other banner fails the call. `start` and `reload` fail on the same
  rule, without waiting for a later call.**
- **Stored once:** the game keeps one task id (`bannerTask`) in its state. Whether a banner is covered comes from the banner's own
  opening tag, which `formatInvariant` already writes ("since opening" or "found later"). Today's `knownInvariants` goes: it is a
  snapshot of the banners at start, matched as a prefix on each call, and reload is exempt from it.
- **Open task:** a head line in the main checkout's TASKS.md at P1-P3. P4 is someday and doesn't count as open (CLAUDE.md
  "Tasks"). It is read from `maps()`, because a tree's copy of TASKS.md is older than the tasks filed since.
- **Why nothing simpler works:** today's printed "known invariant" is what gets waved off (T-7102). Failing on every banner,
  with no way out, blocks all work on a save with an open fault (her North America save has T-7156's). A file of accepted
  banners for each save is a second copy, and it goes stale as fixes land. One id for each banner is more than needed: the
  opening tag already separates what the save brought from what the agent's own edits caused.
- A banner on a save opened with a covered id, but "found later", still fails. That includes the rest of an opening sweep that
  an early edit cut short, which `clockInvariants.ts` then tags "found later". That is conservative, and the fix is to wait.

## Places that change
- **checks/play.mjs**
  - `parseArgs`: nothing new. `--banner-task` is a valued option.
  - `start`: checks the id with `openTask` before it spawns the game. If the id isn't open: "T-x is not an open task in
    TASKS.md". The id goes into `conf`. On ready, if `uncoveredBanners` is not empty, it prints one line per banner, stops
    the game as the failed phase does, and exits 1. The first line must be the banner line, because gemini_agent's
    `_play_error` keeps only that. The wording: `red banner on opening that no open task names: <text>. File a task for it
    (or name the open one) and start again with --banner-task T-####`. Covered banners print as `banner covered by T-x: <text>`.
  - `serve` / `open`: `state.bannerTask` replaces `knownInvariants`. `open` writes the banners it read at opening into
    `state.openingBanners`, because `start` runs in another process and reads only the state file. `start` judges those with
    `uncoveredBanners`. Each answer fails on `uncoveredBanners(await g.checkInvariants(), task)`. Reload answers are no longer
    exempt.
  - `client` reload: a reload that names a save carries its own `--banner-task`, or none. A reload with no save keeps the
    game's task (same save, after a Vite restart). `client` checks a given id with `openTask` before it posts to `serve`, the
    same as `start` does.
  - The header comment: the usage lines get `[--banner-task T-####]`, and the three lines on banners are rewritten to the rule
    above.
- **checks/lib/reads.mjs**: a new `uncoveredBanners(texts, task)` next to `formatInvariant`, which owns the tag wording. A text
  is covered only when `task` is set and the text carries the opening tag.
- **checks/twpaths.mjs**: a new `openTask(id)`, which says whether the main checkout's TASKS.md has `id` as a P1-P3 head line.
  Its pattern copies `HEAD` in tools/tasks.py. Name that copy in the report (CLAUDE.md "One copy per rule").
- **tools/gemini_agent.py**
  - `parse_agent_cli` gets `--banner-task`.
  - `run_args` and `prepare_run` read it as `getattr(a, "banner_task", None)`, as `pool` already is. Callers that build their own
    Namespace without it are test_cores.py:236-238, test_gemini_agent.py:322-325 and builder.py:541-543.
  - `run_args` forwards it. `prepare_run` passes it to `open_game`, which adds it to the `play.mjs start` command.
  - `open_game` appends "Its opening banners are covered by T-x." to the game text, the way it appends the "still loading"
    line. `GAME_TEXT` itself is unchanged, because the `_dry_run` lines in claude_agent.py:367 and codex_agent.py:232 format it
    with only `what` and `port`.
  - `run` saves `"banner_task": getattr(a, "banner_task", None)` into state.json beside `game_arg`. `resume_run` passes
    `banner_task=r.get("banner_task")`, so a resumed run reopens its game covered.
- **tools/claude_agent.py** and **tools/codex_agent.py**: `run` saves `banner_task` beside `game_arg` (claude_agent.py:408,
  codex_agent.py:274). One line each.

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `knownInvariants` (goes) | play.mjs serve state | play.mjs:203, :293, :365, :366, :368 |
| `formatInvariant` / the opening tag | checks/lib/reads.mjs:253-254 | lib/play.mjs:194; play-invariants.test.mjs:32-38; same words in ui/InvariantPill.tsx:28 and tools/diag_report.mjs:36 (their own text, not read) |
| `checkInvariants` | lib/play.mjs:210 | play.mjs:293, :368; lib/play.mjs:243 |
| `failOnInvariant: false` | lib/play.mjs:128 | play.mjs:290 only (standing checks and edit_bench.mjs:1185 already fail at close) |
| `play.mjs start` calls | play.mjs | gemini_agent.py:360 (`open_game`); test_gemini_agent.py:284; builder.py:59-60 (text only) |
| `--game` / `a.game` | gemini_agent.py:1128 | gemini_agent.py:468, :777, :1030-1031, :1164-1170; claude_agent.py:367, :408; codex_agent.py:232, :274 |
| `game_arg` in state.json (resume) | each runner's `run` | gemini_agent.py:777, :1064 (`resume_run`); claude_agent.py:408; codex_agent.py:274 |
| Hand-built Namespaces for `run_args` / `prepare_run` | gemini_agent.py:1018, :443 | test_cores.py:236-238; test_gemini_agent.py:322-325; builder.py:541-543 |
| `GAME_TEXT`, `GAME_FAILED` | gemini_agent.py:278, :280 | gemini_agent.py:370, :474; claude_agent.py:367; codex_agent.py:232 |
| TASKS.md head pattern | tools/tasks.py:81 `HEAD` | the new `openTask` (a copy) |

## Deletes
- play.mjs: the `knownInvariants` field, the prefix `slice`, the `what === 'reload' ? []` exemption, and the `known invariant:` print.
- The header lines 20-22 as they read now.

## What the player will see
Nothing. This is agent tooling. An agent's game on a save with a banner fails to start until a task names the banner, and the
agent's report then names that task or asks for one. No player text, and no changelog item.

## Not asked for
- Should `start` wait for the opening sweep to finish before it returns, so that every opening banner is judged at start?
  Today some arrive after start on big saves. They are still judged by their tag, so this only moves the failure earlier.
- Should a covered banner print the covering task's title as well as its id, so that a mismatched id stands out?

## Edit time
No game edit changes. Each play.mjs call adds one filter over a handful of banner texts, and start reads TASKS.md once.

## Derived state
None. The game's state file keeps the one id it was started with.

## Production files
- `checks/play.mjs#start#client#serve#open` (and its header comment)
- `checks/lib/reads.mjs#uncoveredBanners`
- `checks/twpaths.mjs#openTask`
- `checks/play-invariants.test.mjs#*`
- `tools/gemini_agent.py#parse_agent_cli#run_args#prepare_run#open_game#run#resume_run`
- `tools/claude_agent.py#run`
- `tools/codex_agent.py#run`
- `tools/test_gemini_agent.py#*`

## Done command and tests
- `node --test trainworld/checks/play-invariants.test.mjs`. It must show:
  - `uncoveredBanners` passes both of `formatInvariant`'s outputs when no task is given;
  - with a task, it drops the "since opening" text and keeps the "found later" one;
  - `openTask`, with `TW_TEST_ROOT` pointing at a test TASKS.md, is true for a P1 head line and false for a P4 one and for an
    id that isn't there.
- `venv/Scripts/python.exe trainworld/tools/test_gemini_agent.py`: the `open_game` test shows `--banner-task T-1` in the start
  command when it is given and absent when it isn't, and `run_args` forwards it. The existing Namespace callers still pass
  without the attribute.
- One game run, with `play.mjs` against 8800's build (its default port; one save, no sweep). The fixture is the held save
  `artifacts/trainworld/held-saves/saves/trainsworld-helsinki-day-121.save` (her Tallinn; 86 drawn-gap places in the probe).
  - `start` with no flag: exit 1, with the banner line first.
  - `start --banner-task T-7183` (the open task for these places): ready, and `do '1'` answers ok.
  - `reload` of `trainsworld-helsinki-day-77.save` with no flag: ok:false, naming the banner. Then `stop`.
  - If the worker's shell ends started processes with each call, run only the first step and say so. The tests are the proof.
- Stop rule: if day-121 opens in the game with no banner, stop and report. That means the Node sweep in the probe disagrees with
  the worker's own.
- `node trainworld/checks/gates.mjs --change tooling`. Budget: tooling, one game run, no benchmarks.

## L2, filed as T-7182: the sweep on held saves
- **Measured** with the probe (`artifacts/trainworld/scratch/plan-T-7149/sweep-probe.mjs`, output `out-landing2.txt`), on 1 core.
  It runs the clock worker's code in Node, the way checks/t4153-net.mjs does: `stateSteps`, then `check_invariants_lines`,
  `i5Breaks` and `drawnJoinBreaks` on every line.
  - On the 8 landing saves: bundle 2.4 s, load 15.6 s, state 26.0 s, sweep 2.8 s, 47 s in all. In held-saves' 3 workers that
    is about 15-20 s of wall time (the longest save, boblovespi-489, takes 14.8 s).
- **Landing waits** on 12-19, from the finish logs: sim landings take 7-25 min (Rust tests 373-960 s), and app-only landings take
  36 s-2 min. 142 of 171 app and sim commits since 12-17 touched sim/src or app/src/map|workers.
- **As a landing step,** it would add about 3% to a sim landing's wait (15-20 of about 600 s) and 15-40% to an app-only one
  (15-20 of 40-120 s). It would refuse every triggered landing until the 222 places on master have an owner and are pinned, and
  "adds" needs a pinned set of places for each save (held-saves' pin flow).
- **What I'd build instead:** move the sweep out of `clockInvariants.ts` `sweepSome` and `checkDrawn` into one function, which
  both the worker and a Node runner call.
  - The runner loads saves the way t4153-net.mjs does. It runs hidden after each 8800 build that changed sim/src/track,
    app/src/map or app/src/workers (load-invariants.mjs `due` is the pattern).
  - It covers the landing held saves plus her saves from docs/test-scenes.md "Her saves" (North America, Leeds, Seoul, Tashkent).
  - It sends places that are new since its last run to the orchestrator's inbox, with the commit range. That adds 0 s to a
    landing.
  - The probe also showed that the runner must exit explicitly. A worker timer calls `has_riders` on a freed model.
  - {after: T-7149, T-7183}. About 200 lines, 45-60 min, Astra.

## Estimate and builder
- Similar Astra tooling landings: T-7083 (+115 -37, 7.2 min), T-7081 (+223 -89, 9.5 min), T-7085 (+168 -69, 20.2 min)
  (agent-tokens.jsonl, landings.jsonl).
- This plan is about 100 lines with its tests: **15-25 min**, Astra (codex_agent.py). Launch it without `--game`, because the
  run tests `start` itself.

VERDICT: simplest, for the play.mjs half; the held-save half is better as a run after each 8800 build than as a landing step (L2)
