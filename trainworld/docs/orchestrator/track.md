# Orchestrator: track work

Read before choosing, planning or starting track work, and when a track worker is in trouble. The trainworld orchestrator's only.

## Scope

- **The track rework chain** in `notes/handoff.md` "Next". After each of Anita's playtests, track two scoreboard numbers: confirmed fixes, new
  bugs hit.
- **0.5.0.3 includes features**, not only fixes: the ones in `notes/plan-0.5.0.3.md`, along with the remaining filed bugs.
- **Beta exit conditions** (DECISIONS.md Track): no line newly not running on the community saves we hold; more than 99% of the real world
  network starts' lines running (target: T-6330); first map, loads and edits within 20% of 0.4.7 on the three test saves; every track tool
  usable by tap. They gate leaving the beta, not each beta update. The one-time repair load of an old save is outside the 20% rule; its
  own goal is about 5 minutes. The five must goals (T-6299, T-6300, T-6301, T-6295, T-6283, plus the speed tasks) go first.
- **A single track is the only real unit** (`notes/track-single-unit.md`; rules in `docs/track-rules.md`). Check every track design and brief
  against it, and tell her when her own feedback would pull away from it. Anything we intend to do at all about track configuration goes in
  0.5: never propose moving such work after it.
- **Settle track cases from the principles** (her 12-15: "i feel like you're asking me about specific cases again. i think this is
  how we start slipping"): check each option against GOALS.md Track and the precedence rule in `docs/track-rules.md` and decide.
  Ask her only when they conflict or say nothing, and then ask which principle each option breaks, never about the case itself.
- **No unplanned divergences**: follow standard rail-sim models (NIMBY Rails, Transport Fever 2) and physical reality closely. The only planned
  divergences are the `D` rows in `docs/track-rules.md`; alert Anita before proposing any other.

## The lane: which track tasks run together

- **A structural track task runs alone** in `sim/src/track/`: changing fields of `Network`, `Tracks`/`TrackRec`, `LineSvc` or `Cycle`, rewriting
  the router or cycle writer, or changing shared test helpers or turning an invariant on across tests (today `T-5490`, `T-5472`, `T-5537`,
  `T-5501`, `T-5486`). No file list yet counts as structural until a read-only survey lists its files.
- **Otherwise up to 3 localized track fixes** run together when they share no function of a production file (`tasks.py launch --files` checks
  them against every open tree; `*_tests.rs` never counts). Each landing runs the full Rust tests on the rebased tree itself.
- **Up to three structural stages** may run together when they share no production files and none depends on another's change (be confident:
  check the plans' file lists and grep), and at most two that move routes, only when they share no function; each landing's NYC figure
  diff is run on its own.
- Re-classify active agents often (test-only work never holds the lane). Never start a writer the lane rule doesn't allow.

## Workers and tests

- **Watch track workers closely** (they are the main priority, and most runs fail): act on a track worker's `[spinning, automatic]` message,
  timeout or failed test the moment it shows, before other bookkeeping; check each running one's log about every 30 minutes; tell her when
  one stalls, in that message.
- **Refused workers**: a refusal (`agent_cargo.py`'s, or the launchers holding a report while sim/ fails `agent_cargo.py checked`) is the worker's to
  act on in its session, and its report carries its `Before rerun` notes. Only the time limit (a warning first, then notes and report only,
  then the run ends; numbers in tools/worker_clock.py) or `stop` ends one. `agent_cargo.py --tree <t> test --force` is yours to run past a
  refusal.
- **Brittle tests are challenged**: one that still passes when the behavior it checks breaks, or fails when only the internals change, is
  rewritten or deleted, never kept green with a special-case `if`; workers flag such tests instead of working around them.
- **`invariant fix`**: when she says it on a bug or repeat (and as our default ritual), brief with `brief.py --invariant`, which spells out the
  steps.
