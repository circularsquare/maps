# T-7432 plan: stops at a question for Anita

**Dropped 12-22 by Anita; nothing here is to be built. See DECISIONS.md.**

**Approved by Anita, 12-22: "ok lets build". These lines win over the text below (orchestrator)**
- R33's new wording, exactly: "A touched line is routed again, and Auto stops at a new platform choose again; a new station or platform lays needed crossovers, which a built line uses once constructed." No other rule row changes.
- When: at the edit that makes a platform built (Construct, or a platform placed already built), for running lines with an Auto stop at that station. Not when only the track is built, not at load, not for lines that only pass through. Platforms the player picked and track directions stay.
- T-7404 has landed (21eebf061) with `built_up` in world/impact.rs. Re-read `op_info`, `affected_lines` and `rederive_ops` on master first. These lines get a `Why` of their own; the 1 s test gets no second condition.
- New cases go inside existing tests R33 already names where they fit, since it has five; otherwise replace one it covers.
- Left out: the loose track between two passing loops (T-7434), platforms added by themselves beside new track, and old saves at load.

**Don't start the build yet.** The rules as written say the line stays on its old track, so changing that is her call. Read-only: nothing was built or run, and points marked (check) come from reading alone. I have no Write tool here, so this plan exists only in this reply. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`.

Ask Anita: A player has a running line on one track, adds a second track beside it, gives the stations platforms on it, and constructs everything. Today the trains keep using the old track in both directions until the player removes and re-adds a stop. Should the game do that step for them: when a new platform is built, stops the player never set choose their platform again? I'd say yes. Tracks keep their directions, and platforms the player picked stay.

## Context
- **Reported:** Edison on Discord, Pearl River save, beta 0.5 (notes/discord-triage-2026-12-22.md item 5). Another player said unticking and re-ticking a station fixes it.
- **Wanted:** both tracks in use without that step.

## What is right in the finding
| Claim | Verdict |
|---|---|
| The old track stays two-way | **Right.** `widening_recs` stores the single's current direction (tracks.rs:500), and Construct doesn't change it. |
| The 1 s rule rejects the move | **Only at the add.** Construct leaves the track count the same, so the piece is neither `widened` nor `laid` (world/impact.rs:156, :159). The line is never asked. |
| Constructing the track should move the line | **Not enough.** The new track has no platforms (`t4628...`, wasm/addtrack_tests.rs:380; wiki/tracks.md:15), so trains that stop there can't use it. |

**Step by step**
1. **Add:** the old track is stored as two-way. The new one is blueprint, with its side's usual direction. The route is unchanged.
2. **Construct:** `all_built` only marks the new track built (wasm/links.rs:415). The route is unchanged.
3. **Platforms added on the new track:** each Auto stop still leans 0.05 s to the platform it had (net/cycle.rs:507, :956), so a tie stays put.
4. **Stop re-ticked:** it has no platform yet, so the 1.5 s lean applies (net/cycle.rs:508, :952) toward the least used, then running-side platform (`aimed_platform`, platgoal.rs:181). That is the new track. This is the likely reason the workaround works (check).

**Where today's behaviour came from:** until 12-16 the old track became one-way at Construct. T-6718 removed that in a mid-build orchestrator call (notes/T-6718-plan.md, 14:41), which stretched her words about joins ("adding a track should change no other track's joins") to directions. She never ruled on directions here.

## What the rules say: the line stays
- **Precedence 2:** "Existing things staying put: placed rails, crossovers, other lines' routes."
- **Opening:** "Ties keep what the line had: an Auto stop leans 0.05 s to where it was."
- **R55:** "...a single follows the two ends of the track it is part of, past any branch; 2+ tracks keep their laid direction."
- **R12:** "...no track's direction changes to let a train turn."
- **R90:** "Adding a track takes its neighbour's drawn shape and spacing, and its ends take the way of the tracks they join." Only the new track is named.
- **R33:** "A touched line is routed again; a new station or platform lays the crossovers lines then need, but a built line keeps its route until they are constructed." This is the nearest to a yes: a new platform touches the line.
- **Goal Track 2:** "Laying or deleting a track only affects that track."

## Recommendation: a new platform places Auto stops afresh
**Invariant: when a platform is built at a station, Auto stops there choose as if just added. Set stops and track directions don't change.**

**R33, old:** as quoted above.
**R33, new (29 words):** "A touched line is routed again, Auto stops at a new platform placed afresh; a new station or platform lays needed crossovers, which a built line uses once constructed."

- **Rows:** 0 added, 0 removed, 1 reworded.
- **Goals:** none becomes less true. Track 6 holds, because picked platforms stay.
- **Differs from the task:** the move comes when the platform is built, not the track. If both are built together, it is one moment.

**The other choice: the old track becomes one-way** when an unset single gains a track. R55 would read (30 words): "Track direction is player-set and kept, or automatic: a single follows its ends past any branch, and becomes half a double when given a second track; 2+ tracks keep theirs."
- It also moves lines that only pass through.
- It makes **Track 2** less true.
- It can cut off running lines, because it needs all of these:
  - the new track joined at both ends
  - a platform on it at every stop
  - a way to turn at the line's ends. When the old track was one-way, re-laying a line needed new turnback crossovers (notes/T-6718.md, "Before rerun 3").

**Nothing simpler works:**
- Asking the line again at Construct ends in the same tie.
- Dropping the 0.05 s lean would let unrelated edits move lines.

## Cases under the recommendation
| Case | Result |
|---|---|
| Line uses the single both ways | The direction the new track runs moves over; the other stays. |
| A second line only passes through | It keeps its route, and still shares the old track. |
| Only a middle stretch doubled | It moves if the new track is joined at both ends. |
| Platform on one track only | Nothing moves. |
| Direction the player set | Kept. |
| Three or more tracks | Same rule; `aimed_platform` already ranks them. |
| Left-hand running | Same rule, mirrored by `default_way` and `running_rank`. |
| Line ends on the doubled stretch | It needs a crossover to swap tracks. Without one it stays (check). |

**Known gap, probably common:** stations on single track often sit on passing loops. A track added between two loops stays loose at both ends, because the loop's tracks are already joined (`store_joins`, net/conns.rs:931; `t6491_an_added_track_never_merges`). Neither choice fixes that. It needs its own task and her word, since it changes "an added track never merges".

## What the player will see
- **Before:** after adding track and platforms, trains still run both ways on the old track until a stop is re-ticked.
- **After:** constructing the platform on the new track moves one direction onto it, where trains can reach it. Platforms the player picked don't change.
- **Text:** no new strings. One changelog item (track, `--fix`).

## Not asked for
- Should a track added beside a station get a platform automatically? Today the player adds it.
- Should lines that already have this problem in old saves move on load? I'd leave them.

## If she says yes: outline for one landing
Re-read this against master once T-7404 lands.
- **world/impact.rs:** `op_info` also lists stations that gain a built platform. `affected_lines` asks the lines with an Auto stop there. `rederive_ops` routes them with those platforms blank.
- **To settle first:** T-7404 compares plain seconds for `Bridged` lines, so the 1.5 s lean would not count and the tie would stay. These lines need their own reason (`Why`), not a second condition on the 1 s test.
- **Docs:** R33, docs/track-and-service.md (Add a track) and wiki/tracks.md.

**Readers (from searches on master)**

| Thing | Owner | Readers |
|---|---|---|
| `aimed_platform` | platgoal.rs:181 | net/cycle.rs:952 |
| `UNAIMED_S` | net/cycle.rs:508 | net/cycle.rs:516, :952 |
| `AUTO_MOVE_TIE_S` | net/cycle.rs:507 | net/cycle.rs:516, :954, :956 |
| `Why::Bridged` | world/impact.rs | world/impact.rs:330, :358, :370, :406, :430 |

The `Why::Bridged` row comes partly from notes/T-7337-plan.md. Search again after T-7404.

## Deletes
None. No old path would stay beside the new one, and the save format doesn't change.

## Edit time and derived state
- **Edit time:** extra route searches only for lines with an Auto stop at a station that gains a platform. No whole-world scan inside a loop, and no whole-save work.
- **Derived state:** none.

## Tests (after a yes)
Start from `anchor_on_built_single` (wasm/addtrack_tests.rs:343), in both running sides, with the line turning beyond the doubled stretch.
1. Track and second platform constructed: the two directions use different tracks. This should fail on master (check).
2. Same scene with a picked platform: nothing moves.
3. Track only: nothing moves. `t4520...`, `t4628...` and `t6612...` keep their expected results.
4. A line that only passes through keeps its route.

**Stop and report if** test 1's scene doesn't reproduce in 2 runs, or any other expected result would change.

**Done commands**
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
- `node trainworld/checks/held-saves.mjs --landing`
- `node trainworld/checks/edit-work.mjs <tree>`
- `node trainworld/checks/gates.mjs --change fix`

**Budget row:** "Trip figures, sim". **Held saves:** none should move, since nothing changes on load.

## Production files (provisional)
- `trainworld/sim/src/track/world/impact.rs#op_info#affected_lines#rederive_ops`
- `trainworld/sim/src/track/wasm/addtrack_tests.rs` (new test functions)
- `trainworld/docs/track-rules.md`
- `trainworld/docs/track-and-service.md`
- `trainworld/wiki/tracks.md`

## Order with open tasks
- **T-7404 (with T-7337) first.** It rewrites the same comparison and adds `built_up`, the list of pieces that gain built track.
- **T-7429:** never beside it; both edit world/impact.rs.
- **T-7426 and T-7229:** no shared functions.

## Estimate
**About 80 min, Opus,** after her answer. Similar: T-6604 (+103/-54) took 82 min. The passing-loop gap is a separate landing.

VERDICT: FAIL - not ready to build: the rules say the line stays, so it waits for Anita's answer. The recommended rule is the simplest I found that keeps every goal.
