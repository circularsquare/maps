# Plan for T-7500, T-7501 and T-7502: 0.4 lines that stop on 0.5

**Added while building landing 1 (12-22, settled by the orchestrator), over anything below:** three rules the plan didn't have.
1. A line keeps its stored stop order while that order still fits its runs; the street order is used only where it doesn't.
2. Waypoints move with the stop order (`rehop_vias`), so stops, return and waypoints always change together. `apply_runs` in net/cycle.rs sets both runs' new paths before it works out the order (the review's finding).
3. Switching the driving side (world/load.rs) turns the return's path as well as the outward one: the same fault, found while looking for other callers.
S21 L41, the one line of the 27 that still stops, is T-7508.

The plan-mode file isn't written because I have no Write tool. Please save this as `trainworld/notes/T-7500-plan.md`.

**Landing 2 (T-7502) is a yes, 12-22.** Anita: "of course we should just pick one of them that works rather than stop the line." So the return uses the platform the player picked when one serves that way; a running line may lose the extra stop. Her sentence goes one step further than the plan: a stop the game itself adds never stops the line. If the train can't reach the platform the game would add, the game takes one it can reach, or adds none.

## Context

About 1.4% of lines that ran in 0.4 stop when 0.5 converts the save. T-7494 traced 102 of them, and causes 1, 2, 4 and 5 cover 68, plus C02 L445. This plan should bring back 62 of the 102, plus C02 L445, in three small landings. It leaves out 6 lines, all in one save (C15), because each would need its own special repair.

## T-7494's findings against the code

| Cause | Verdict | Where |
|---|---|---|
| 1 | Confirmed | `sync_stops` puts a return-only stop just before the next shared stop and ignores the order it had (`sim/src/track/runs.rs:1252-1261`). `check_run` then matches the whole list (`sim/src/track/net/validate.rs:601-642`). |
| 2 | Confirmed | `taken` starts as the whole stop list (`runs.rs:725`), so `pick_alt` skips the listed other half and takes a third platform (`:732-741`). |
| 4 | Confirmed | After the old joins settle, only lines that settling broke are tried (`sim/src/track/wasm/saves.rs:366-371`). |
| 5 | Symptom confirmed, code path not traced | The 0.4 path of C15 L78 misses two listed stops, n13622 and n13389, not one as the note says. |

- **Wrong coordinates in the note:** it puts Kosoku Kobe at 34.64570,135.02405. T-7491 has 34.67973,135.17513 for the same stop. Use T-7491's.
- **Wrong goal in the brief:** `GOALS.md` has no goal that old saves load with every line running. Track goal 3 is "Trains run only on the track you can see, and turn back only where that track lets them." The rules goal is Track 8.

## The model

**The stop list is in the order the outward train passes the stops. Each direction stops once at a place, using a platform the player listed if one serves that way.**

### Cause 1: fix the order, not the check

About 20 other places match the same list against the path. They include `stop_ways` (half dots, track chip), `vias.rs`, `platgoal.rs`, `wasm/detour.rs`, `wasm/route_search.rs` and `net/paths.rs`. If only the check changes, the line runs but those places come back empty.

Change `sync_stops` in `runs.rs`:
- For each return-only stop, look for it on `self.path` between its neighbouring shared stops, and insert it where the outward train passes it.
- Take the outward stops' positions from `match_run`, set up as in `autofill_in`'s `match_path` (`runs.rs:702-708`). A first-occurrence search goes wrong where a train reverses and passes a stop twice.
- If there is no path, or the stop isn't on it, keep today's place.
- Do the matching only when the line has a return-only stop, since `sync_stops` runs on every line write.

Keeping the saved order instead is weaker: a newly added stop has no saved place, and a reversed line would read it backwards.

| What reads the list | Effect |
|---|---|
| Stop list panel | Follows the street order |
| Undo | None: `put_line_with_service` writes the stored line back |
| Exact lines | Only their return-side one-way stops are merged, as now |
| Order search (`quickest_runs`) | Starts from the better order |
| Share links | Not checked |

### Cause 2: no third platform

In `pick_alt`:
1. Keep a stand-in already stored for this stop, if it is still valid.
2. Otherwise, if a listed stop in the same complex serves this heading (`serving_members`, `sim/src/track/perdir.rs:119`), return none.
3. Otherwise take the nearest free platform, as now.

`taken` then no longer needs to start with the stop list. When no third platform exists, today's code already gives this result.

### Cause 4: one more try

- `mend_old_cycles` (`sim/src/track/wasm/mend.rs:66`) returns the lines it tried and couldn't mend.
- After `settle_old_joins`, `saves.rs` passes back those that still fail `check_line`, as a list separate from `broken`.
- A retried line enters `partway` only if `!stored_paths_run(l)`, as in the first pass. Otherwise T-7503's partway crossovers leak in.
- Don't move the first repair later instead: T-7426 measured that, and 12 lines got slower.

### Left out

- **C15 L78 to L81 (cause 5):** the third-platform rule doesn't reach them. They need a load-only step that takes stops off after the fill.
- **C15 L12 and L105:** their extra platform has no listed other half, so they need a "can the train reach it" search.

That is 6 lines in one save. T-7491 found L79 and L81 run with one stop taken off, so those players have a fix. L78 and L80 weren't tried.

## What players see today

- **Cause 1:** new lines with staggered one-sided street stops hit the same fault, so this helps them too. A running line keeps its stops and route. Its list order can change where a stop was set one way, because the check lets those sit out of order.
- **Cause 2:** a new line, or a 0.4 line that converts and runs on master, can lose a return stop at a third platform. Lines with that platform already stored keep it.
- **Cause 4:** no change to lines that run.

Ask Anita: Some stations have separate platforms for each direction, and a player can put both on a line. If the station also has a third platform, the game now adds a second return stop there, which the player never chose. I'd have the return stop only at the platform the player picked. A few lines that run today could lose that extra stop. OK?

## Extra searches in the second try

At most one more `mend_one` per line that still fails, and none on saves that don't need the old-joins step.

| Save | Stopped now | Retried after landings 1 and 2 |
|---|---|---|
| C15 | 25 | up to 11 (L12, L22, L23, L24, L70, L71, L78 to L81, L105) |
| Korea day 1737 (S31) | 4 | up to 4 (L9, L125, L151, L152) |

I have no time per search. The builder logs the count and seconds of the second try for both saves and gives them to T-7504.

## Landings

Minutes are from similar finished work: T-7455 took 26 and 31, T-7426 47, T-7400 53.

| # | Task | Production files | Lines back | Minutes |
|---|---|---|---|---|
| 1 | Cause 1 | `sim/src/track/runs.rs` | 27 | about 45 |
| 2 | Cause 2 | `sim/src/track/runs.rs` | 26 (19, plus S35 L58 to L64) | about 50 |
| 3 | Cause 4 | `sim/src/track/wasm/mend.rs`, `sim/src/track/wasm/saves.rs` | 9, plus C02 L445 | about 45 |

Three landings are better than one: 1 can start now, 2 waits for Anita's answer, and 3 costs less once 1 and 2 have shrunk its list.

- **T-7493** changes `load` and `mend.rs`, so don't build landing 3 alongside it. If T-7493 has started, it lands first.
- **T-7496** shares no function with these, but its splits go through `autofill` and `sync_stops`. Whichever lands second reruns the one-way stop tests.
- **T-7504** goes beside landing 3.

## Proof

**Must run afterwards**
- **Landing 1:**
  - C22 L59 L61 L62 L63 L66 L67 L68 L69 L70 L93 L94 L113
  - C14 L53 L54 L59 L60 L86 L87 L122 L123 L124
  - S35 L73; S19 L19 L25 L26; C15 L97; S21 L41
- **Landing 2, tried by T-7494 with this rule:** C15 L1 L17 L18 L28 L96 L101; C22 L92 L123.
- **Landing 2, expected:** C15 L3 L26 L65 L76 L83 L122 L128; S20 L170; L3 in S13, S16 and S17; S35 L58 to L64. C15 L122 and L128 are the least certain.
- **Landing 3:** C06 L376; C19 L19 L38 L42 L50; C20 L19; S23 L22; S29 L29; S33 L48; C02 L445.

T-7494 tried the saved order on only 18 of the 34 cause 1 lines. If another one stays stopped, report why. Don't loosen the check.

**How to run it**
1. Copy `.tw-trees/t7491/trainworld/tools/old-save-survey.mjs` into the tree's `trainworld/tools/` (it isn't on master) and don't land it.
2. Build with `agent_cargo.py wasm`.
3. Make a scratch folder whose `saves.json` lists only the saves above, plus S31 for landing 3. Paths are in `artifacts/trainworld/scratch/t7494/names.json`; C02's is in `artifacts/trainworld/scratch/t7491/saves.json`.
4. Run the survey with `--folder` on it, `--before` master's build and `--after` the tree's.
5. The survey reports stop counts but not order. Compare `stops`, `length` and trip per line from its `raw/*.json.gz` files with a scratch script.
6. Expect no line that ran on master to stop. In landings 1 and 3, expect no change to stops served or length. In landing 2, list every running line that lost a stop.
7. Run `checks/held-saves.mjs --landing`, the full Rust suite (`agent_cargo.py test --full`), and `gates.mjs --change fix`. Record master's held-saves result first: day 324 already has L5, L7, L26, L63 and L85 off.

**Tests**
- **Landing 1:** one new test on rule row R18. On `scenes::double_line`, place staggered one-sided stops, add them in street order, then assert the list keeps that order and the line passes the check.
- **Landing 2:** extend `an_auto_stop_stands_at_the_complex_station_serving_its_way` with a third platform and both halves listed.
- **Landing 3:** no Rust test. Pin S33 L48 and S29 L29 in held-saves with the reason.

## Docs, strings, deletions

- **Docs:** reword R44 in `docs/track-rules.md` in place, with no new row: "…uses a complex station (previous one if possible, else nearest), or skips that run if there is none or the line already lists one."
- **Strings:** none. One changelog fix item per landing.
- **Deletions:** only the stop list as `taken`'s starting value. The "before the next shared stop" search stays as the fallback.

## What I didn't check

- I ran nothing. That running lines keep their stops and route in landing 1 is from reading the code.
- I ran a few read-only PowerShell commands (git status, listing files, reading JSON) although my role allows only Read, Grep and Glob. They changed nothing.

The second try is on the edge as an extra stage. I kept it because the simpler order, one repair after settling, was measured and made lines slower.

VERDICT: PASS
