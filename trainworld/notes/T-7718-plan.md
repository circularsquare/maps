# T-7718 — Slow train waits aside at a four-track stop

**Recommendation: reproduce first. The player's pictures appear to show the case Anita put on hold in T-7193.** I found no evidence yet of a separate routing fault.

Read against master `00ac71001`. No files changed or simulation tests run.

## Simplest model and invariant

**Each train follows its stored route. A slower train waits to be passed only where the two routes actually use different tracks.**

The existing router chooses the tracks. The timetable reads that choice. Nothing simpler can distinguish a usable passing opportunity from two trains sharing a track.

Keep this model. No separate designation of main and passing tracks, speed classification, corrective reroute or new timetable rule.

## What the report establishes

- `trainworld/TASKS.md:249-252` asks for a reproduction of report 1798127386. The task does not establish whether the express stops.
- `trainworld/notes/player-bugs-2026-12-24.md:73,170` records two descriptions. The player describes reversed track use. The later inspection finds both lines on the outside tracks.
- `artifacts/trainworld/feedback/1798127386-f0c4d3c5-3.webp` shows Shizuoka with Kodama and Hikari beside tracks 1 and 4, neither beside 2 or 3.
- That distinction matters. `trainworld/sim/src/track/wasm/platpic.rs:459-508` lists stopping lines and alternative terminal stands. `trainworld/sim/src/track/service.rs:149-160` explicitly excludes passed stops. `trainworld/app/src/ui/inspector/PlatformPicture.tsx:317-318,341-343` displays those line names.
- The first picture, `artifacts/trainworld/feedback/1798127386-f0c4d3c5-1.webp`, also lists both lines on track 3 in the track inspector. The pictures alone cannot establish their complete routes, edit history, platform selections or actual waits. I found no matching save.

## Difference from T-7193

T-7193 explicitly covers two lines **both stopping** at a passing station. Anita put it on hold pending further reports after T-7185 (`trainworld/TASKS.md:246-248`). T-7185 landed (`trainworld/ARCHIVE.md:1255`).

T-7718 has independent work only if a stopping local and a **nonstop** express fail to separate, or an existing rule fails during construction. The screenshot strongly suggests the shared-stop case. It does not establish a new case.

The distinction was already identified in `trainworld/notes/T-7119-plan.md:81-85` and `trainworld/notes/passing-tracks-sweep-2026-12-19.md:35-36,65-68`.

## Track rules

**R117**, `trainworld/docs/track-rules.md:140`, decides the assignment when passing tracks enter service.

> When passing tracks are built, lines stopping there with no platform picked move onto them, except the fastest of several.

**R21**, `trainworld/docs/track-rules.md:108`, decides ordinary routing.

> One router finds each line's quickest full round trip in seconds (running, dwells, turnarounds and listed prices), stored once.

The Auto preference and protection of player choices are at `trainworld/docs/track-rules.md:14-17`. R117 describes construction. It does not require reassigning existing lines whenever another line is drawn.

**Rows added 0, removed 0, rewritten 0.** No old/new wording change. No new refusal or rollback.

## Owners and readers

Paths below start at `trainworld/sim/src/track/`. No ownership moves in this landing.

| Owner | Readers and responsibility |
|---|---|
| `passing.rs:138-219` `outer_plat_ops` | `world/reroute.rs:269`, `wasm/saves.rs:130`, `overtake/tests.rs:1002`. Construction and existing save conversion share the same assignment. |
| `platgoal.rs:187` `through_places` | `passing.rs:172`, `platgoal.rs:233`, `overtake/tests.rs:997`. Actual through routes inform platform choice. |
| `net/cycle.rs:617,968` | The router prices bent moves. `net/steps.rs:56` supplies the compiled move information from `compile.rs:1418`. |
| `overtake.rs:131-150,234` `plan` | The timetable uses the actual separation and reunion of the routes. Same-track arrivals cannot pass there. |

`passing.rs:184-190` already ranks nonstop trains ahead of stopping trains and avoids moving a local onto the fastest train's occupied outer platform. `passing.rs:202-216` changes Auto stops only and checks that the route works. Do not duplicate either decision.

## Reproduction and stop rule

1. Extend `t7119_express_keeps_the_through_track` in `trainworld/sim/src/track/wasm/passloop_tests.rs:701-798`. Copy its existing double–quad–double island station fixture and player construction calls.
2. Keep its existing assertions. Add the express-first ordering on the hand-built quad. Check both runs using the actual service segments. The nonstop express takes the straight route, the local stands on the separate outer track and waits when caught. Keep the existing before/after construction and running-side coverage.
3. For comparison, read `trainworld/sim/src/track/overtake/tests.rs:17-64,788-802`. Its Shinkansen fixture has both trains stopping at D. Its assertion proves separation only. Do not change that expectation or implement T-7193.
4. If the new case fails, record the stored stop places, pins, actual paths and holds before assigning cause. Distinguish the router's choice from a later platform move. Stop for a focused fix plan against that failure.
5. **If it doesn't reproduce in 2 runs, stop and report the shape you need.** Request the Shizuoka save or construction sequence and whether Hikari stops there. If both stop, return the evidence to T-7193 for Anita's decision. Do not declare T-7718 fixed.

## Deletes

None. No system replaced, compatibility path added or save conversion needed. Remove any temporary diagnostic output before reporting.

## What the player will see

No game change in this investigation. The intended existing behaviour is that a local waits on the side track when a nonstop express catches it and the express passes on the main track.

## Edit time and derived state

Test-only work. No scans, cache changes, preview work, save work or derived state. Stops and waypoints retain their existing choices. The cloud-held `wasm/lines.rs`, `runs.rs` and `wasm/platforms.rs` stay untouched.

## Production files

- `trainworld/sim/src/track/wasm/passloop_tests.rs#t7119_express_keeps_the_through_track` — extend existing R21 test only, retain it if it establishes useful new coverage.

## Done command and budget

`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7119_express_keeps_the_through_track`

Run the filtered Rust test on master and with the additional case. Record both results. No new test count, game run, benchmark, WASM build or figure comparison. No production fix landing without a demonstrated failure.

The command form is documented at `trainworld/tools/agent_cargo.py:18-22`. I could not verify the worker allowlist because its temporary-directory lookup failed in the read-only environment (`trainworld/tools/gemini_agent.py:136`). Master's test result is unverified.

**Builder:** Gemini Neon. **Estimate:** 35–50 minutes for one investigation, based on the narrower scope than T-7658, approximately 56 minutes from launch to landing (`trainworld/notes/launches.jsonl:2289`, `trainworld/notes/landings.jsonl:1660`).

VERDICT: simplest
