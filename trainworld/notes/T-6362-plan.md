# T-6362 plan: a station sits over any mix of built and planned track

**Mid-build call (orchestrator 13, 12-14):** a station on a passing loop is priced the same in the quote and in the charge while its loop's track is unbuilt: as a one-track station (`station_base_built` in net/store.rs). It fixes finding 1 of the code review (claude-reviews/t6362-code.md), where Construct all charged more than it showed. It is part of this plan.

Design and plan for landing 1, written 2026-12-14 against master 1af61c2ef. Paths are under `trainworld/sim/src/track/` unless they
start with `app/` or `docs/`. Read from the code only: nothing was built or run. Gemini Neon, about 65 minutes, after T-6472.

Her 12-12: "we should be able to divorce the station from the track, and have a station blueprint sit above any pattern of track under it."

## Model and invariant
**A station and each piece of track under it keep their own built state and their own on/off switch. No edit to one writes the other's, and
no check compares them.**

Nothing new is stored. The station's `built` and `off`, the piece's `built` and `off`, and each track's `planned` are already separate
facts. What ties them together is one comparison in `continues_across` (net/stations.rs), which refuses a platform over a joint where the two sides differ. T-6349
then needed `platform_closure`, `platform_group` and `held_off` so that no edit could reach such a joint half built. Drop the comparison and all three go.

**Why it is safe.** Prices and drawing already work piece by piece: a spread's built value counts only built tracks (`pushes_price`), a built
station on a blueprint piece is allowed today (the station panel's Construct makes one), and a blueprint piece beside a built
spread station is tested (wasm/spread_tests.rs, "station built, far piece in the blueprint").
**Why nothing simpler.** Keeping the comparison and loosening it for some stations was T-6349's first build: three special cases and a half-built state.

## What the words mean
- **Station built:** its platforms are paid for and drawn solid. It says nothing about the track. **Planned:** its platforms are free and undoable.
- **Track built or planned:** as today, piece by piece, and track by track on a built piece.
- **Switched off:** Construct all and its price leave out that thing alone. Only planned things have a switch.
- **A line runs** when the track on its route, its stations and its platforms are built (R56, unchanged).

## What each act does
| Act | Station | Track under it |
|---|---|---|
| Construct all | built if switched on | each piece built if switched on |
| Construct on a station | built, on or off | untouched |
| Construct on a piece | untouched | that piece only, on or off |
| Construct on a line | the line's stations, on or off | its route, plus the pieces under the platforms it stops at |
| Disable, Enable | the stations picked | the pieces picked |
| Place a station | planned, switched on, whatever is under it | untouched |
| Add a platform to a station | one station, so it has that station's state | untouched |
| Lengthen a planned station | free, undoable | untouched |
| Lengthen a built station | paid at once, final, as today | untouched, so it may reach over planned track |
| Undo | puts back what that edit changed. Construct is final, as today | same |
| Delete a station | goes; a built one asks first, no refund | stays |
| Delete tool on track | stays | the track under the platform stays with it, built or planned (as today) |
| Remove selected track (R88) | loses the platforms on that track; asks first if any is built | goes |

**Who pays for what**
- The station's Construct pays its level, length and platform tracks. The piece's Construct pays its track and road crossings.
- A track the platforms push aside is paid by whichever of the two is built second, on that piece only.
- Enable, disable, undo and delete never charge or refund.

## Changes
1. **net/stations.rs `continues_across`**: the piece comparison and the per-track `planned` comparison go.
2. **net.rs `Meets`**: `Built` goes, with its text (**app/src/game/issues.ts** `MEETS`, `issues.platformBuilt` in en.json, context.json and the language files).
3. **wasm/links.rs**
   - `line_parts`: a rail line also names the pieces under its stops' platforms (`platform_cover` of each stop, both runs). The build price, the
     train price and `construct_line` already share it, so quote and charge agree. One level only: another station on those pieces pulls in nothing.
   - **wasm/lines.rs `line_plan_info`** keeps its own copy of that list. It reads `line_parts` instead.
   - `construct_ops_with_plan`: builds exactly the edges it is given. Its `all` argument only says whether every move group goes.
   - `construct_all_ops`: `blueprint_edges()` and `blueprint_stations()` as they are.
   - `set_blueprint_off`: `switch_ops` on the planned members of the pick, built ones skipped.
4. **wasm/money.rs `blueprint_cost_items`**: reads the network directly; the trial of `held_off_ops` goes.
5. **wasm/stations.rs `station_ops_with`**: the `off` read from the track goes. A station joined keeps its own switch through `joining` and `join_op`.
6. **passing.rs `passing_ops`**: `built_planned` asks whether every cut piece is built. With a mix it must ask the station's home piece, or Add
   passing tracks moves stopping lines onto a track that is still planned.
7. **Docs.** track-rules.md: R41 "...into one piece of the same kind, whether each is built or planned." R78 "Constructing a line also constructs the
   track under the platforms it stops at; constructing a piece builds that piece alone." R79 "A station and the track under it are built, and switched on or
   off, separately." R81 "Construct all builds what is switched on, while Construct builds the selected line, station or piece either way."
   track-and-service.md: "Disabled blueprint" and the joint paragraph in 6.1. DECISIONS.md Stations: one entry replacing the 12-12 bundled switch, with the lie below.

## Deletes
- net/stations.rs: `platform_closure`, `platform_group`, `held_off`, `platform_pieces`; both comparisons in `continues_across`.
- wasm/links.rs: `HeldOff`, `held_off_ops`, the held filters in `construct_all_ops`, the two `d.off |=` lines in `construct_ops_with_plan`.
- wasm/money.rs: the held trial. wasm/stations.rs: the `off` walk. `Meets::Built` and `issues.platformBuilt` in every language.
- `platform_reaches_joint` too: its only other caller is the `off` walk.

## Readers (from a search)
```
Meets::Built            net/stations.rs:1666 1676 (owner)  test wasm/tests/platform_tests.rs:246
platform_closure        net/stations.rs:1461  wasm/links.rs:298
platform_group          net/stations.rs:1469  wasm/links.rs:468
held_off                wasm/links.rs:439
HeldOff, held_off_ops   wasm/links.rs:8 277 294 434 438 441  wasm/money.rs:505
construct_all_ops       wasm/links.rs:434  wasm/money.rs:518
platform_pieces         net/stations.rs:1440        platform_reaches_joint  net/stations.rs:1418  wasm/stations.rs:662
anchor_continues_across net/stations.rs:1096 1265 1618 1626     platform_continues_across  wasm/snapshot.rs:411 412 (the page's joints)
platform_walk_from      net/stations.rs:51 1154 1316 1344 1408 1493 1518  wasm/draw.rs:1152  wasm/polylines.rs:520 704
                        wasm/stations.rs:666 884 1001 1493
platform_cover          net/spread.rs:658 1943 1966  net/store.rs:742  wasm/crossovers.rs:218 561 1907  wasm/platpic.rs:351
anchor_stretch          loops.rs:162 200  passing.rs:47 69
line_parts              wasm/links.rs:238 669  wasm/money.rs:395   (hand copy: wasm/lines.rs:748 line_plan_info)
construct_ops           wasm/links.rs:191  wasm/money.rs:396  wasm/lines.rs:751  wasm/ferry.rs:86
set_blueprint_off       app/src/workers/clockEdits.ts:323  bin/edit_fuzz.rs:352
platformBuilt           app/src/game/issues.ts  app/src/i18n/ (en, context, every language)
```
Owner of where a platform runs on: `continues_across`. The page gets the joints through `platform_continues`, so ghost and refusal follow with no page change.
Of the walk's readers only `passing_ops` reads a state for the whole stretch. The others go piece by piece, or don't read it.
`loops.rs` `loop_joint` has its own `built` argument and stays.

## Tests (wasm/tests/blueprint_tests.rs; scene `straight(2, 3000, ...)` with `add_point` at 1100 and 2030, as T-6349's test)
- **Every mix:** Av E's station, its home piece and the piece past the joint, each planned or built: eight cases, reached by `construct`. Each is
  accepted, saves and loads the same, and the quote equals what Construct all charges. Once with Side platforms and once with Island, so a spread crosses the joint.
- **Line:** Construct line builds the piece past the joint, charge equals quote, the line runs. Construct on one piece builds and charges that piece alone.
- **Switches:** Disable on the piece, then on the station: only the picked one changes. Construct all leaves out just that one. Undo puts back one switch.
- **New station over a switched-off piece** starts switched on. **Lengthening** a built station over planned track is accepted, and its running line keeps running.
- **Passing tracks** at a station with a mix: no line moves onto a planned track.
- **Expected to change, allowed here:** `t6349_construct_line_...` is rewritten as above; `blueprint_switched_off_is_skipped_saved_and_undone` switches only
  the station off again; `t6349_new_station_inherits_disable_from_either_pair` (wasm/across_tests.rs) goes; platform_tests.rs:246 uses another `Meets`.
  Any other test that fails: stop and report it.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `npm run check --prefix trainworld/app`,
  `node trainworld/checks/gates.mjs --change feature`, then one game run after `agent_cargo.py wasm`: a station over a mixed joint, ghost, Disable, Construct.

## What the player will see
A station can go, and a platform can grow, over track that is part built and part blueprint. "Built and blueprint track meet partway along the platform." is gone.
Disable and Enable change only what is picked, so the cost breakdown's station rows and track rows work on their own. Constructing one piece charges the price on its button
(today it can charge for the next piece too). A station placed over disabled track starts enabled. Construct on a line still builds the track under its end platforms.
Changelog (track): "Stations can sit over a mix of built and blueprint track, and are enabled and disabled separately from the track under them",
`--note "supersedes T-6349's one switch per platform"`. No new text; one text removed.

## The lie, and a question for Anita
If a player builds a line's route piece by piece and leaves planned track under the far half of its last platform, or lengthens a built platform over planned track,
trains stop there with their tail over blueprint track. I'd let them run: otherwise lengthening a platform would stop a running line. The alternative is that the line
waits until the track under its trains is built. Construct line always builds that track, so most players never meet it.

## Not asked for
Nothing.

## What still refuses, and why
- **A level or track-count change on only one side of the joint under a platform**: a platform has to be level and keep its tracks. Same as at any joint today.
- **Different kind of track, a sideways jog, tracks that part into two pieces, a junction across them**: landing 2 below.
- **A neighbour's platform on the same track**: two platforms can't be in one place.

## Later landings, to file
1. **This one.** Useful alone.
2. **"A platform follows each of its tracks on its own"** (P2, needs its own plan, about 90 minutes, Neon, after T-6467 and T-6476). Today all the tracks must carry on
   into one piece, so a station on a double that becomes two singles is refused. Each track would be walked alone, as if stored as a single from its real start to its
   real end. A joint between regular and high-speed track stays refused (Anita 12-14, T-6497). Her "any pattern of track" covers this. It touches every `platform_walk_from` reader above.
3. **"A passing loop lengthens onto blueprint track"** (P3, about 30 minutes, Neon). `resize_op` stops a loop's second track where the next piece has another built or
   switch state, so the longer platform is refused for the track count. New track there is planned on a built piece, as Add a track does.

## T-6485 (a station at a joint keeps its template): stays its own task, after this one
**Not the first landing.** This task needs nothing from the stored record: a station at a joint already sits between built and planned pieces without being refused.
**What they share:** T-6485's simplest fix is to place a mid-piece station (`Where::Mid`) at the joint, since those keep tracks and sides and run across joints. After this
landing that also works where built meets planned. Before it, that joint would still need the old kind. Shared function: `station_ops_with`.
**The survey's rows, checked in the code:**
- **Row 1 (joint):** right that template, count and pointer are dropped. Wrong that platforms go on every track: `home_at` lays two, on the outermost tracks running each way.
- **Row 6 (parallel pieces near a dead end):** not as written. The loop in `station_ops_with` puts a platform on each piece. What is lost is the choice across them:
  each piece picks tracks and sides again from its own tracks, so 2 picked tracks, one from each piece, can become 4.
- **Row 10 (station picture) and row 11 (single track's loose end):** right. Both store no side.

## Edit time and derived state
- **Edit time:** less work. Disable, Construct and the quote lose their walks and a trial. Construct line adds one platform walk per stop, on its quote and click only.
  No whole-world scan is added and no cache is skipped.
- **Derived state: none.** `held_off`, which was derived, goes.

## Overlap
- **T-6472** (net/spread.rs, world/ops.rs, world/history.rs, wasm/across.rs): no shared function. Land after it: its bug A is about platforms that cross a joint, and this makes more of them.
- **T-6478, T-6476, T-6474:** no shared function (`apply_rerouted_inner`, `opened_spreads`, `branch_end`, `Frozen`, `clicked_ends` are untouched). All edit docs/track-rules.md in other rows.
- **T-6467** edits `check_anchor` in net/stations.rs. This edits other functions there.

## Production files
Plus wasm/tests/blueprint_tests.rs, wasm/tests/platform_tests.rs, wasm/across_tests.rs.
```
trainworld/sim/src/track/net/stations.rs#continues_across#platform_closure#platform_group#held_off#platform_pieces#platform_reaches_joint
trainworld/sim/src/track/net.rs#Meets
trainworld/sim/src/track/wasm/links.rs#HeldOff#line_parts#construct_ops#construct_all_ops#construct_ops_with_plan#construct_all#held_off_ops#set_blueprint_off
trainworld/sim/src/track/wasm/lines.rs#line_plan_info
trainworld/sim/src/track/wasm/money.rs#blueprint_cost_items
trainworld/sim/src/track/wasm/stations.rs#station_ops_with
trainworld/sim/src/track/passing.rs#passing_ops
trainworld/app/src/game/issues.ts#MEETS
trainworld/app/src/i18n/messages/*.json, trainworld/app/src/i18n/sources/*.json, trainworld/app/src/i18n/context.json
trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/DECISIONS.md, trainworld/changelog/next.json
```

## Estimate
About 65 minutes, Gemini Neon: code 20 (mostly deletes, about 110 lines out and 20 in), tests 30, gates and game run 15. It mostly undoes T-6349 (+147/-26).

VERDICT: simplest
