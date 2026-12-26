# Long waits when pointing at a place for a stop or waypoint (12-24)

**Call made mid-build, 12-25 23:58 (orchestrator, answering t7777b's question 1):** Agreed on all of it: no timeout for the line's pointerRead, trackReach keeps its own as an optional parameter with its pin query outside the skipping, platformReach queries skipped too, and only real results mark buttons. One case to show: after a skipped answer and no further mouse move, the hover is asked again once the edit is in, so nothing stays on Calculating. Name every file you touch beyond the two held ones. Your closing checks are right, no cargo or edit-work. Changelog, performance: 'clicks no longer wait for a route preview you already moved away from'. Question: "Landing 3: T-7303 relies on a separate trackReach OneRead timeout to clear Calculating on a lost reply. I recommend removing the timeout for the shared line pointerRead only, retaining it only for trackReach via an optional timeout parameter and leaving its pin query outside edit skipping. Alternative remove timeout from both as plan literally says, losing that recovery. Also skip all platformReach queries and remove the premature platReachAsked.add in stopMarkers so only actual results mark buttons, excluding SKIPPED_QUERY like loopTiers. Agree? For app-only code written checkpoint I plan the"

**Call made mid-build, 12-25 23:59 (orchestrator, answering t7777b's question 2):** Agreed: one kept job, retried behind the posted edit in the same slot, dropped when the pointer leaves or asks something newer. With several edits in a row it may be skipped again each time; that is fine, as long as only one is ever waiting. Leave changelog/next.json alone and put the item's text in your report; the landing adds it. Question: "For a stationary hover after a skip I propose OneRead keeps the current job as its retry candidate until drop or a newer ask. A job returning SKIPPED_QUERY runs again in the same slot behind the posted edit, with fresh stamps. askPath clears read before the stamp check and moves duplicate suppression fully inside start so movement within the same spot still registers newest interest. Plain platform buttons use same retry. No retry once pointer left. Agree? Also should I leave changelog to you given t7738 holds it?"

Anita, 12-24: "lets try to fix those long waits". Not in T-7738, which is about platform sides, colours and levels.
G = billion WASM instructions, counted. s = G / 8, a free core (T-7724 has 353 G at about 43 s). Tonight, with all cores taken, it was 6 to 7 G a second.
Counted and timed on master's WASM of 12-24 19:48 (T-7735 in, T-7724 not). Scripts and output: `artifacts/trainworld/scratch/hoverwaits/`.

**Corrections.** The 166-stop line's waypoint hover takes **63 s** after T-7735 (timed, busy machine; about 47 s free), not 35. T-7744 alone leaves the
51-stop loop's waypoint hover at 285 G: waypoints use no floor (the least time a trip can take) until T-7727 B, on any line.

## 1. What is left over 1 s with T-7735, T-7724 and T-7744 in
Lines: big save 322 open and 4 loops, typical save 45 and 4. 37 spots were tried (one of each kind a line: 21 big, 7 typical, 9 on a third save), so this is no full list. "Now" = today's count where those tasks don't touch it.

| Pointing at | G | s | Lines of that kind |
|---|---|---|---|
| Waypoint, open line of 100+ stops: lines 35 / 227 / 89 / 226 | 379 / 232 / 95 / 28 | 47 / 29 / 12 / 3 | 4 big, 0 typical |
| Waypoint, open line of 40 to 59 stops: line 304; 308, 203 and 15 are under 1 s | about 23 | 3 | 9 big, 0 typical; 1 of 4 sampled is over |
| Waypoint, loop of 50+ stops: 28 / 272 (T-7744's own figures) | 285 / 35 | 36 / 4 | 2 big, 0 typical |
| **Stop no train of the loop can serve**: line 28, station 621. No plan covers it | 453 | 57 | seen on 1 line, big |
| Stop that needs new crossovers: 15 to 117, 226 to 2232 | 29, 21 | 3.5, 2.6 | 2 of the 10 big-save stop spots sampled |
| Stop on track not joined to the line: 35 to 4244, 89 to 4295 | 24, 15 | 3, 2 | seen on 2 lines, big; short lines 0.05 s |
| Anything sampled on the typical save (7 spots, lines up to 36 stops) | | under 0.5 | 0 |

- **Clicks**: a stop click reuses its hover's work. A waypoint click does all of it again (line 35: 447 G). The other 67 to 73 G of a click on lines 35 and 89 is mostly train timing, done after
  the edit in slices that let clicks through (read in the code, not timed). Not part of this.
- **Connor's Boston save** (not one of the two): 52 to 12481 is 143 G (32 s timed), 245 to 4961 is 111 G (23 s); lines 78, 73 and 9 (47 to 58 stops) take 1.5 to 4 s. Two thirds or more of each is in the dry click, see section 4.

## 2. Where it goes
- **Waypoints: places that can't win.** The floor from T-7735 already rules them out, but `via_slot` never looks at it. Places whose floor is under the winner's time: **3 of 330** (line 35), **2 of 218** (227),
  **4 of 208** (89), **2 of 232** (226). They cost 7.3, 2.8, 1.7 and 0.3 G. `via_slot` also builds the estimate tables anew for each place (15 to 30 G a hover); stops share them, at 0.006 G a place on 117 stops.
- **One lookup is 20 to 25% of almost every long hover**: `cuts_of` finds where a piece is cut with two binary searches over every cut in the world, each time (`part_nodes`, 89 of 379 G).
- **No place works**: line 28 to 621 prices all 100 places, about 4.5 G each, with no limit, since no price is ever found. For a station not joined to the line, `best_runs` already knows it (`joined`) and prices every place anyway.
- **Needing new crossovers**: the first place is searched with no limit (3 G), and the dry click then lays them one by one, asking for the whole line's trip each time (8 to 10 G on the big save, 85 to 95 on Connor's).

## 3. The options
| | Player sees | Less exact | Size, risk | Rows |
|---|---|---|---|---|
| **(a) Stop earlier** | the same route, sooner | nothing: only places that can't win are skipped | small; a floor that is too high loses the right place, and T-7735's test and the suite's check guard that | D4, R53 |
| **(b) Only the part near the pointer** | a route that can jump at the click | the hover could draw one way and the click build another | medium; breaks "the hover shows what the click builds" (T-7727's goal, `t5685_click_path_is_the_commit`) | D4, R53, D1 |
| **(c) Drop stale hovers** | clicks wait less | nothing | small, app only | none |
| **(d) Keep the last hover's tables** | 0.2 to 0.4 s less on 4 lines | nothing | medium; must be thrown away at every edit | none |

- D4: "A free click picks the quickest slot and platform, but adding a stop after a waypoint keeps the requested order and splits the hop's waypoints there."
- R53: "A free click picks the quickest round trip (run 0 wins ties), but a waypoint added from a waypoint row goes right after it in that hop."
- D1: "The game lays new crossovers only where the line has no round trip without them, or one saves more than 20 s."
- **(c) is half so already.** One hover is in the worker and the newest waits on the page. But one being worked on can't be stopped, and **after 10 s the page stops counting it and sends another** (`POLL_LOST_MS` in `oneRead.ts`). On line 35
  up to six can pile up in front of a click, though `docs/architecture.md` says at most one. Stopping one midway would mean cutting the pricing into steps. Not worth it once (a) is in.

## 4. The pick: (a), then the small half of (c). Rule rows: 0 added, removed or reworded. No strings. The answers must stay the same.
**Invariant: no place is searched unless its floor is under the best time found, on any line, for stops and waypoints alike.**

1. **Landing 1, now, waits for nothing** (about 40 lines; Claude Opus, about 60 min)
   - `via_slot`'s first pass: share the tables (`HopBounds::scoped`), take each place's `cycle_floor`, go cheapest first, stop when the floor is over the best. Two things keep the answers the same: the stop uses today's limit, which
     stays endless while the best is a blueprint trip or loses the return run; and a tie (within 0.001 s) still goes to the earlier place, so an equal place must not be cut. T-7727 B replaces these lines; they are worth it because B waits for three tasks.
   - `cuts_of`: find a piece's cuts directly. One writer (`recut`) keeps the index.
   - Expected: line 35 from 379 to about 13 G (1.6 s), 227, 89 and 226 to about 5 (0.6 s). Estimates from the counts above, no build made; the first place searched has no limit, so it can cost more.
2. **Landing 2, after T-7724** (same file; Claude Opus, about 60 min)
   - A station on track not joined to the line: no pricing, straight to today's answer for "no place works".
   - Line 28 to 621: **first trace why no place works; I did not.** If it is the station (trains can't come in or can't leave), ask that once before any place is priced. If it depends on the place, stop and report.
3. **Landing 3, app only** (about 20 lines; Gemini Neon, about 30 min): a pointer read with an edit behind it is answered as skipped, as `loopTiers` is (`editWaitsBehind`), and a slow one keeps its slot until it answers, so none pile up. A skipped answer clears the page's `read`.
4. **T-7744: keep the floor for loops, drop the `mirror_of` half.** With floors, 4 of 124 places are left on line 272 and `mirror_of` is 1.4 of their 2.1 G (0.2 s). Its step 5, the two tables, goes. **Its floor half is still needed**: without it both loops
   stay at 117 and 285 G. No one change replaces it. It then helps waypoints on loops at once, through landing 1. Expected, its own figures: 272 at 1 to 5 G, 28 at 7 to 11 (about 1 s). Its check's three fixes stand.
5. **T-7727 B: still needed, for what it builds, no longer for speed.** Its waypoints then go through `price_slots`, which has all this. It deletes landing 1's `via_slot` part. Keep its "nearest hop first on equal floors": line 35 has three equal
   floors, and the one tried just before the winner is 6.7 of its 7.3 G. That may bring 35 under 1 s; not tried. Its stop rule compares with master after
   landing 1, plus the second search for new crossovers (about 0.5 G for each of the 2 to 4 places left).
6. **New task, only if she still meets it**: the dry click asks for the whole trip after each crossover it lays. A trip already found should limit the next search. Not measured. It is most of what stays over 1 s.

**Target.** About 1 s or less for a waypoint on open lines, about 1.6 s on the 166-stop line and up to 1.4 on the 51-stop loop, all estimates. **Not reached**: a stop that needs new crossovers, 2 to 3 s on the big save (3.5 today), until step 6.

**What the player will see.** The same route, sooner. **Not asked for:** nothing. **Deletes.** The page's 10 s give-up for pointer reads; T-7744's step 5; later, in T-7727 B, `via_slot`'s own loop.
**Readers.** `via_slot`: `vias.rs:70` only. `cuts_of`: about 20 callers, all through the function, so its signature stays.

**Landing 2, settled 12-26 after its trace (tree t7777c, notes/T-7777.md "Landing 2: the trace"):** ask once, before any place is priced, whether trains stopping at the station can reach another stop of the line and come in from one: `Network::cut_off` in net/cycle.rs, erring only towards "not cut off". It covers unjoined track too. It takes `with: Option<&Candidates>`, as `broken_hop` does, because T-7805 asks it from `via_slot`.

(12-26, orchestrator: `cut_off` gets its own file, net/cut_off.rs; cycle.rs is at its line limit and T-7692 holds it.)

## Production files
(landing 2, the one left; 1 and 3 are on master)
- trainworld/sim/src/track/wasm/stop_places.rs#best_runs
- trainworld/sim/src/track/net/cut_off.rs (new)
- trainworld/sim/src/track/net.rs
- trainworld/docs/track-and-service.md (only if a rule there changes)

## Checks
1 and 2: `agent_cargo.py test --full`; no expected result may change; `checks/edit-work.mjs <tree> --saves typical`: `long-waypoint` and `busy-waypoint` hovers under a quarter of master, no other step higher. At landing: `route_compare.mjs` (artifacts/trainworld/scratch/t7735/route_compare.mjs) with no difference, and
for 2 `many.mjs big 28:621,35:4244 <master> <tree>` (artifacts/trainworld/scratch/t7724/many.mjs), "same answers". 3: typecheck and one game run: point at line 35, move on, click; the click is answered after at most one hover. Changelog: one item.
VERDICT: simplest
