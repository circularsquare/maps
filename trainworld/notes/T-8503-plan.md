# T-8503: Shanghai Line 4 goes round its loop once too often

**Call made mid-build, 12-30 22:41 (orchestrator, to t8503):** Review passed (C:\Users\anita\projects\maps\artifacts\trainworld\review\t8503-T-8503-code-written-20261230223902183860-neon.md). Finish the tests, notes and changelog.

Diagnosis and plan, 2026-12-30, second version after `T-8503-check.md`. [R] read in the code, [run] tried, [guess] neither. No code changed. Scripts and outputs: `artifacts/trainworld/scratch/t8503/`.

**Why the pick before laying stays** (the check asked for one pick, after laying): crossovers are laid for the platform the end is on. Picked only afterwards, an end can leave the crossover just laid for it, and `lay_used` takes that one off only where the others serve the first platform too (section 4, "Not chosen"). So the pick stays first, but only where the trip it counts from is close to the least the track allows. Both faults the check found are real and mended here.

**Settled after the second check (12-30, this wins over section 5):** the two new cases for `crossover_tests.rs` are helper functions called from `t7006_scissors_on_the_outer_tracks_past_a_fan` (named on R74), not new `#[test]` functions; the new test in `real_finish.rs` carries the comment `// docs/architecture.md "Real networks"`.

## 1. The cause

**7795b2793 (T-8486, 12-30 19:15).** It made `realsave` lay every line with new ends, so the game may move each end to a freer platform (`pick_free_platforms`), if that adds at most 60 s to the round trip.
The 60 s are counted from the trip the line has **before its own crossovers are laid**. Line 4's only trip at that moment is far too long, so the limit lets almost anything through.

1. `realsave` stores all lines, then lays them one by one. When Line 4 (Yishan Road) is laid, neither of its ends has a crossover. It shares track with Line 3, whose crossovers are there already, so it closes a round trip over those. [R]
   How long such a trip is: 78 km out and 104 back instead of 33.8 and 33.8, 14,730 s. [run: the same line added with automatic crossovers off, `play3.mjs`]
2. `cycle_line_from` (`wasm/mend.rs`) picks platforms from that trip before `lay_line` lays anything. `trip_limit` is set once, to that trip plus 60 s, and is kept for the pick after the crossovers too (`wasm/platforms.rs`). [R]
3. The last stop, the second Yishan Road station (node 436), gets a list with only the platform for trains coming from the other side. The bad save has that list, `[0]`, not picked by a player; the good one has none (`lrs.py`). [run]
   Only `move_end`, called by `pick_free_platforms`, writes a list of one platform in `realsave`. [R]
4. An automatic end keeps its list. The one crossover there (piece 181) serves the other platform, so the only way to the listed one is to turn at Shanghai Indoor Stadium and run the whole loop backwards: 32.9 km. [run]
   `realsave`'s last step (`real_finish::reroute`) looks for a quicker trip with the list kept, so it can't repair it. [R]

**Evidence for the commit**, on one set of inputs (`run.py`, `sub.py`):

| `realsave.exe` | Built from | Line 4, longest hop |
|---|---|---|
| t8248b | 736fa1eff, 12-29 | 2.1 km |
| t8486proof | 7795b2793, 12-30 | **32.9 km** |
| t8474 | master, 12-30 21:05 | **32.9 km** |

t8470's program (12-30 16:40, before the commit) could narrow it more but won't run: it reads its packs from an agent tree that is gone. So the runs only bracket the commit; that it is this one is [R]: before it, `cycle_line` passed no `turned`, `gave_end` was always false, and no platform was ever picked.
35a29a950 (T-7911) wrote the pick with this order in it; T-8486 is the first to use it in `realsave`. T-8395's split, T-8470 and T-8418 are not involved: the old program gives the good result on the new pipeline's files.

**Which lines it takes** (`sub.py`, master's program): Line 3 and both Line 4s together, yes. Both Line 4s without Line 3, no. One Line 4 with Line 3, no.
Not traced: why the other platform only looks freer with the second Line 4 stored, and why the crossover for it isn't laid. The fix doesn't depend on either.

**Why no rule caught it:** R123 stops hops over an hour late; this one is about 45 minutes. The build's report did print it ("1 hops with a detour"), but `pass` doesn't read that.

## 2. Can a player get it?

**By the code, yes; in tries, no.** `lay_edit` (`wasm/turns.rs`), which every stop edit goes through, picks before it lays in the same way. [R]
Tried in the built game engine on Shanghai's track, with automatic crossovers on: [run]
- Line 4 drawn from nothing beside Line 3, whole or stop by stop, in both directions and both orders: 32 lines, all 33.8 km.
- Both Line 4s taken off the good build and drawn again, with and without Terminals: 24 lines, all right.
- First or last stop taken off and put back, or the line drawn again, on 10 shipped networks with ring lines: 112 edits, none much longer. (Madrid, Moscow, Seoul, Berlin and Tokyo not finished.)

So unlikely, but the same hole, and the fix closes both. Once a line has it, ordinary edits don't clear it: taking the last stop off and on leaves the 32.9 km.
With automatic crossovers **off**, the 78 and 104 km trips are what the player gets. That is the known behaviour there: no crossover is laid, and the game offers one.

## 3. Other networks

**None of the 63 shipped files has it.** `node scan.mjs trainworld/data/packs/real/*.save`, 50 s: 2,244 lines, 75,260 hops, no hop over 2.5 times its straight distance and 1.5 km more, and no hop the game itself calls a detour. On the bad Shanghai build the same script finds exactly the one.
They were built before 7795b2793, so this says nothing about the rebuild.

At risk in a rebuild: a line that shares track with one that turns elsewhere, and whose last stop can be reached from both sides. Of 35 ring-like open lines (`risk.txt`), those with track on both sides of an end that share track with another line:
- Shanghai 4 (both). Singapore CCL (Bayfront - Promenade, Nicoll Highway - Promenade). Hiroshima L (both). Madrid ML4 (Plaza de Toros - Polígono Industrial). Saint Petersburg T1.
- Xi'an 8 and Zhengzhou 5 share only with their own other direction, which alone didn't cause it in Shanghai.
- Rebuilt since the commit and right: Tokyo, Chongqing, Mexico City (T-8474's builds).

The list is a guess at where to look. The check in section 4 covers all lines.

## 4. The fix

**Rule: free platforms are picked before the crossovers are laid only where the line's trip is at most 60 s over the least it could take; else after, counted from the trip over them.**

1. `wasm/platforms.rs`: `pick_before_laying(l, lays, laid)`. It calls `pick_free_platforms` when the line has a path, an end that is new (`gave_end`, asked first, so other edits do no extra work), and `round_trip_s <= cycle_floor + FREE_PLATFORMS_S`.
   `Network::cycle_floor` exists: never more than a trip costs, on the track there is or over new crossovers, in the router's own seconds. Get its input as `near_limit` beside it does (`CycleInput::of(..).runs()`), with `laid.see`. No floor: don't pick yet.
   So a detour can put at most 60 s into the limit. This replaces `has_detour`, which let through anything under 2 km a hop.
2. `wasm/turns.rs#lay_edit` and `wasm/mend.rs#cycle_line_from` call it in place of their own `if !path.is_empty()` and pick.
3. `wasm/turns.rs#lay_line`, the pick after laying: `routed && (force || laid || !had_path || out.trip_limit.is_none())`.
   `trip_limit.is_none()` is a line step 1 left for later. `force` is the second laying of `lay_used`, whose crossovers are there before `lay_line` starts, so `laid` is false. Ends that have a list, are pinned or aren't new are still left alone by `gave_end`.
4. `wasm/turns.rs#lay_used`: the second laying is kept only if each end also has at least as many working platforms as after the first (`work.count_ones()`). `loses` only looks at platforms still listed, so it misses a list that got shorter. `EndWays::loses` itself stays: `lay_afresh` uses it with equal lists.
5. `docs/track-and-service.md`, "Free platforms for a new end": the rule above, in one sentence. The comment on `Laid::trip_limit` too.

**If the floor is much too low for some line** [guess: turns past a station may do it], the line is picked for after laying. That is what every line without a way already gets today, at worst with a spare crossover, never a lap more.

**The second fault is on master too**, in one narrow case [R]: a line with a way that turns past the Terminal. The first pick skips it, the crossovers let it turn at the station, it gets two platforms, and if a spare is found the second laying gives it one and is accepted. Step 1 alone would have made that common. Steps 3 and 4 close it.

**Not chosen**
- **One pick, after laying** (the check's way). It is less code, but [R]:
  - The first platform's crossover is laid where it saves over 20 s. If the pick then moves the end, that crossover is unused.
  - `lit_turns` only adds what the new platforms lack. It takes nothing off, and doesn't lay the crossover that would have saved time at the new ones.
  - `lay_used` does find the spare, but its second laying starts with the line back on its first platform, lays the same crossover again, isn't fewer, and is refused. The player pays for it. It works only where the crossovers kept serve the first platform too.
  - `cycle_line_from` doesn't go through `lay_used`, so real networks would keep every such spare, built.
  - Lines without a way have this today. One pick would give it to all lines, and move lines in the 63 networks that are right now.
  - No T-7911 or T-8486 test would show it: in `two_lines_share_a_crossover_on_a_double` and `a_free_pair_gets_its_way_out` the first platform already has its crossover. Section 5 adds one.
- A smaller limit in R123: it would stop real lines on long ways round.
- Clearing lists in `real_finish::reroute`: repairs the file, leaves the game's hole.

**The build refuses it from now on**, by the check that exists (`realauto.py#detours`):
- `report`: `pass` is false when a hop runs over 1.5 times **and over 2 km** farther than in the corridor model (`REFUSE_M = 2000`, the game's own figure for a detour). Smaller ones are printed as now. `table` says `detour` beside such a city.
- `detours` returning None ("not checked") stays a printed line, no refusal.
- In the reports held, only Shanghai's would be refused. The other hits stay printed: New York G 1,408 m for 902, Osaka KB 1,436 for 730, Moscow 23 and 30 936 for 588, Rome 19 613 for 302.
- `realnet.py ship` called by itself reads no report, so a hand-built city is covered only when its report is made and read. The rebuild owner makes one for each, as T-8248b did.
- `docs/architecture.md` "Real networks", the sentence on the detour report, and the header of `realauto.py`.

No save change, no player text, no changelog item: no published version has the fault.

## 5. Tests

- `real_finish.rs`, beside `new_lines_turn_on_both_platforms_of_a_terminal`: a loop of double track whose two ends are two stations side by side, each with track on both sides; a line that shares part of it and turns on a branch, laid first; then the loop's two directions, all stored before the first is laid, with `cycle_new_line`.
  Every hop is under twice its straight distance. **It must fail on master.** If two tries at the scene don't, drop it and say so: the Shanghai run below is then the proof.
- `test_realauto_places.py`, where `detours` is tested: a report with a hop 2,100 m over and past 1.5 times doesn't pass; one 1,900 m over does.
- `crossover_tests.rs`, the second laying keeps both platforms: `double_into(8)` with a Terminal, one track going on past the station to a drawn crossover, so a new line has a way that turns out there. It is laid a crossover beside its platform, then one on the double that does for both, so `lay_used` lays again. The end has two working platforms and one crossover is laid. **By reading it fails on master.** If it doesn't, say so and keep it only if it fails without steps 3 and 4.
- `crossover_tests.rs`, no spare: a line with a way within 60 s of its least, whose first platform would get a crossover that saves over 20 s, and a freer platform that track reaches. After the edit every crossover laid is one the line uses (`line_crossovers`). It passes on master and must still pass; it must fail with step 2's calls taken out. Two tries at the scene, then drop it and say so.
- `new_lines_turn_on_both_platforms_of_a_terminal` and T-6901's and T-7334's parts stay as they are. A changed expected result is a question.

**Commands**, in the tree, in this order:
1. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, as routes and capacity can move.
2. `venv/Scripts/python.exe trainworld/pipeline/test_realauto_places.py`
3. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
4. `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then once with `--saves big` before the report. Step 1 adds one `cycle_floor` to an edit that gives a line with a way a new end, and nothing to others.

**The orchestrator, with a `realsave.exe` from the tree** (a worker can't run it), put in a folder under `artifacts/trainworld/scratch/`:
- `t8503/sub.py <folder> "l15=[15,17,18]"` (seconds): both Line 4s 33.77 km each way, longest hop 2,125 m. Then all of Shanghai the same way: `"all=range(30)"`.
- `scratch/trains28/run.py <realsave.exe> <tag>`: still 232 trains in Mexico City and 2,345 in Tokyo within 2%, and two platforms at 28 of 28 and 260 of 260 Terminal ends. This is the one that would show steps 1 and 3 taking T-8486's gain back.
- After the rebuild: `scan.mjs` on the 63 new files, before they ship.

## 6. Production files

- `trainworld/sim/src/track/wasm/platforms.rs#pick_free_platforms`
- `trainworld/sim/src/track/wasm/turns.rs#lay_edit#lay_line#lay_used#Laid`
- `trainworld/sim/src/track/wasm/mend.rs#cycle_line_from`
- `trainworld/sim/src/track/wasm/crossover_tests.rs` (tests)
- `trainworld/sim/src/real_finish.rs` (test)
- `trainworld/pipeline/realauto.py#report#table`, `trainworld/pipeline/test_realauto_places.py`
- `trainworld/docs/track-and-service.md`, `trainworld/docs/architecture.md`

Order: before the 63 networks are rebuilt. `platforms.rs` is also in T-8473 and T-8497, in other functions.
Size: one small landing, about 20 lines of Rust and 6 of Python besides the tests. Opus or Astra: steps 3 and 4 decide whether Terminals keep both platforms, and a wrong call there is quiet.

Goals: Track 8 (at most 120 rules) unchanged, no rule row.
