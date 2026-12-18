VERDICT: simplest
Dropping the redundant `places` and `spreads` fields on `EndTurn` ([turn_end.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/turn_end.rs#L49-L66)) so both read from `alt: Option<EndAlt>`, sharing `throat_walk` in [xo_room.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/xo_room.rs#L336-L370) between `crossover_on_side_info` and `throat_branch`, and removing `terminalBays.ts`'s independent single-track split decider ([terminalBays.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/terminalBays.ts#L297-L304)) stores the turning decision once with no repair step or second rule.

2. edit time ok
`throat_branch` runs only inside `Network::end_turn` during `rail_line` ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L527-L541)) for lines re-serviced by `lines_touched_with` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1651)), and only at unpicked 2+-track Terminal ends lacking both scissors legs. The walk is capped at `THROAT_MAX_M` (450 m) and `WALK_LEGS` ([xo_room.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/xo_room.rs#L347-L368)); no whole-world scan, skipped cache, or per-preview work.

3. derived state: none
No new derived state is added; existing `LineSvc::ends` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L209)) shrinks to one stored fact (`alt`) per end and stays synced via `lines_touched_with` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1651)).

4. visible: Terminal passing loops and any two-track end fed by single track (within 450 m) now draw and turn on both platforms without scissors, and drawn-loop stations drop from two alternating bays to one.
At a Terminal passing loop, capacity already counted 2 ([passloop_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/passloop_tests.rs#L170-L182)) and bays/waiting trains used 2 before T-7000 L1, so unifying map, station picture, and Edit stops with that follows T-7000. What her words have not yet approved is extending that to any single-fed two-track end via `throat_branch` (making open ask `a-2026-12-18-24`'s `"or a branch"` clause live before she has answered it; [asks.json](file:///C:/Users/anita/projects/maps/trainworld/notes/asks.json#L11-L17) does not mention loops, single-fed ends, or drawn-loop bays dropping from 2 to 1 in its "Player sees" text).

4b. limits: ok
No stop rule uses a fixed speed or memory number; no penalty, rule, or test limit is removed; 0 track rule rows are added or rewritten (E30's Check column only; the pending E30 rewrite in `a-2026-12-18-24` is 28 words, within `MAX_WORDS`).

5. gaps: three fixes needed in the plan
- **`throat_branch` direction check:** matching any shared entry in `linked_ends` ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L1330-L1339)) can falsely match a **one-way** single track or a one-way track at a 4->2 narrow (`nearest_pairs`, [conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L1643-L1645)), where trains cannot both enter and leave the alternate platform. Require the shared track end to allow two-way movement (not one-way).
- **`slot_alt` departure gate and probe:** loosening `path_key(depart) != path_key(arrive)` ([turn_end.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/turn_end.rs#L132)) for all 2+-track ends could also match a double-track scissors end that turned past the station if `carries_on` is false (`lent`/`left_end`, [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L525)). Restrict `slot_alt` departure to the branch case if the probe shows it is needed, and have the probe also print `carries_on[0]` (since [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L530) skips `end_turn` when `carries_on[0]` is true).
- **Open ask `a-2026-12-18-24`:** T-7005 carries `{after:a-2026-12-18-24}` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L949)), while T-7007 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L955)) does not, yet this plan lands T-7007 first and implements `a-2026-12-18-24`'s `"or a branch"` clause; gate landing on her answer (and add the loop/single-fed/drawn-loop visible change to that ask).
- Readers of `EndTurn.places`/`spreads`, `EndAlt.xo_trail`/`xo_face`, `crossover_on_side_info`, `TerminalEnd.single`, and `terminal_alt_ends` all match `git grep`; done command, Leeds save path (`artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save`), fixture, no off-by-default setting, and no post-edit pricing step are all ok.

6. Goals
T-7007 has no goal tag in its head line ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L955)). For the goals the plan touches:
- goal L4 still untrue: improves at drawn and real passing loops, but other train-drawing work remains; held by open line/train-drawing tasks.
- goal T3 still untrue: capacity and fan placement still wait on sibling landings; held by T-7005, T-7006, and open track tasks.
- goals: none further away (no new refusal, rollback, or undone edit; Track 4, Track 8, and Track 9 unaffected).

CHECK: PASS WITH FIXES
