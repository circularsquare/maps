# Track overview, 2026-12-25

By the track lead. Read-only: code read on master at 4be6c9f4d, nothing built, run or solved. "Read" means I saw it in the code or in a commit. "Suspect"
means it follows from notes or titles and still needs a check. Nothing here is dropped, merged or reordered until Anita answers.

Scope: 81 open tasks. 77 on track-rework (50), track-simplify (21) and track-drawing (6), plus four on map-look about how track or lines are drawn (T-6212,
T-7189, T-5987, T-7107). Also the 16 track entries in `repeats.md`. The passing-tracks line (7 tasks) isn't on the lead's list; T-7434 and T-6195 touch it.

## Where it stands

The old big cause was that the game worked track out again after every edit (joins, shapes, which track was clicked). That is stored now: joins since T-6551, clicked
track since T-6482, station curves since T-6577, a drawn stroke's shape since T-7617. It explains most of the older complaints: moved track, fake crossovers, the wrong track
being extended, wavy track. What is left has five other causes.

## Cause 1: crossovers are decided at some edits and not others, by two calculations (14 tasks)

**Read**
- Crossovers for lines are laid by stop and waypoint edits, station edits, Construct, accepted offers and loading (callers of `lay_edit`, `lay_line`, `relay_broken`, `relay_station_ops`).
  Drawing or adding track lays and offers none: no such call in `wasm/draw.rs`, `wasm/route.rs`, `wasm/addtrack.rs` or `wasm/crossings.rs`. The only one there is the crossover the player draws
  (`route.rs:659`). After drawing, `rederive_ops` (`world/impact.rs`) only routes again over track that exists.
- How much an edit may lay differs by kind: `MidRun` in `wasm/turns.rs:109` has five settings (stop edit, waypoint and repair, last try at load, first repair at load, never).
- The search and the builder find the spot separately. `net/propose.rs` `build_cands` estimates with `xo_room` and `turn_room`; `lay_turn` in `wasm/turns.rs` looks for the real one, and a refusal starts
  the search again, up to `LAY_ROUNDS` = 32.
- `build_cands` only links tracks of one piece. Two doubles side by side get no crossover between them. `build_joins` adds one case: a two-way single against a wider piece.
- "Is this a crossover?" is still answered by the stored mark and by shape (`laid_crossover`, `is_crossover_single` in `compile.rs`; the double click uses `segment_step`).
- Removing one still restores track directions from a guess made at load (`reconstruct_turnback_record`, `wasm/crossovers.rs:712`), though laying one hasn't changed directions since 12-04.

**Explains**
- Tasks: T-7769 (turns past the last station after track is drawn on), T-7751 (one function for the spot), T-7406, T-7338, T-7497, T-6898, T-6903, T-6195, T-7819, T-7750, T-7760, T-7761, T-7388, and T-7591 (its note says the
  builder mostly adds a turnback and then refuses it for a curve too tight; suspect it is this same mismatch).
- Complaints: Friesenstrasse (repeat entry); the London and Coney Island reports; part of the detours.

**Proposal**: one design, in this order.
1. One function answers where a crossover goes, what it saves and, if none fits, why. The search and the builder both use it (T-7751). It also gives the reasons T-6898 and T-6903 want. First step: its cost on the Seoul save, since stop clicks could slow down.
2. Every edit that changes where a line can run asks it, by the rule she already gave. 12-23: "if we need to add an auto crossover for the line to run, yeah of course we should add an auto crossover. if we don't need it / it
   doesnt save much time then we shouldn't. what would that consistent rule be?" 12-24: outside Edit stops only needed ones are laid. So drawing or adding track lays a crossover a line needs to run, and only offers one that
   saves over 20 s (T-7769, T-7406). Not a new question. Her 12-22 worry stays in view: "this crossover stuff seems like we are kinda creeping away from predictability".
3. Then T-7338 and T-7497, small once 1 exists. T-7497: ten lines in the surveyed saves needed it on 12-23.
- Apart from that, any time: T-7750, then T-7760 with T-7388, then T-7761.
- D1 and R33 may need new words. They go to her with the plan.

## Cause 2: tracks are joined by where they lie, never by direction (8 tasks)

**Read**
- `nearest_pairs` (`net/conns.rs:1793`, "by position, ways aside") pairs first with first. An up track can be joined to a down track, and no train passes there. She allowed such joints on 12-10; what is missing is saying so.
- An added track never joins a track that already has a join (`store_joins`, `net/conns.rs:745`), so one added between two passing loops stays loose at both ends (T-7434).
- The mark on an unusable joint skips stations (`node_unusable`, `compile.rs:1687`), so a dead joint at a platform shows nothing until T-7736 or T-7767 names it.
- Nothing may be cut within 5 m of a piece's end (`SPLIT_ROOM`, `net.rs:25`), a place the player can't see (T-6660).

**Explains**
- Tasks: T-7736 and T-7767 (name the joint, say what is missing), T-7434, T-7168, T-7446, T-7801, T-7418, T-6660.
- Complaints: "connected track judged as not joined", and what was left of "fake crossovers". Player groups B and C in `two-way-stations-2026-12-24.md` (up to 12 reports).

**Proposal**
- T-7736 and T-7767 stay as planned: the texts have her yes.
- T-7434 takes in T-7168. Her 12-25: the + needn't join anything there ("kinda on the plyaer"); what is left is the second single drawn by hand.
- T-6660 and T-7418 wait for T-7801.

## Cause 3: stops and waypoints are two things, and each kind of edit has its own path (9 tasks)

**Read**
- A stop sits in a run. A waypoint sits beside it with a hop number and a pair of stops, and is found again after each change (`Via.hop_idx`, `hop_vias` in `vias.rs`).
- `MidRun::UntilClosed` still names the waypoint as its own case.
- On loops a shift-click for one way does nothing (T-7256; from the task, not checked).

**Explains**
- Tasks: T-7727, T-7785, T-7782, T-7781, T-7783, T-7764, T-7256, T-7556, T-7793.
- Complaints: waypoints that vanish with the success sound, a picked platform being swapped for another. The closing of loops only in part.
- `one-stop-model-plan.md`: about 17 of 22 waypoint tasks since 11-30 came from this.

**Proposal**: the plan she already approved, in its order: T-7785, T-7727 C, B1, B2, then after 0.5.2 T-7782, T-7781, T-7783. T-7556 and T-7793 become one task (the "Unreachable stop" hover). T-7256 after T-7782.

## Cause 4: the page and the simulation each work out the same answer (6 tasks)

**Read**
- `matchRunRows` is gone: T-7749 landed 12-25 11:28 (4be6c9f4d) and only needs closing.
- By T-7746 and T-7745: the delete tool's stretches (T-7763), bus stop hovers (T-7748), the station tool's place (T-7802 building, T-7808 after it). I did not open each copy again.
- T-6187 (ghost on tight curves) is a suspect only; nobody has read its cause.

**Explains** the ghost box beside its track, the snaking and lagging ghost, and trains drawn off their track. The fixes for those each removed one copy.

**Proposal**: T-7763 next, then T-7748. T-7808 with T-7802. T-6187 needs one look on 8800 now that T-7617 changed how track is shaped; it may be gone.

## Cause 5: old saves and premade networks are repaired line by line (14 tasks)

**Read**
- `wasm/mend.rs`, `world/load.rs` and `wasm/saves.rs` are 2,064 lines together. T-7803 counts about 2,400 lines that only serve old saves.
- `old-saves-0.5.md`: 35 of 17,236 lines stop, all with a known cause, 30 named on the card. The landings after that count mended a few more.

**Tasks**: T-7287, T-7445, T-7469, T-7498, T-7506, T-7549, T-7554, T-7558, T-7570, T-7591 (counted under cause 1), T-7681, T-7757, T-7758, T-7803, T-6838.

**Proposal**: this is close to done and shouldn't grow. T-7681 (building) names a long detour on the line itself, which covers T-7445 and T-7558's thirteen lines without another load repair; check that all sixteen show, then close both. T-7570 joins T-7469 (one card).
T-7549 and T-7591 are one job, rebuilding the premade networks, after cause 1. T-7803 is decided only after T-7287, T-7757 and T-7758.

## Not a cause any more: how lines are drawn (4 tasks)

- The new drawing went to everyone in 0.5.1. Her words on 12-23: "i liek new line drawing i thinkits fine as is basically".
- T-7302 deletes the old one once 0.5.1 has been out a few days without a drawing problem. T-7747 goes in the same landing. Read: `placesOn` is still read in 11 app files, `shared_mid` still in `drawn.rs` and `polylines.rs`.
- T-7189 was measured on the old drawing on 12-19 (suspect: gone). Check it with T-7302.
- T-7107: at wide island platforms trains stand 3 to 5 px outside their line. On 12-23 she said trains on their track look fine and that goal could close (suspect she had this in mind too).

## Stations (5 tasks)

One length and one middle for all of a station's tracks: read in `platform_len` and `lengthen_op`. Behind T-7818 (being planned), T-6873 and T-6874 (held by her). T-7134 and T-7619 stand alone.

## Wishes and single faults (15 tasks)

T-4248, T-6172, T-6450, T-5456, T-6615, T-6334, T-6906, T-7125, T-7387, T-7405, T-7546, T-6212, T-5987, T-7806, T-6833. T-7546 (drawing onto track with a planned move) is the one a player runs into most: a flat refusal she said shouldn't be one.

## Not track (6 tasks)

T-7753, T-7754, T-7755, T-7756 (panels, money, upgrades, boardings), T-7739, T-7594 (track capacity). They belong on other lines. T-7739 has her yes and keeps its place in the queue.

## Already untrue or finished on master

| Task | Why | How sure |
|---|---|---|
| T-7749 trains on their line | landed 4be6c9f4d | read |
| T-7405 Make single and blueprint branches | the count-changing path and `single_refusal` were deleted in b3f9289af | read |
| T-7506 no loss dropped before 0.5.1 | 0.5.1 is out, the survey ran, each leftover has a row and its own task or cause | read in the list |
| T-7498 reorder stops of old lines | one candidate left (C13 L60); the list gives its cause as a junction with no link | read in the list |
| T-6903 terminal crossover that doesn't fit | half done: T-7766 says "A crossover is missing, so trains turn back on one platform." It doesn't say there is no room | read |
| T-5456 line variants | its 0.5 half came another way: loops both ways (T-6544, T-6545), terminals on several platforms (T-6542, E30) | archive only |
| T-6334 fewer rules | 104 rows, target 83. Its list of rows is from 12-15 and needs redoing | counted |

## Repeat entries

| Entry | Now |
|---|---|
| Ghost box off its track | her 12-08: alignment good |
| Track ghost lags | her 12-08: looks quite good, "preview is a lot smoother now" |
| Ghost bends and snakes | her 12-08: good |
| Friesenstrasse turnback | her 12-19: "friesnstrasse works" |
| Line widths; gaps; bare track between lines | new drawing, her 12-23 words above |
| Placed track moves; wrong track extended; fake crossovers | causes fixed (stored joins, clicked track). No word from her since. Fake crossovers was seen once more on 12-15 and never reproduced |
| Trains off track at end stations | T-6477, 12-19. Her 12-23: looks fine, may happen in rare cases |
| Island platform at a dead end; waypoint pop; exact stop redirect; loop closing | landed, no word from her found |
| Connected track judged not joined | T-7118 landed 12-19; what players still report is cause 2 |

Missing from the list and to be added: wavy track off a bundle by a station (12-23, T-7617; on 8800, not in the live game) and trains taking long detours (12-22 to 12-24).

## Proposed merges

| Into | Takes in |
|---|---|
| T-7751 (one answer for crossovers) | T-6898, T-6903, T-7406, T-7769, T-7338; T-7497 after it |
| T-7760 (one mark for a crossover) | T-7388 |
| T-7434 (doubling a single joins at both ends) | T-7168 |
| T-7556 (unreachable stop hover) | T-7793 |
| T-7302 (old drawing goes) | T-7747, T-7189 |
| T-7469 (card for every save) | T-7570 |
| T-7681 (the line names its detour) | T-7445, T-7558, once checked |
| T-7549 (premade networks) | T-7591 |
| T-6873 (platform lengths) | T-6874 |
| T-6838 (load checks) | T-6833 |

That folds 16 tasks. Proposed to go: T-7405, T-7506, T-7498, T-7446, T-7107. T-7446: on 12-22 she said the game adds no crossover there, and no plan is wanted. T-7749 closes as done.
81 becomes 59, of which 6 aren't track.

## Proposed order

1. What is building or planned now, unchanged: T-7801, T-7802, T-7681, T-7736, T-7764, T-7785, T-7806, T-7818, T-7727 C and B, T-7767.
2. Cause 1. The design can be written now; builds start after T-7727, which changes the same files (`turns.rs`, `platforms.rs`, `crossovers.rs`). T-7750 is small and can go first.
3. Cause 2: T-7434, then T-6660 and T-7418.
4. The waypoint work after 0.5.2: T-7782, T-7781, T-7783.
5. T-7302 in any gap from about 12-27, on its own files.
6. T-7546, then cause 4.
7. Cause 5, except T-7681. T-7469 waits only on her wording.
8. T-6334 (fewer rules), after 2 and 3 have settled their rows.
9. Wishes, and the held station work.

Why: cause 1 is behind most of what players still report about track, and has the most tasks. Cause 2 is next in reports. The waypoint work is already approved but needs T-7727 and the release first. Old saves convert once per player.
