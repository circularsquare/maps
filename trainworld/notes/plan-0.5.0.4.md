# Plan: beta 0.5.0.4, track rework, edit speed and fewer rules

Kept by the trainworld orchestrator; rewritten in place as things land. Last updated 2026-12-16 about 14:00 by orchestrator 12.
0.5.0.3 shipped to the beta 12-15 ~09:30 (notes/plan-0.5.0.3.md). The live game is still 0.4.7.4.

## The aim for 0.5.0.4

0.5.0.4 is the next beta, not 0.5 replacing live (her 12-17: "i dont wanna merge until beta has been out for a bit in a state thats good enough where people aren't really complaining much"). Her speed call (12-17): she judges edit speed by feel on 8800 against live; if it feels fine, speed is fine.

Her goals in GOALS.md, track and performance first (her 12-15: "stay focused, finish track rework and edit speed before other
goals"). Track goes where the player clicks and nothing already placed moves (Track 1-7). Fewer track rules, because the game
handles more cases the same way (Track 8). A station is refused only in the listed cases (Track 9). The wait after an edit
grows with what the edit touches, not the save (Performance 1). Publishing waits for her yes.

## Where it stands

Most of the track-rule removals and the first edit-speed cuts landed 12-15 and 12-16. 47 raw changelog items are waiting
(mostly track, plus schematic, scheduling and performance). Track work runs 2-3 tasks at once (her 12-16 evening). Three are
running now.

| Task | What it does for players | Where it stands |
|---|---|---|
| T-6702 | Track code sees a planned branch as a junction (landing 9b of the T-6564 plan) | Running; lands first |
| T-6705 | No line runs past its last stop to turn back | Diagnosis running; lands after her OK on ask a-2026-12-16-30 and after T-6702 |
| T-6723 | Edits on big old saves calculate trips in fewer rounds | Full test run, then T-6603 (old World Sandbox save loads as fast as before) is judged |
| T-4442 | Later clicks on her Asia save under 100 ms (318-1300 ms on 12-15) | Plan being written (suspect commit 42ada2a77); then plan check and launch |
| T-6269 | First map time against v0.4.7.2 | Waits on the browser bench |
| T-6564 (9c on) | Branches leave built track whole | 9a1, 9a2 (T-6710) landed; 9b running; 9c next |
| T-6565, T-6566, T-6567 | Crossovers, unbuilt stations, Construct and New line use the change set | After T-6564 |
| T-6661 (L3) | Stations across a change in track count | L1a landed; L1 (T-6727), L2 (T-6728) landed; L3 is T-6729, needs a start |
| T-6737 | Station platforms drawn clear of tracks narrowing beside them | Needs a plan |
| T-6718, T-6612 | A single drawn onto wider track joins every track; adding a track beside a single keeps every join | Queued on her R66 yes |
| T-6483 | One rule for which track was clicked | P3, after the others |
| Second rule pass | About 15 more rules to drop for Track 8 | Once the above land |

Landed since 12-15 (all in the changelog): T-6578, T-6579, T-6544, T-6624, T-6562 (ghost and clicks about 3x and 40% faster
on a big save), T-6563, T-6673, T-6657 (about 80 ms off each track click with broken lines), T-6664 (rules page 120 -> 117 rows),
T-6580, T-6610, T-6611, T-6666, T-6667 (E28), T-6669, T-6670, T-6671, T-6672, T-6674 (Passing tracks run Add a track),
T-6668 (ring repair and R76 gone; its leftover D6 work is in T-6705), T-6738 (NYC and Tokyo maps load faster), T-6727,
T-6728, T-6722, T-6710, T-6736, T-6717, T-6689, T-6570, T-6534, T-6482, T-6486, T-6487, T-6495 L1, T-6661 L1a, T-5951,
T-6617, T-6701, T-6176. Closed with no code: T-6665 (not worth it after two design rounds).

Not in 0.5.0.4 unless she says: T-6660, T-4248, T-6318, T-6531 and T-6532 follow-ons beyond what landed, T-6545, T-6491, T-6366
(paused). Long-trip work (T-6716, T-6730, T-6732, T-6733, T-6740, T-6741, T-6742) runs on the world-data side, not in this release.

## Before publishing

- Land T-6702, T-6705 (after her OK) and T-6723, and judge T-6603.
- The NYC figure diff, one run on her real NYC save, covering the landings listed under "Owed" in notes/handoff.md.
- Browser benches: T-6738 (pre-6738 against T-6738 on NYC and Tokyo) and T-6269 (v0.4.7.2 against T-6738 on NYC, first map).
  The distribution builds are in progress; a Sonnet bench builder runs them.
- The release perf_bench on the three saves (her Asia save's clicks among them).
- A release branch, changelog and translations on it, new strings OK'd by her, one light smoke run, her test of 8800
  (pairs 102-106% thicker than one line, passing tracks at a Paulstrasse-like station, Guro lines on their tracks), her yes.
  Steps: the `publish` skill; timings: notes/release-timings.md. 8800 is behind master; rebuild it after this round.

## After 0.5.0.4

Finish the T-6564 stages and T-6565 to T-6567, then T-6729 and T-6737, the second rule pass, and the Asia click slowdown if
T-4442 doesn't close it. Then the beta exit conditions (docs/orchestrator/track.md "Scope"), and branches and short trips on
the same plumbing.
