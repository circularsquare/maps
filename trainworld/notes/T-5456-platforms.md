# T-5456: a loop at each end, and one system for platform choice

## For Anita

**A loop at each end.** Yes. Right click both ends and the line runs one lap through both loops. It starts One way; set it
to Both ways and trains go around each loop in both directions. From the code this works in 0.5 today; I haven't run it.
What's missing is even spacing on the shared middle, and the end loop fix can cover that. One loop both ways and the other
one way doesn't work yet: today that stops the line.

**Platform choice.** You were right to worry. My first version would have been annoying to extend to middle stations.
Better: every stop of a line says which platforms its trains may use. One, every platform there, or later a list you pick.
It's the same setting at an end and in the middle, and a train takes a free one when it arrives.

**For 0.5** I'd build one or every, at ends only. On an exact line you turn on "Any platform" on the last stop, and all its
platforms light up. With a terminal on double track, twice as many trains can turn there. Middle stations and picked lists
come later, with nothing to undo. It's also the cheapest way: about 4 hours.

**In the middle**, a second platform helps less than you'd expect. With normal 30 second stops the track fills up before
the platform does. It helps with long stops, trains reversing there, and lines coming together at one station.

## For agents
Read only, 2026-12-14; nothing run. Builds on notes/T-5456-design.md and Fable's notes/T-5456-check.md. Sim paths are under `trainworld/sim/src/track/`, app paths under
`trainworld/app/src/`. "Traced" is read in code; minutes are guesses.

## 1. A loop at each end
- **What it is (traced):** turning both ends gives one lap that never reverses, a **circle** set One way (`wasm/route_search.rs` `turn_data`, `lap_kind`;
  `a_barbell_turned_at_both_ends_runs_round_both_loops_stopping_at_every_pass`). It is no end loop (balloon), so E9 doesn't apply.
- **Both ways today (traced, no test does it):** the panel shows the switch, `set_line_one_way` fills run 1 with the stops reversed, and the router looks for lap 1 barred from lap 0's
  directions except on track lap 0 runs both ways (`mirror_of`), which is the middle. So each loop gets trains both ways around, and each stop in the middle is served four times a round:
  both ways, by both laps. Half the trains run each lap. It needs loops whose track runs both ways, single or double.
- **Missing: spacing in the middle.** Both laps leave the first stop together (`service/lattice.rs`, offset 0), so how far apart they are in the middle is luck. One rule covers circles, end
  loops and this: *at the first place both laps run the same way on the same track, lap 1 comes half a headway after lap 0; with no such place, they leave together as now.* If each loop
  takes the same time both ways around, one offset is right in both directions of the middle. Put it in S2, not "if it is an end loop". Riders' waits there need S3 (line and run compared,
  not line).
- **Missing: a test.** Add a barbell set both ways to S2.
- **One loop both ways, the other one way: no.** The switch is per line, and lap 1 is barred from repeating any direction lap 0 ran one way only. If one loop's track runs one way, choosing
  Both ways stops the line (`NoLapBack`, rule E26). To support it: let lap 1 repeat lap 0 on track that can only run that way, and keep lap 0's stop order there. The player would say which
  loop by making its track one way, with no new control. About 90 minutes; not proposed for 0.5.

## 2. Platform choice
**The split is right, with one more line.** Platform sets: same stops, same route, another platform. Variants: different stops, different trains, or a *different route*. The test is whether
a train can go back to the line's own track before the next stop. If it can't, it isn't a platform choice: that is the old parallel tracks case.

> **Invariant.** Each stop of each run stores which platforms of its station trains may use, once, with the stop. Everything else (ways in and out, who takes which) is worked out from it and
> the track when the line's service is built, and is never saved or undone.

**Stored form.** A stop (`runs.rs` `RunStop`) already has a platform (`place`) and who chose it (`Pin`). `Pin` gains a value:

- **Auto:** the game picks one and may move it (today). **Pinned:** the player's one platform (today).
- **Every** (0.5, ends): any platform there that serves the way the train arrives; one built later counts too. **These** (later): a list.

`place` stays as the stop's **own** platform: where the routed path goes, what timing, the ribbon and riders' positions use. In the save (`LRS1`), a new flag is followed by a count and that
many platforms, each as station node and platform; count 0 means every. 0.5 only writes 0 but reads a list, so "These" needs no new format.
**Does it hold?**
- **Exact lines:** a fresh stop is pinned on first run (`settle_auto`). Every must be left alone there, an exception to R48. This answers Fable's open point: an exact line can't hold an
  unpicked end today, so this value is needed.
- **One-way stops:** the side is fixed, the choice is among that side's platforms. Each run has its own stop record, so the two directions can differ.
- **Ends:** the arriving run holds the choice and the leaving run copies it (R22, `share_ends`), as now. On a both-ways end loop the two laps share the first stop's choice.
- **Platforms changed afterwards:** Every follows by itself. A list drops what is gone; its last one gone is today's pinned case. Splits and joins remap `place` already.
- **Stations joined from several pieces:** a platform is named with its node, so a list can span them. Every, in 0.5, means the tracks of the stop's own node, as an unpicked end does today.
### Ways in and out
- A **way** is a path for one platform: leave the line's own path before the station, stand, come back to it. At an end, a way in and a way out to the next run.
- **Who and when:** the router, once, when the line's service is built, from the own path as it stands. That already happens after any edit, undo or load touching the line, so there is no
  repair step and no second record. It sits on `Run` beside the stops. Per train would cost a search per train for the same answer.
- **Where:** it must leave after the previous stop and rejoin before the next, so two neighbouring choices never depend on each other. A platform with no such way isn't used; a listed one
  shows as lit but unused, with a reason. Every simply skips it. If the own platform has no path the line is broken, as today.
- **Crossovers:** only laid for a platform the player picks by name. Every uses the track that is there.
- **Fable's "small variant inside the line":** yes, but unlike the deleted twin it has no line, trains, rates or undo of its own, only a few track pieces per stop.
### What a middle choice gives
- **Platform:** dwell + 60 s a train: 40 an hour at 30 s. **Track:** 70 s + speed / 0.6: 34 an hour at 80 km/h, 25 at 160. So with one line or several on one track, the track is full first,
  and a second platform adds nothing until stops are longer than about 47 s (80 km/h) or 84 s (160 km/h).
- **It helps** with longer stops, a reversal partway (15 an hour on one platform), lines arriving on different tracks to one platform, and trains held for a faster one.
- **Counting a set:** `capacity.rs` `build_nodes` has one resource per station and track for stops, one per station for turns. Instead: one per *different set* used at a station, loaded by every
  train whose set lies inside it, with as many places as platforms (turns: at most half without a Terminal, E7). Today's rule is the set of one. Build S1 in this form.
- **Overtaking** (`overtake.rs` `passing_at`) must check that a way past stays free. Size it with the middle.
### How trains pick
- **First free, own platform on a tie**, by arrival, as `terminalBays.ts` does at ends. In turn would use the second one when it isn't needed and fixes a ratio.
- **Riders and spacing:** no change. Waits and transfers go by station, and it is one line at one headway. The crowd is drawn at the own platform and boards wherever the train stands.
- **Times:** every way is timed as the own one. Lie: a few seconds at low speed.
- **Drawn trains:** on their own way's track, by the simulation's path (T-6201). Today they slide sideways to the one platform beside.
- **Ribbon:** one, on the own path. Other ways get the thin strokes a Terminal's second platform has now.

## 3. What 0.5 builds
**Every at ends.** An unpicked end at a Terminal already does this, so the work is saying it on purpose and keeping it. For the player: the end stop's row in an exact line's list gets a
toggle, draft text "Any platform". On: every circle at that end is lit. Clicking a circle goes back to that one. Clicks elsewhere keep their meaning, so the design's question about a click
adding a platform falls away.

| # | Landing | Min | After |
|---|---|---|---|
| S1 | Turning counted by set of platforms (design section 2) | 75 | T-6537 |
| P1 | `Pin::Every` at ends: kept by routing and track edits, shared ends, save, copy to another game, undo | 85 | S1, T-6501 |
| P2 | The toggle, lit circles, advice on a full platform (T-6235), docs, wiki, one game run | 60 | P1, T-6515 |

220 minutes, about 4 hours with review. **Limits:** without a Terminal it adds no trains on double track (E7). With three or more platforms capacity counts them all but the map uses two, as
for unpicked ends today.
**Later, the middle:** ways worked out (2 landings, 160), trains choosing among any number (100), drawing (90), capacity for stopping trains (50), overtakes and crowds (110), panel and docs
(70): 580 minutes, about 11 hours with review. Picked lists add about 70. It also replaces the sideways slide at ends. Start after T-6201 and T-6477.

**What was annoying in my small way, and the fix**

| In the design | Trouble | Now |
|---|---|---|
| `end_plats`, a list on the line for its two ends | No place for a middle stop; a second form beside `place` | A value on the stop itself |
| Platforms of one node only | Joined stations would need a new save | Platforms named with their node |
| Turning counted per picked platform | Nothing for stopping trains | Counted by set |
| A click at an end adds, elsewhere moves | Two meanings for one click | A toggle on the stop |

## 4. The three forms
| | Terminals in 0.5 | Undone later | Gives |
|---|---|---|---|
| **(a) One or every, general form** | 220 min | **Nothing** | Every platform of a Terminal used |
| (b) Picked lists at ends | about 640 min: (a), plus ways, choosing, drawing, clicks | Nothing, if built as above; as in the design, the stored list and the click | Also 2 of 4 platforms, and 3 or more drawn right |
| (c) Variants | 720 min or more, and Fable thinks that is light | The most: once stops hold sets, variants made for platforms are a second way to say the same thing and need converting | Also the base for branches |

**(a) leaves the least to undo.** Two lines both on "any" at a 4 platform Terminal turn as many trains as two lines with 2 each, so a list buys order, not trains. Branches and short trips
still need variants whatever is picked here; nothing in (a) helps or blocks them except S1, which they reuse.

## 5. Other games, and what I looked at
- **Transport Fever 2:** a stop has one terminal, and a later update added alternative terminals for when it is busy (research/train-flow.md; players call it fragile). **NIMBY Rails:** a stop can
  have alternative platforms, and players found it confusing at ends (research/track-drawing-study.md). I'm not sure how either chooses in detail.
- **Simpler:** "let Auto mean every" needs no new value, but exact lines have no Auto after their first run. **More general:** a whole route chosen per train needs signals, which we don't have.

**Least sure of:** that the router's lean keeps an Every end's own platform still when nearby track changes; and the middle's 580 minutes, where overtakes could double their part.
