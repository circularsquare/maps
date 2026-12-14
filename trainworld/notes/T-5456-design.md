# T-5456 design: line variants, terminals with several platforms, end loops both ways

## For Anita

You asked for two things in 0.5: a line that uses several platforms at its last station, and an end loop run both ways.
You also asked for line variants, several real lines shown as one, as the base for branches and short trips later.

I designed the variants fully. They are big: 17 hours or more of one agent's work for both things. Neither of the two needs
them. Branches and short trips do.

**End loops.** A circle line already runs two sets of trains, one each way around, and end loops can follow the same rule.
Old 0.4 games that had an end loop on Both ways get it back. Games saved in 0.5 load their end loops as One way, since the
game can't tell which ones you chose. Both ways sends half the trains each way around; it doesn't fit more trains on the line.
About 4 hours.

**Terminals.** Every stop says which platforms its trains may use. For 0.5 that's one, or every platform at that end. About
4 hours. The file T-5456-platforms.md explains it, with how middle stations would follow.

**The trade.** This gets 0.5 both things in about half the work. Part of the terminal work isn't reused for branches, so all
four things together cost about 3 hours more than starting with variants. I'd still do it this way.

## For agents
Read only, against master 694901340 (2026-12-14). Nothing was built, run or measured; what I only read is marked "read", estimates are estimates. Sim paths are under
`trainworld/sim/src/track/`, app paths under `trainworld/app/src/`.

## 1. The model
**Variants (V), her model.** A variant is an ordinary line in its own slot: own runs, route, trains, schedule, service. `LineData` gets one field, `variant_of: Option<u32>`, the id of the
line it shows as (its **lead**).

> **Invariant.** A variant's lead is a live line that is no variant itself. What the two share is stored on the lead alone; everything else each keeps. The player, and the app's main thread,
> only ever see leads.

| | Where |
|---|---|
| Shared, stored on the lead and read through `face(l)`; blank on the variant | name, bullet, colour, line group and its parents, list order, own fare multiple, distance-fare choice, which closed tracks it may use |
| Kept by each, set on all of them by one panel edit for now | train kind, cars, speed limit, stop time, turnaround, hours, trains or headways |
| Kept by each | stops, platforms, waypoints, path, return path, phases, moved trains, rates |
| Neither | upgrades: they belong to stations |

Keeping the lead's id means adding a variant changes nothing for code that doesn't know about variants (selection, hidden lines, fares by id, achievements). `Network::set_line` is the one
writer, so it blanks and checks the shared fields.
**What went before, and why this isn't it.** "Run line on parallel tracks" (T-3333, then T-4986; switch hidden 12-04 in T-5454, code deleted in 7bea119fc, 3,790 lines out) first kept a
hidden twin, then made its extra lines again at the end of every edit, undo and load, outside the undo history. Her 12-04 call: no "phantom service lines". Most of the sim half was that
remaking, with its rescaling and snapshots. Variants are stored, made by a click, undone by undo, never rebuilt. The other half, adding several lines up into one, is needed again and can be
read back from `7bea119fc^`.

### Other ways compared
| Way | Verdict |
|---|---|
| **A group id on ordinary lines** (today's line groups, `LineData::group`, with a "show as one" mark) | Copy, undo, delete and saves are done. But a group has no line that owns the shared fields, so name, color and fares are copied to each and kept in step; line ids seen by the player change meaning; groups are the player's own (they nest, dissolve at one member, have a panel), so every reader of groups must tell the two kinds apart; and the adding up, which is most of the cost, is the same. Loses. |
| **Several routes inside one line** | About 356 places read a line's two runs (counted in notes/T-4986.md). Loses. |
| **Variants remade from the lead** | What was deleted on 12-05. Loses. |
| **Trips taken in turn** | Turned down by Anita: forces one to one. |
| **For end loops only: two laps in one line (L)** | What circles do today (rule D3). **Wins for end loops**, below. |
| **For terminals only: the end stop holds several platforms (P)** | What an unpicked end at a Terminal does today. **Simpler for terminals**, below. |

**Why end loops should not be variants.** "The other way around" is a relation between two routes. As two lines, one line's route would depend on the other's and need repair whenever either
reroutes; with one or no station on the loop the reversed stop list is the same list, so the router would send both the same way. Inside one line the router already solves it: `net/cycle.rs`
`route_cycle_in` finds lap 0, then lap 1 barred from lap 0's directions (`mirror_of`), and already has the end-loop mode for lap 1. Only `line_runs_once` (`one_way || balloon()`, rule E9)
stops it. The setting is the stored `one_way` flag; which saves keep it is in section 8. A line with both a two-way loop and several platforms also stays simple.

**P, the small way for terminals.** *(Replaced 12-14 by notes/T-5456-platforms.md: the choice is stored on the stop, 0.5 builds one or every, and real ways to each platform come later. P as first written is kept as the record.)* Each end of a line keeps the platform it has plus `end_plats`, more platforms of that same station that the player lit.

> **Invariant.** A train turning at a line's end uses a platform the player picked there, whichever of them is free first.

This is today's Terminal rule (`capacity::turn_spreads`, and `terminalBays.ts`, which sends each train to the place that frees first) with the picked platforms in place of all of them. It is
not trips in turn: no ratio, any count of trains. One gap: capacity counts every platform of a Terminal, but the map only ever uses two, the arrival track and the one beside it (read:
`other_platform_slot`, and two places a group in `assignBays`). Three or more, or two apart, need the real routes. It can't do: platforms of another station record, different trains or
schedules per platform, branches, short trips.
**So is anything simpler than variants enough?** For the two 0.5 things, yes: L, and platform choice on the stop. For branches and short trips, no: they need different stops and their own headways, which only V gives
without touching the 356 places.

## 2. A fault to fix either way
**Two picked platforms at one station share one platform's turning room today** (read: `capacity.rs` `build_nodes` groups all turns by station node, and `turn_places` gives a picked turn 1
place). Two exact lines on the two platforms of a Terminal get 15 trains an hour between them, not 30. Without this fixed, neither V nor P gains a train.
Rule: every turn loads the station's pool (all platform tracks at a Terminal, half elsewhere: E7 unchanged), and a picked turn also loads its own platforms, one place each. Then one picked
platform is 15, two at a Terminal are 30, and two at a plain double-track station stay 15. Build it as one resource per different set of platforms used there (platforms file, section 2), so middle stops can use it later. Lie: unpicked turns don't count against a picked platform by name.
Second fault, for L: the same loop divides a line's turns at one station by how many it has there. That is right for a reversal partway (T-4178) and wrong for two laps that both end there,
which would count as one. Halve partway turns only. The map has the same fault: `terminalBays.ts` `nextOf` looks for a train's next trip on the other run, and `terminal_alt_ends` builds the second platform for run 0 only.

## 3. Readers (V), by owner
| Owner | Today | With variants |
|---|---|---|
| Routing, rerouting, track edits (`net/cycle.rs`, `world/reroute.rs`) | per line | No change: each variant is rerouted or marked broken alone |
| Auto platform choice (`platgoal.rs` `aimed_platform`) | leans away from platforms other lines use | Must not count its own variants, or they spread apart at middle stops and stop being one service there |
| Closed tracks (T-3973) | ticked lines by id | Ask for the lead's id |
| Capacity, timetable, overtakes, 90 s gap, moved trains | per line | No change but sections 2 and 4 |
| Boarding account (`boarding.rs`) | a queue per line and way | No change. Same lie as any two lines: a rider left behind waits for their own variant |
| Waits and route choice (`demand/kernel/search.rs`) | lines leaving one platform for one platform are one service with real gaps; others are pooled, whichever comes first | Right on shared track with no change. At the split terminal the platforms differ, so the pool assumes less even trains: variants of one line count as one platform at a shared station |
| **Riders who won't wait long** (`span.rs` `line_span`) | share of riders whose wait is short enough, from one line's departures | Must use all variants' departures at a stop. Else two variants at 40 minutes lose riders a train every 20 would keep |
| Changing trains | a change costs minutes, and a base fare as set | No change; a change between variants reads as a change on one line. Rare until branches |
| Demand packing, sums (`demandPack.ts`, `demandSums.ts`) | one row per line; `backOf` rows already fold into a parent by station | Add `variantOf` beside `backOf`, same fold |
| Money (`wasm/money.rs`, `kept.rs`, `clockMoney.ts`, `clockFares.ts`) | per line | Sum into the lead; fare multiple read by lead. Region and network totals don't change |
| Points, leaderboards, achievements (`pointsRules.ts`) | share of cost that fares cover, per line, at most 1 | Worked out on the sum, or a weak variant lowers the score. Right by itself once the sum comes first. No server change: the boards get totals |
| What the sim sends (`lines_info`, `line_trips`, `line_held`, `line_row_held`, `line_rows`, `line_upkeep`, `past_day`, delays, waits, crowding) | per line | Answer for the lead: add, or take the worse (held, crowding) |
| Clock worker to main thread (`stateRows*.ts`, `clockSnapshot.ts`, `clockPatchLines.ts`) | a row per line | Leads only, each with `variants` (path, stop places, id). A changed variant marks its lead changed. This boundary is why the 80 or so main-thread files reading `save.lines` mostly stay |
| Map lines, ribbons, speeds (`networkLines.ts`, `terminalLineStrokes.ts`) | a stroke and slot per line | Variants draw under the lead's id: one slot on shared track, own strokes where they part |
| Trains, picking, hiding, platform life (`rendererTrains.ts`, `pick.ts`, `rendererHidden.ts`, `stationLife.ts`) | train's line id | Map it to the lead |
| Schematic (`diagram/view.ts`), line list, search, station panel, badges | `save.lines` | No change in 0.5 (same stations). Branches need the union of stops |
| Line panel, stop list, numbers on platforms | one line | Lead's list; the end row lights every platform used |
| Schedule window, chart, departures board | one line, or a group | All variants' trains in one table, from `line_trips` |
| Alerts, trouble list | per line | One alert per lead, naming the place |
| Edits and undo (`clockEdits.ts`, about 35 that name a line) | one line | One batch, one undo. Stop edits: section 5. Settings: all variants. Delete: all. Moved or nudged train: its own variant |
| Copy line; copy to another game (`wasm/copy.rs`) | one record | Copies every variant with a new lead; the clip takes a line only if all its variants fit the pick |
| Saves | a block per late field | One new block of (variant, lead) pairs and a new save level, so older builds say "newer version" |
| Shared saves (`sharedSave.ts`); real network starts | whole save; lines as built | No change: the save is sent whole, and no start has variants |

**P's readers are few:** the click, the line record and save, `turn_places` and `end_places`, the sim's rows for the extra platforms, `terminalBays.ts`, the numbers on the circles, the
advice text. No sums anywhere. **L's readers** (corrected from the check): `line_runs_once` and its callers (`cycle.rs`, `paths.rs`, `runs.rs`, `vias.rs`, `wasm/lines.rs`, `wasm/vias.rs`, `wasm/mend.rs`), and the places that take an
end loop to have one run: `net/edit.rs:384` (empties run 1), `net/cycle.rs:220,228` (stores no return path), `net/validate.rs:42,749,828`, `wasm/lines.rs:936`, `wasm/crossovers.rs:1787-1818`,
`wasm/platforms.rs:175,538,999,1299`, `wasm/turns.rs:617`, `wasm/snapshot.rs:364,451`, `world/impact.rs:304,320`, `terminalBays.ts:388`. The panel already handles a loop's two halves (`loopHalves`).
An exact end loop lists lap 1's stops in run 1 as an exact circle does (`made`, R71); a stop both laps make on the stem the same way keeps one platform choice.

## 4. Even spacing
- **Today** lines sharing track are spaced by the game at each edit (`spacing.rs` `place`), one after another: two lines at one headway come out half apart, but a third takes a quarter, and
  a line keeps its place unless another is over 10% better.
- **V: the game sets it, nobody else.** After `place`, variants with equal headways are pinned: the k-th of n leaves k/n of a headway later, measured at the first stop they share, weekdays
  and weekends. Two at 10 minutes make 5. (The old `pin_share_phases` did this.)
- **Headway typed on the line:** H is what riders see. Each of n variants runs n x H.
- **Count typed on the line:** shared equally, rounded up, so the stepper moves by n (both-ways loops move by 2 today). With n trains or fewer, that many variants run one each, so 1 train at
  night stays 1. The cost: 5 trains become 6.
- **Trains or headways differ:** train length and kind change nothing here. For headways (branches later), nothing can make 10 and 15 even. Those keep today's spacing and the "Space trains
  evenly with other lines" option. Multiples such as 10 and 20 nest well.
- **Round trips differ by seconds** between platforms: counts then give headways a little apart, and the gap drifts within a period. Small at one station; at branches the player sets
  headways.
- **P needs nothing:** one line, one headway. **L needs a fix:** a loop's two runs leave the first stop at the same moment (read: `service/lattice.rs`, offset 0 for loops). On a circle they
  part at once; on an end loop both go up the same stem together, on live too. Rule (S2): at the first place both laps run the same way on the same track, lap 1 comes half a headway after lap 0; with no such place, together as now. It covers circles, end loops and a loop at each end, and exact daily trains (`service/lattice.rs:572`) too. `span/gaps.rs` and `even_classes` say one line's two runs
  "are not spaced against each other"; compare line and run instead of line, so riders on the stem get the halved wait.
- **Timetables (T-3346):** each variant is a line to it, so rows, weekends and later stages work per variant with the panel writing to all. Exact daily trains: leave them off for a line with
  variants until T-3346 decides.

## 5. How the player gets there
**Several platforms, starting from today.** The same clicks for V and P as first designed. For 0.5 the "Any platform" toggle in notes/T-5456-platforms.md takes their place:
1. Click the line, **Edit stops**.
2. Turn on **Use exact stops**, or **Pick platforms** at the bottom left.
3. Zoom in on the last station until each platform has its circle (from zoom 14.5).
4. Click the second platform. *Today* the stop moves there (rule R67). *New:* at a line's end, it lights up as well.
5. Click a lit platform to turn it off. The last lit one behaves as today.

Only the end stop changes: at middle stops a click still moves the stop, and the circle for the opposite direction still moves the end. If no track reaches the platform, the game lays the
crossover as it does for any stop click, or refuses with today's reason. Nobody sees the word variant.
*Behind it in V:* the click adds a line with the lead's runs and that end pinned elsewhere. Platforms at both ends pair up: the number of variants is the larger of the two. Later stop edits
run on the lead and are written to the others with their own end picks kept; a variant that can't follow refuses the click, and removing a stop always works (R35). Extending the line past
that station puts that end back on one platform. Turning off the lead's own platform gives the lead another variant's, so the line's id stays. "All variants stop at the same stations" lives
in this one edit function, not in the model, so branches drop it without a new model.
**Unpicked ends** at a Terminal already use every platform and stay as they are.
**The full-Terminal advice (T-6235)** follows from which thing is full: the picked platform, use another platform; the station without a Terminal, build one; with one, turn some trains
elsewhere (today's text). Draft text for her review: "Try: pick another platform here for this line".
**End loop:** Direction, **Both ways**, as on circles. It is greyed out only when one-way track stops it, with today's hover.

## 6. What the player will see
1. **End loops.** Pick an end loop line, click Both ways: half the trains go around each way and take turns on the shared stretch. The train stepper moves by 2, as on a circle. Riders at
  loop stations can board in either direction.
2. **Terminals.** On an exact line, the last stop's row has "Any platform": on, every platform there is lit and trains take a free one. The line list, color, name, riders, profit and schedule
  still show one line.
3. **Capacity.** At a Terminal on double track, "Any platform" turns 30 trains an hour where one platform turns 15. Both ways on an end loop adds no capacity on the shared stretch or at the first stop. Two different lines on two picked platforms also get 30 between them; today they get 15.
4. **Alerts.** When one picked platform is full, the advice is to allow any platform, where today it says to build a terminal.

**Not asked for**
- End loops saved in 0.5 load as One way, and new end loops start One way, however they were closed. Fine?
- Two separate lines on two picked platforms at a Terminal also turn more trains. Fine?
- Variants only: is it fine that trains go up by 2 on a line with 2 platforms?

## 7. Cost on a big save (from the code)
- **No line uses it:** V costs one lookup per line where shared fields are read. P and L cost one test per line built.
- **V, per extra variant: what one more ordinary line costs** there, as if the player had copied it. Edit: its route is searched again on each stop edit (the slot search runs once, on the
  lead), it joins the settle of its track, and it has its own spacing, gaps and account. Hover previews run the lead only. Solve: two route nodes a stop in every search over its zone.
  Memory: one more set of profiles, trips, account and sample rows. Variants share all their track, so they always settle together.
- **P:** one short route search per extra platform when the line is built, plus its rows. Nothing in the solve.
- **L:** the second lap is searched, as on live and on circles; capacity, account and solve already have room for run 1.

## 8. Old saves
- **Saves from before 0.5** (by save level): an end loop keeps its setting. Both ways runs both ways again, trains split as then.
- **Saves written by 0.5:** end loops load as One way. Closing the stop list in 0.5 sets the loop kind and never the way (`net/cycle.rs:186-203`; only the turn tool sets One way), so the flag can't say who
  chose it. A 0.4 game already saved again in 0.5 loses its setting too. From the new save level on, the flag counts, and every new end loop starts One way.
- **Loop track that only goes around one way:** One way on load, as circles are (R76). Without it lap 1 fails the whole line (`net/cycle.rs:1127`), so this step is part of S2.
- **Settled rates** of these lines are dropped on load, so trains settle for two laps. Parallel-track saves (`LTW1`, `LTW2`) keep loading as one plain line.

## 9. Landings
Minutes are one agent's, guessed from similar work (T-5001, adding shares up in the sim, took 73; T-3970 took 42). Add about 15% for review fixes. Each leaves master working.

**Small way (recommended for 0.5)**

| # | Landing | Files | Test | Min | Starts |
|---|---|---|---|---|---|
| S1 | Turning counted by set of platforms; partway halving fixed | `capacity.rs`, `service.rs`; rules E7, E30 | two exact lines on two platforms of a Terminal get 30; one gets 15; plain double 15 | 75 | after T-6537 |
| S2 | End loops run both laps, half a headway apart; switch; load rule | section 3's list, `service/lattice.rs`, `LineInspector.tsx`; E9 | flip `t5667_both_ways_balloon...`; one-way loop track; a 0.4.7 and a 0.5 save; a loop at each end both ways | 150 | after S1, T-6501 |
| S3 | Riders on the stem wait for either lap | `span/gaps.rs`, `demand/kernel/search.rs`; check `span.rs` and boarding queues | wait halves on the stem; circles to the bit | 45 | after S2 |
| P1, P2 | Platform choice at ends, one or every | notes/T-5456-platforms.md | there | 145 | after S1, T-6501, T-6515 |

415 minutes, about 480 (8 hours) with review: loops 195 (S2, S3), terminals 220 (S1, P1, P2). P1 can run beside S2 if one writer holds `runs.rs` at a time. The first version's S4 to S6 (picked lists by real
routes, 225 minutes) were too light; the platforms file sizes them again.

**Variants**

| # | Landing | Files | Min | Starts |
|---|---|---|---|---|
| V1 | The field, `face()`, the invariant, delete, undo, copy, save | `net.rs`, `net/edit.rs`, `net/store.rs`, `wasm/copy.rs`, `save/` | 85 | any time after T-6501 |
| V2 | Counts and headways shared out, pinned phases | `spacing.rs`, `world/load.rs`, `world/settle.rs`, `wasm/schedule.rs` | 85 | V1 |
| V3 | Sim answers add up a line's variants | `wasm/service.rs`, `money.rs`, `kept.rs`, `snapshot.rs`, `crowding.rs` | 75 | V1, T-6537 |
| V4 | Waits: split terminal, riders who won't wait long, platform lean | `span.rs`, `platgoal.rs`, `demandPack.ts`, kernel | 80 | V1 |
| V5 | Worker sums: demand, day, fares, points | `demandSums.ts`, `clockMoney.ts`, `clockFares.ts` | 75 | V3 |
| V6 | Main thread sees leads only; map, trains, picking | `stateRows*.ts`, `clockSnapshot.ts`, `networkLines.ts`, `pick.ts` | 85 | V5, T-6201 |
| V7 | The click at an end; stop edits on every variant | `wasm/platforms.rs`, `wasm/lines.rs` | 90 | V2, V6 |
| V8 | Panel, schedule, advice, docs, wiki | `LineInspector.tsx`, `schedule.tsx`, `capacityKinds.ts` | 70 | V7 |

V1 to V8 is 645 minutes. With S1 and the loops (S2, S3): 915, about 1,050 with review, 17 and a half hours; the check thinks that is light. V1 to V6 show the player nothing. **I think that is too big for 0.5**
with the beta out and these files this busy. If branches come after the small way, V1 to V6 (485 minutes) stand as written, and V7 becomes the branch editor, not designed here. Not reused then: P1 and P2, 145.
**Clashes.** T-6537: `capacity.rs`, `service.rs`, `service/build.rs`, `lines_info`, `balloon_tests.rs`, and all length and cost readers; land it first. T-6201: `networkLines.ts`,
`clockMain.ts`, `wasm/polylines.rs`, `rendererTrains.ts`; before V6. T-6477 (after T-6201) wants the guessed slide to a Terminal's second platform gone: the platforms file's ways do that, later. T-6515: `wasm/lines.rs`, `stopMarkers.ts`, `LineInspector.tsx`, `clockClient.ts`, `en.json`; before P2. T-6501: `world/reroute.rs`, `world/load.rs`, `wasm/mend.rs`,
`wasm/copy.rs`; before S2, V1. T-6533: `clockEdits.ts`, `protocolEdits.ts`, `en.json`, small.

## 10. Risks, calls, doubts
**For Anita**
1. Small way for 0.5, with variants when branches come, or variants now? *Small way.* Half the work now, about 3 hours more over all four things.
2. Is "one platform or every platform" enough at a line's last station for 0.5, with picking exactly which ones later? *Yes.* If not, see form (b) in the platforms file.
**Decided here, to tell her:** end loops are not variants; 0.4 Both ways settings take effect again, 0.5 ones don't (section 8). An end loop keeps two sets of trains, as on live; one set alternating laps would be trips in turn, which she turned down.
**Risks**
- S1 lets some full stations turn more trains, so figures move where two lines have picked platforms at one station.
- V: a missed reader shows half a line's riders or trains, and nothing fails. The old fold's file list (7bea119fc) is the checklist.
- L: more one-run places may exist than the check and I found.
**Least sure of**
- S2's size, and whether `span.rs` and the boarding queues need a change for two laps on the stem (suspected by the check, not traced).
- The schematic with two laps on one stem: no change expected, not traced.
