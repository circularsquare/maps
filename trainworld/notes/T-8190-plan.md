# T-8190 plan: an exception to a refusal lets through only its own case

**Call made mid-build, 12-28 23:42 (orchestrator, to t8190):** Go on: find why t8186_a_ramp_beside_a_junction_clears_what_it_crosses fails at world/history.rs:1501 (kept rise 27, whole rise 0). First run that one test in the tree as it was before your change (keep your diff as a patch in scratch, take reroute.rs back with it, run, put it back): does it pass there? If it does, the likely cause is that a Construct which is now refused, or one that asks the new piece check, leaves the kept heights changed (a trial that isn't put back) or reads them before they are laid again; read what the check at 1501 compares and which step wrote the 27. Fix it at that cause, never by leaving the case out of the check. Then the four planned cases, the track tests by filter, one full run with agent_cargo.py test --full, gates. If the cause turns out to be a fault master has without your change, stop with the shortest scene that shows it. Report as before, Fate: done or what is left.

**Call made mid-build, 12-29 00:14 (orchestrator, to t8190):** Neon passes it, Opus finds two things (artifacts/trainworld/review/t8190-opus.md), both to do: (1) the new 14-line match is a second list with a default that excuses: faults at a joint (NodeHeading, JoinsOwnOnly) still pass. Take Opus's simpler way: one function beside Issue that names the pieces and stations a fault is about, used here and by history.rs new_faults_rechecked, and by wasm/copy.rs named and wasm/rebuild.rs if they ask the same question; no catch-all arm, so that a new fault doesn't compile until it says what it names. Then one question: was what it names constructed before? A joint compares its constructed ends. (2) docs/track-and-service.md 3197-3199: one sentence that a blueprint's own faults do stop its Construct. Also its small test points: a validate assertion that the built cases have their fault before the edit, and a row for a joint. The known hole in the plan's note gets its wider wording (his 5). The gate for the full suite is open now: run it, then gates. Fate: done.

**Call made mid-build, 12-29 00:52 (orchestrator, to t8190):** Opus's second look (artifacts/trainworld/review/t8190-opus2.md): both earlier points settled, one new wrong refusal, to mend: a line's own fault must not stop Construct (reroute.rs 761: Self::Line counts as constructed by this edit). A planned line on a track set one way is broken already, drawing allows it, so Construct all must build it and leave the line broken. Put Self::Line with the kinds that return 0, and add one row: that case constructs, and the line is still broken. Also his note, since it is one condition: for NodeHeading compare the piece, and count the joint's ends only when there is no piece, so that a clean third branch at an old bad joint can be constructed; a row if the fixture is cheap. Then the track tests of the touched files and the gates; no full run here, the landing's stack runs it. Fate: done.

By the track lead, 12-28, from the scan (`T-8190-scan.md`) and Neon's list of 12 (`T-8190-list.md`). [M] = measured by the scan or by me on copies of the same 59 saves, [R] = read on master, [I] = inferred. One small landing, and one addition to T-8179's landing 1. Astra can build it. Checked 12-28 (`T-8190-check.md`, pass with fixes); the version it read had a second landing, dropped below.

**Hers, 12-28:** "we should never be stopping refusing by just like overriding all refusals. thats ridiculous."

## The rule
An exception takes away one fault, the one it was made for, at its place and height. Track being constructed keeps no fault its blueprint had. Where an exception lets through more than its case today, it is closed below when no save shows harm from it.

## What the scan's findings are
| Finding | What it is | What happens |
|---|---|---|
| Corners on straight track (912 rows) | The center lines are smooth, only the rails bend [M]. Nearly all are old saves' own ramps kept at conversion: about 6 degrees at old high speed stations, hard to see, and 14 pieces in four old games that bend sharply, up to 47 degrees (Sao Paulo's red line). Nothing laid today makes them [R: only conversion writes `Shape::Linear`] | Stays: placed track isn't moved on opening (goal Track 1). They go when T-7619 is taken up, which she set aside 12-24 |
| Two bends of 31 degrees in the newest big game (New York, saved on 0.5.2) | **A fault of its own.** 83rd St holds its two tracks apart up to the midpoint to the next station, and White Oak Court has already closed up, so both rails jump 3 m. The other is at Queens Plaza, on a loop. 2 places in about 2,000 stations with moved tracks [M] | Goes to T-8179's landing 1, where both sides of a gap are to decide alike: see below |
| Shapes 3 and 4: track inside a platform | A drawn track is checked where it **crosses** a platform's own track, never where it runs along inside the platform [R: `validate`]. So it isn't exceptions 3 and 4 that let it through, they only matter when the station is laid second | Closed, reasons under "Dropped" |
| Blueprints' faults (0 of 1,617 pieces) | Construct still lets every kind through except curves and crossings | **The landing** |
| Rails less than a level apart (486 rows) | In the New York game whole tracks cross beside a junction at 13 places, and 11 of those junctions have the flyover, so trains don't wait [M]. The rest cross with one rail 1 to 4 m down, 25 to 60 m from their junction, which counts them as crossing on its level | Closed. The other two are like Tong Mi (34th Street-Hudson Yards p27+p299, Neptune Avenue p1107+p1110): the junction counts them as crossing though one dips under. Open it again when a player meets one |
| Tracks closer than 3.5 m (1,823 rows) | Mostly junctions still parting; the rest drawn that way by hand, about 2 m apart, hard to see | Closed |
| Station curves a little too tight (131 rows) | A smooth curve of 17 to 23 m for 25, or 34 for 50; hard to see | Closed: exceptions 6 and 11. Refusing them would refuse stations players have |
| 7 | A crossing 15 m from the joint was refused when drawn | Closed |
| 8 | On purpose (`T-8192-plan.md` call 8) | Closed |
| 9, 10, 12 | No finding a player could see | Closed |

## The landing: Construct refuses every fault that drawing refuses
**Change**, `world/reroute.rs`:
1. `same_fault`'s `kept`: the last arm (`_ => true`) goes, and what crossings have today (`now.built == 0 || was > 0`) holds for every kind but `Geom`, which keeps its own.
2. A fault at a station names no piece, so `([], []) => true` excuses it. `faults` also notes whether the station is constructed; one constructed by this edit keeps none.
3. `is_too_close` stays only where `faults` follows joins.

Undo, redo and loading are not checked today and stay so. A built fault stays and blocks nothing near it.

**What the player sees:** nothing in any save we have. If a blueprint ever holds something that can't be built (after an update changes the water map, say), Construct says why and builds nothing, where today it builds it.

**Check:** in the test that covers T-8186's Construct refusal, a row each for ground track over water and for a station whose platform another track crosses, laid without checks as a blueprint: Construct refuses. The same two already constructed: an edit beside them is accepted. The first two must fail on master.

**Known hole, left:** a station's fault doesn't name the track that causes it, so blueprint track across a platform that is already constructed is still excused. Drawing refuses that blueprint, and none of the 1,617 pieces has it. Reopen if one turns up.

## Dropped: refusing track that runs along inside a platform (shapes 3 and 4)
- **Nobody has built it, as far as the saves show.** The scan has 23 places where a rail is under 3.5 m from a platform's track. 15 are in the two recent games. I drew eight stations there (`artifacts/trainworld/scratch/track-lead/e134.png`) [M]: four are branches that join at the platform's end, which must stay allowed, and four (Dongmak-ro, Gurodong-ro, Bleecker St, Old Downtown) are a second double track drawn alongside at ordinary spacing, 1.4 to 3.4 m off at the closest and hard to see. The other recent ones carry the same shared joint mark in the scan (not drawn). The 8 in the two older games weren't drawn either.
- **A refusal would hit those two ordinary shapes first**, and the check found it needs changes in six places of the edit path (the parting rule, sketches, planned moves, the grid's cell edges, station lookup, the order against the pushes).
- **Exception 5** (a planned branch under a platform): Construct refuses it [R, Neon], so nothing wrong gets built, and no save has one.
- **Reopen when** a player reports track through a platform, or a save has it. Goal Track 4 ("it intersects with a platform") holds for track that crosses a platform, and not for track that runs along inside one.

## For T-8179's landing 1: a gap between two stations where only one side closes
In `boston-3jez86gn` (piece 1614) 83rd St (node 1927) holds its push open to the midpoint (`Return::Open`) and White Oak Court (node 1989) closes before it, so the rails jump 3 m. Which edit left it isn't known, so T-8179 curing it is a guess [I]. Its text is in `T-8179-plan2.md`.

## Deletes
One arm of `same_fault`.

## Not asked for
Nothing.

## Production files
trainworld/sim/src/track/world/reroute.rs#faults#same_fault#Fault

## Verdict
VERDICT: simplest (one arm goes; no rule row, no string)
derived state: none
visible: nothing in any save we have
goals: none further away; Track 1 kept, since nothing built moves
