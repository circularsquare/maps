# A player's path signals, and what our trains do today

Track lead, 2027-01-02. Read in master's `app/src/map/trainGuard.ts` and T-8234's tree; nothing was run. Qiufen, Discord suggestions, 1588810192018219079 to 1588814481377464461. The two drawings aren't saved here and I haven't seen them.

**Asked:** a train reserves its path to the next place where it can stand without blocking anyone, as in OpenTTD, and brakes for it. Named as deadlocks: a train that turns back, and two flat crossings close together.

## Two crossings close together: half covered

- **Covered:** a train that would have to wait at the second crossing before its back clears the first stands short of the first (`holdAtConflicts`, `mustWait`; `docs/ui-map.md` "Waiting at flat crossings"). It looks far enough ahead for its own length.
  A train already on the first goes before the others at the second.
- **Not covered: a queue.** That look ahead knows only waits at crossings. A train that stops past the first crossing for anything else (the train ahead, single track, a full terminal, a platform) isn't foreseen: the spacing behind the train ahead is
  worked out after the crossings. So it can stop on the first crossing and block it. By reading this is real. How often it shows is not known.
- A wait at a crossing ends after 4 minutes, then the train goes through the other. So it is a block that clears, seldom a lasting deadlock.

## What T-8234 covers

The trains that turn back, and single track in general: a train goes in only where it can get out again. That is his rule for single track. 420 to 3 trains dropped in 1,000 random layouts, of single track only: no crossings in them.
**The 3 left and the queue over a crossing have one cause:** the guard knows who waits for what and who stands behind whom, but not both at once. One plan should hold both, so the crossing goes into T-8783:
a train doesn't go onto a crossing or single track unless it can stand clear past it, whatever it would be waiting for there.

**Count first**, about 60 minutes: the two player saves and Connor's, 40 game minutes: trains standing over a crossing while another waits for it, by what the standing one waits for. Nothing found: note it and leave crossings out of T-8783.

## The rest of the proposal

- **Braking for traffic is instant:** true, a held train is set to its place in one frame. Only looks. A plan of its own if Anita wants it.
- **Merges and crossings get faster:** no. Travel times come from the capacity calculation, never from the waits drawn on the map. Signals would change what you see and no figure.
- **Trains the same way no longer follow each other on two-way single track:** worse than today.
- **Ends turn into two-way track by themselves:** not needed for any of this.
- **A full signal system: no.** Hers 2026-10-09: "trains are functions of time, no signals for now". Hers 2026-11-03: waits at crossings only where the player looks closely. His main rule, don't go in unless you can get clear, needs no signals.

## Do trains pass through each other on single track? (Qiufen's posts of 02:40 and 02:55)

Read in code and docs on 2027-01-02, with T-8234's own figures; nothing new was run. The picture of 02:55 isn't saved here either.

- **In the timetable: yes, and it is meant to.** A departure isn't placed so that trains meet at a passing place. The capacity calculation counts them as if they were (`docs/track-and-service.md`, "Delay per train"),
  so trains an hour are right and ride times a little short: about 3 minutes a round trip in its own example.
- **On the map, on single track: no, at no zoom.** One train waits for the other (`holdOnSingles`). One that would be more than 20 minutes late is taken off the map, and comes back at a later departure. So what Qiufen takes for passing through
  is there **a train that vanishes**, after standing for up to 20 minutes of game time. Riders and money don't change.
- **On the map, at flat crossings: yes.** After 4 minutes of waiting, for a train already 8 minutes late, and always when zoomed out past zoom 14. Hers of 2026-11-03.

**How often trains vanish**

| Save | Trips | Master | With T-8234 |
|---|---|---|---|
| Connor's, 40 game minutes | 566 | 6 | 0 |
| The big save, 2,400 frames | 1,772 | 8 | 8 |

The big save's 8 are the same with both. Why they vanish wasn't looked at; by the code it can also be a faster train that can't get past a slower one going the same way.

**His 02:55 case** (a train goes in behind another that stands in the station ahead and doesn't go on) is the "can it stand clear past it" rule above, the one T-8234 leaves out. It needs no signals placed by the player: a train's timetable
says whether the one ahead goes on. Max Xiong is right that signals can't decide a fixed timetable; here the map only shows trains late against it.

**Added to the count above:** for each train that vanishes on those saves, what it waited for (single track, crossing, the train ahead, a full end). About 20 minutes more. It says whether T-8783 is worth P3 at all.

## The count (2027-01-02): close T-8783

**Crossings are not worth a rule, and no ring of trains turned up. What makes trains vanish is something else: trains going out of service with no free platform to end at.**

Run on T-8234's tree with trains held at crossings everywhere on the network, as if the player looked at all of it closely. Each run is 59 minutes of game time from the top of an hour, except Connor's: 40 minutes, from its own time.
The big save's hours are its busiest (8:00) and three where many trains go out of service or just have.

| Save, hour | Trips | Times a train stood over a crossing another waited for | Seconds of that | Vanished | Of those, going out of service |
|---|---|---|---|---|---|
| Connor's, 10:26 | 566 | 0 | 0 | 0 | 0 |
| Typical, 13:00 | 225 | 0 | 0 | 0 | 0 |
| Typical, 8:00 | 1,086 | 0 | 0 | 0 | 0 |
| Typical, 17:00 | 1,797 | 0 | 0 | 0 | 0 |
| Typical, 20:00 | 1,312 | 0 | 0 | 0 | 0 |
| Big, 8:00 | 7,466 | 118 | 5,034 | 10 | 0 |
| Big, 13:00 | 4,570 | 19 | 1,178 | 95 | 61 |
| Big, 17:00 | 1,772 | 3 | 145 | 50 | 48 |
| Big, 18:00 | 1,409 | 5 | 42 | 5 | 3 |

**What the standing train was waiting for, big save, all four hours (6,399 s):** its own stop 2,960 s and its own line end 1,822 s, because the platform itself lies over the crossing. A full end 1,183 s, a train ahead 241 s, another crossing 173 s, single track 18 s, not yet left 2 s.
So the rule "never onto a crossing unless it can stand clear past it" could touch about a quarter, 10 of 145 times, all on one save. The rest stands where the player put the platform.

**What the 160 vanished trains waited for (big save, four hours):** a full line end, or the queue behind it, 155. One was traced to single track, none to a crossing. So no ring of waits on these saves with T-8234 in.

**Doubts**

- Every run starts with all trains on time, so a jam that needs longer than that hour to build isn't seen.
- The tree's simulation was built just before its app code moved on: the page warned that the save format differs (142 against 143, and the list of fleet fields). Trips and track loaded with the usual numbers. Good enough for a count, not for figures.
- The big save's 8 in the table further up were 2,400 frames at another start; these numbers don't replace it.
- The script: `artifacts/trainworld/scratch/track-lead/t8783/count.js`, `day.js`, `place8.js`. Its check that it can see crossings: trains placed by the timetable alone overlap at a crossing 0 to 2 times an hour on the small saves (looked at every 5 s), 321 on the big one at 8:00.

## What does make them vanish: T-8797

**A train that goes out of service waits outside its line end for a platform that its own line's next train stands on.** When a line runs fewer trains than the hour before, the train that arrives finds another already waiting for the next departure, so it is the one to go out of service
(`Service::hand_over`, sim `track/service.rs`). The one waiting keeps the platform until it leaves, which can be over 20 minutes. The one arriving stands outside, others queue behind it, and after 20 minutes the map drops it.

| Save | Worst hours | Trains going out of service | Platform taken when they arrive | By their own line's next train | For over 20 minutes |
|---|---|---|---|---|---|
| Big | 11:00 to 13:00 | 1,474 | 1,149 | 836 | 120 |
| Big | 16:00 and 17:00 | 691 | 398 | 333 | 106 |
| Typical | 20:00 | 152 | 71 | 63 | 0 |

On the big save at 13:00 about 130 trains are held back at any moment, against 41 at 8:00 with more trains running. So it shows even where nothing vanishes: the typical save at 20:00 has 9 held, 2 at its rush hours.

**The likely mend:** swap the two. The train that arrives takes the next departure, and the one already waiting goes out of service as it comes in. The platform is free, the same trips run with as many trains, so no figure should change. It is one place, `hand_over`.
Read in the code, not tried. To settle in the plan: a train may arrive too late to be ready for that departure (then as today), a train moved by hand keeps its departure, and lines sharing a platform (22 of the 223 at 17:00 found another train going out of service there, 7 another line's).

**Left over, no task:** the big save at 8:00. 8 of its 10 wanted the same two platforms, which seven lines share (rows 51, 75, 87, 89, 90, 228, 229): on one of them the trains of that hour stand 136 minutes in all. The player runs more there than fits. Whether the capacity figures should say so wasn't looked at.
