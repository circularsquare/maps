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
