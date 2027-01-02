# T-8234 plan, second version: trains on single track don't trap each other, and a late turn keeps a minute

Track lead, 2027-01-01, read from master 5fed04d52. Nothing was built or run. Checked: pass with fixes (`T-8234-check.md`), all worked in. The version of 12-29 failed; it is in git.
Two faults, one landing: both are in `app/src/map/trainGuard.ts`, both are drawing only, and a player (Qiufen, Discord 01-01) met them together.
The second is a new fault; give it its own id beside T-8234 if you want one.

## The reports

- Qiufen's picture 2 (`artifacts/trainworld/feedback/discord/bug-reports/1588716898638372864-2-bug2.png`): a single track switchback. One train stands in
  the stub and needs the track a second train is standing on; the second needs the stub. "Often ends in a deadlock." No save. This is the first
  player report; the task waited for one.
- Connor, 0.5.1.1, Discord 1586381441921450046 (pictures) and 1586381753667428384 (save `trainsworld-boston-2-day-1103.save`, same folder): at Braintree, where a single
  track splits in two, a train on the stem and one on each branch stand nose to nose "for good". No turn back there: a plain branch traps trains the same way. The stem is
  entered while the train on the branch it leads to needs the stem. The rule below covers it. This is the save T-8234 waited for; nobody has opened it yet.
- Same message: the turnaround is ignored when the train is late.

## Causes, read in code

1. `holdOnSingles` grants each stretch alone. The sim cuts stretches at every junction and reversal, so a switchback is three to five stretches in a row
   with nowhere to pass between them. A train may enter the first while another stands on a later one and needs the first to get out.
   Both then wait until the 20 minute limit drops one.
2. Last loop of `update` (T-2199): once a held train is free and stands still, its lag is set to what is left of the stand, down to nothing. T-2199 meant a wait
   the timetable added at a merge. It cuts every stand, a turn's 180 s too, so a train over 3 minutes late reverses at once. R28 says at least 60 s.

## The rule

**A train doesn't enter single track while another train there has any of the same track to take the other way before it can stand clear.** (Wider than first
planned: see "Changed while building".)
**A late train turning back still stands 60 s (R28 as written).**
Track rules: 0 added, 0 removed, 0 rewritten (R61 and R28 already say it). Goals: none less true. Drawing only: no figure, route, width, price or save changes.

## Change 1: the trap test, in `holdOnSingles`

(Rewritten after a check on 01-01: a trapped train gets no slot at all, where the first draft gave it one worked out ahead, which locked both trains.)

**Chain.** From stretch `q` of a row, the stretches a train takes before it can stand clear of single track: `q`, then each next one while the gap between the
end of one and the start of the next is under the train's own length. Each has its way over the stretch (`BOTH_WAYS` is opposite to everything).
That length is how a passing place is told from a plain junction. A junction or reversal has gap 0; a crossover leg, a short throat or a loop
shorter than the train has a gap the train doesn't fit in, and stays in the chain. It needs nothing new from the sim.

**Inside and holding.** A train is inside a chain from entering its first stretch until it is clear of the last. Inside, it holds the stretch it entered last, also while it crosses a
gap to the next. Work this out from the train's whole chain and its times (past the start of the first stretch, and not yet `SINGLE_AFTER_S` past the end of the last), never
from the `on` of one stretch: a train standing at a stop inside the chain, or crossing a short gap, is on none, and its past stretch is skipped. A train let in this frame is inside. A train due and waiting outside counts as holding the stretch it waits for, but only for trains due after it: without this
a steady stream the other way could keep it waiting for ever.

**Trap.** Train c, outside and due onto stretch Y, is trapped while some train d holds a stretch X that c's chain takes the other way, and d's chain from X on takes Y the other way.
- A trapped train gets **no grant this frame**: it stands where it waits for single track today and its lag grows by the frame. It is asked again next frame. No release time is worked out, so
  nothing is reserved ahead of d, and d's own ask for Y finds it free.
- A train inside is never tested: waiting in there helps nobody.
- Everything else is today's: asks on a stretch in order of when they were first due (`singleWaitFrom`, else their `A`), grants, `SINGLE_AFTER_S`, same way following, the 20 minute limit.
  Trains inside get no priority: that would bring back the check's example below.
- The test runs for every train that is due, also where its stretch has one train or one way registered: d is often registered only on another stretch of its chain. The early `continue`s for
  such stretches stay for the grant loop alone. So the trap test is a pass of its own before that loop, over the candidates in order of due time, and takes trapped asks out of it.
- `singleWaitRes` records Y, `singleWaitFrom` when it was first due, as today.
- Only trains due now are tested, never asks still ahead. The 20 minute limit is looked at first, as in the grant loop: a train it drops holds nothing. A trapped train gets all the book keeping a train held in
  the grant loop gets (`singleHeld`, `singleWait`, lag, `gapped`, the times and place after it); share that code, don't copy it.

**The check's example of 12-29 stays as it is.** A to J to C against C to J to B: the first train holds A-J, which the second never needs, so there is no trap. The second goes first and the
first waits 15 s at J, as on master. Only circular cases wait longer. Three trains in a ring of waits aren't caught, nor two already trapped after a clock jump; the limit stays for them.

**Added while building (accepted by the orchestrator): a train keeps its place until it is on the stretch.** On master a train let go
forgot since when it had waited before it had moved 1 m, which takes several frames from a stop. A train waiting at the other end then
came first, and the two swapped turns until the 20 minute limit. Now `singleWaitFrom` is kept while the train is due and not yet on the
stretch. Probe, one plain stretch with four trains, two from each end: master drops 2 of 4; with this all four arrive, 65, 129 and
203 s late after the first. Three from C against one from A at a switchback: master drops 1 of 4, now none.

**Changed while building (accepted by the orchestrator): the trap test asks about every stretch, not the first.** Train c waits outside while
some train d, there or waiting since before it, has any stretch of c's chain to take the other way before it can stand clear. Why: with the
rule above, Connor's own save still trapped two trains. Each was let in because neither needed the other's first stretch, and they met
further in. Dropped trains on his save go from 1 to 0, in 1,000 random layouts from 24 to 3, and delay there from 74 to 58 hours. It is one line in
`against` and no state. So the check's example of 12-29 no longer stays as it is: the first train waits at A until the second is off J-C, and its
expected result went from under 30 s to under 120 s. Accepted with it: more layouts wait a little longer than on master (176 of 1,000,
against 92). It also covers two trains on branches at each end of a shared middle. Trains already inside are still not tested. Figures in `T-8234.md`.

## Change 2: the late turn, in `update`'s last loop

A turn's stand is the one phase whose start lies past where the phase before it ends (`Run::jump`, always over 1 m: every reversal stands half a train short of its node).
For such a stand, the lag is cut no further than leaves `TURN_MIN_S * (1 + LAG_DECAY)` seconds of it: while it stands the train makes up 0.3 s a second, so 78 s of timetable are 60 s on the map.
A turn already shorter than that isn't cut at all. Every other stand is cut as today, so T-2199's queue at a merge stays mended.
- `TURN_MIN_S` is sim's (`params.rs`). Check how the app reads other sim constants and use that; a second copy of 60 only if there is none.
- **Left, on purpose:** an ordinary stop is also cut. The app can't tell a stop's own time from a wait added to it, both are one stand. No player has named it.
- Turns at a line's end aren't touched: they are the gap between two trips, and lateness passes on whole.

## Readers

| Thing | Owner | Readers |
|---|---|---|
| `singleOn` rows | `readSingles`, `singleRow` | `trainGuard.ts` 340-397, 450, 838, 866, 1457, 1568, 1585 |
| Times over a stretch | `singleSpan` | `holdOnSingles`, `singleUses` (timetable chart; unchanged) |
| Grants and asks | `holdOnSingles` | itself |
| `singleWaitRes`, `singleWaitFrom` | `holdOnSingles` | `setNetwork` (278, 342, 377), `hasState` (648), the copy at 671-713, `update`, `dropTrain` (1111) |
| `gapped` and the cut stand | `update` | `hasState` (648), the copy at 671-713, `update`, `dropTrain` (1115), `holdOnSingles` (1548) |

## Deletes

None: the one-stretch lookahead (`tInN <= tOut + SINGLE_AFTER_S`) also registers the next stretch for timing, which the trap test doesn't do. If the builder finds the chain makes it
unnecessary with the tests still passing, take it out and say so.

## Work per frame

Chains are built only for trains due now or on single track, and only when two trains have registered. They read rows already in hand. Nothing per edit.
Derived state: none kept between frames.

## What the player will see

On a single track switchback a train waits at its stop until the other has come out, and both go on. A late train turning back stands a minute before it leaves.

## Not asked for

Nothing.

## Tests, `app/src/map/networkEval.test.ts`, the switchback block

- Its net A-J-B-J-C has one stub as single track. Add the same with both approaches single. Two trains from A and from C, the second entering before the first is out:
  on master they stand facing each other (show that first: peak lag to the limit); after, both reach their last stop and the peak lag is at most the other's time through.
- The check's example above: the second train's lag stays 0 and the first's under 30 s.
- The short gap: the same net with 60 m of double track between the stub and one approach, under a train's length. Same result: the train outside waits until the other is off the approach it asked for.
- Connor's shape: a stem and two branches, all single; one train on the stem for a branch, one on that branch for the stem. Both arrive.
- A stream: three trains from C two minutes apart against one from A. The one from A goes before any that was due after it.
- A turn of 180 s with the train 300 s late and freed just before it: it stands at least 60 s. A 10 s shunt stand isn't lengthened. A 120 s stand without a jump is still cut to nothing.
- **Connor's save first, on master:** the purple lines at Braintree (Elm Street, Boston), 20 minutes of game time in the morning rush. If trains stand facing each other, this is the before; the
  same look after the change shows them passing. If they don't, say so and go on with the switchback.
- One look in the game on a switchback laid with the track tool at two trains, clock fast, 5 minutes: no standoff. One screenshot.
- If neither look shows trains held on master in 2 runs, stop and report the shape you need.
- Commands: `npm run test:ts --prefix trainworld/app src/map/networkEval.test.ts`, the typecheck, `play.mjs`, `changelog.py add`. New cases cite `docs/ui-map.md` "Taking single track in turn" and
  "Never through the train ahead". No Rust changes, no benchmark.

`docs/ui-map.md`, "Taking single track in turn" and "Never through the train ahead": one sentence each, rewritten in place.
Changelog: "trains no longer block each other on single track where they turn back partway", "late trains still take a minute to turn back".

## Production files

- `trainworld/app/src/map/trainGuard.ts#holdOnSingles#update`
- `trainworld/app/src/map/networkEval.test.ts#*`
- `trainworld/docs/ui-map.md`
- `trainworld/changelog/next.json`

Estimate: 90 minutes to landed (T-8170 took 150, T-7125 30, same function). Builder: Opus, or Neon with an Opus review: a wrong order here is quiet.

VERDICT: simplest

## Calls made mid-build (orchestrator, 01-01 and 01-02, written down 01-02 after the landing)
1. **The wider trap rule** (`against` in trainGuard.ts): a train doesn't enter while another on single track, or waiting since before it, needs any of the same track the other way before it can stand clear. Asked by the builder with its figures (Connor's save 6 dropped to 0, 1,000 layouts 420 to 3; the plan's rule 1 and 24), yes given. Expected result of "a branch the other doesn't need": under 30 s to under 120 s.
2. **The sim sends each run's own passes** (`guard_singles`, `Capacity::single_passes`, `key_ways`; the plan had said no Rust): asked for by Astra's first review, "export each run entry's actual capacity stretch and direction once", since the guard's own working out held trains for single track they weren't on.
3. **`holdForPlaces`** lets in the trains a waiting train waits for, before those queued for the platform: point 4 of Astra's second review, without it the standoff returns.
