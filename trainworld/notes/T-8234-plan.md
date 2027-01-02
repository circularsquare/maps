# T-8234 plan, second version: trains on single track don't trap each other, and a late turn keeps a minute

Track lead, 2027-01-01, read from master 5fed04d52. Nothing was built or run. The first version failed its check (`T-8234-check.md`); it is in git.
Two faults, one landing: both are in `app/src/map/trainGuard.ts`, both are drawing only, and a player (Qiufen, Discord 01-01) met them together.
The second is a new fault; give it its own id beside T-8234 if you want one.

## The reports

- Qiufen's picture 2 (`artifacts/trainworld/feedback/discord/bug-reports/1588716898638372864-2-bug2.png`): a single track switchback. One train stands in
  the stub and needs the track a second train is standing on; the second needs the stub. "Often ends in a deadlock." No save. This is the first
  player report; the task waited for one.
- Same message: the turnaround is ignored when the train is late.

## Causes, read in code

1. `holdOnSingles` grants each stretch alone. The sim cuts stretches at every junction and reversal, so a switchback is three to five stretches in a row
   with nowhere to pass between them. A train may enter the first while another stands on a later one and needs the first to get out.
   Both then wait until the 20 minute limit drops one.
2. Last loop of `update` (T-2199): once a held train is free and stands still, its lag is set to what is left of the stand, down to nothing. T-2199 meant a wait
   the timetable added at a merge. It cuts every stand, a turn's 180 s too, so a train over 3 minutes late reverses at once. R28 says at least 60 s.

## The rule

**A train doesn't enter single track while another train there needs that same track to get off track the first one will need.**
**A late train turning back still stands 60 s (R28 as written).**
Track rules: 0 added, 0 removed, 0 rewritten (R61 and R28 already say it). Goals: none less true. Drawing only: no figure, route, width, price or save changes.

## Change 1: the trap test, in `holdOnSingles`

**Chain.** From stretch `q` of a row, the stretches a train takes before it can stand clear of single track: `q`, then each next one while the gap between the
end of one and the start of the next is under the train's own length plus `GUARD_GAP_M`. Each has its way over the stretch (`BOTH_WAYS` is opposite to everything).
The check asked how a passing place is told from a plain junction: by that length. A junction or reversal has gap 0; a crossover leg, a short throat or a loop
shorter than the train has a gap the train doesn't fit in, and stays in the chain. It needs nothing new from the sim.

**Holding.** A train holds the stretch it is on (`on`), and the one it was let onto this frame. A train that is due and waiting also counts as holding
the stretch it waits for, for trains due after it. Without this, a steady stream the other way could keep it waiting for ever.

**Trap.** Train c, due onto stretch Y, waits for train d when d holds some X, c's chain has X the other way, and d's chain from X on has Y the other way.
c then goes `SINGLE_AFTER_S` after d is off the last such stretch of c's chain at or before X (times from `singleSpan` and d's lag, as today).
- Tested in one order for all stretches: when each was first due (`singleWaitFrom`, else its `A`), ties by candidate. So two never wait for each other.
- Not tested for a train already on a stretch joined to Y in one chain: waiting there helps nobody. The order below keeps it from arising;
  two trains found that way after a clock jump are left to today's rule and its 20 minute limit.
- `singleWaitRes` records Y, the stretch asked for, as today.

**The check's example stays as it is.** A to J to C against C to J to B: the first train holds A-J, which the second never needs, so there is no trap. The second goes first and the
first waits 15 s at J, as on master. Only circular cases wait longer. Three trains in a ring of waits aren't caught; the limit stays for them.

**Order of work in the function:** the per stretch loop needs all asks sorted together instead of stretch by stretch. Keep one pass: registrations as now, then asks of every stretch
in one list by due time, each judged against its own stretch's grants (today's loop, unchanged) and then the trap test. Stretches used one way only keep
skipping the whole thing.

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
| `singleWaitRes`, `singleWaitFrom` | `holdOnSingles` | `update`, `endWait`, the copy at 671-713 |
| `gapped` and the cut stand | `update` | itself |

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
- A stream: three trains from C two minutes apart against one from A. The one from A goes before any that was due after it.
- A turn of 180 s with the train 300 s late and freed just before it: it stands at least 60 s. A 10 s shunt stand isn't lengthened. A 120 s stand without a jump is still cut to nothing.
- One look in the game on a switchback laid with the track tool at two trains, clock fast, 5 minutes: no standoff. One screenshot.
- Typecheck. No Rust changes, no benchmark.

`docs/ui-map.md`, "Taking single track in turn" and "Never through the train ahead": one sentence each, rewritten in place.
Changelog: "trains no longer block each other on single track where they turn back partway", "late trains still take a minute to turn back".

## Production files

- `trainworld/app/src/map/trainGuard.ts#holdOnSingles#update`
- `trainworld/app/src/map/networkEval.test.ts#*`
- `trainworld/docs/ui-map.md`
- `trainworld/changelog/next.json`

Estimate: 90 minutes to landed (T-8170 took 150, T-7125 30, same function). Builder: Opus, or Neon with an Opus review: a wrong order here is quiet.

VERDICT: simplest
