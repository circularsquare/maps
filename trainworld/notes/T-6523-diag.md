# T-6523 The $1.19T profit score: diagnosis

2026-12-14. Read-only: nothing changed on the server, in the code or in git. No player's save was read.

## Answer

- **The score is impossible as play, and the server had no check that could catch it.** Certain.
- **How it was made is not proven.** Two explanations fit:
  1. *A fare fault in the game* (my guess, not shown for this game). Riders decide by their home city's fares, but
     income charges the fares of the stop they use. With fares by city, a city can charge visitors far more than
     they weighed. The fault is real and was measured (below). No run of mine came near $1.19T.
  2. *A made-up or edited figure.* The server takes the page's number on trust, so this can't be ruled out.
- Nothing seen shows cheating. The player should not be described that way.

## The entry (public boards, plain GETs)

| | |
|---|---|
| World and Japan profit | $1,190,855,060,619 |
| Tokyo profit | $1,190,790,206,756, the same as the screenshot |
| All other places together | $64.9M |
| Next on the world board | $52.8B |
| Points | not in the first 50 of Tokyo (50th: 527,766,186), Japan (903,666,253) or the world (2,737,324,418) |
| Public share | none found in Tokyo's newest (all 223), top or liked lists |

The boards give only rank, name, value and flag. Riders, lines, day and version are not public. The server's score
file keeps the game's day, points and figures per city, not riders, lines or the build.

## Arithmetic

- The economy is 100x, so $1.19T is $11.9B of real fares a day, before costs.
- A trip earns at least 20 points, so under 528M Tokyo points is under 26.4M trips. That is at least **$451 a trip**.
  (Not strict: lines whose fares don't cover their running cost earn reduced points.) Both local test saves average $3-4.
- At least 2,256 dollars of profit per point in Tokyo. Everyone else is at 56 or under (below).

## What the server checks (shonei-server `trainworld.go`, `twScoreRequest.check`)

Checked: signed in; Origin is anita.garden; the build stamp is on the published list; not latched as sandbox, copy or
modded; day whole and in range; points 0 to 1e12; each city's points no more than the game's; at most 64 cities, ids
well formed; profit and each city's profit within +-1e14.

On trust: every figure itself. Profit is never compared with points, nor city profits with the game's profit. The
Origin and stamp are public strings (docs/trainworld-api.md says so). 1e14 is 84 times this score.

## Faults looked for

- **Riders and income using different fares: real.** DECISIONS 2026-11-19 (T-3753), docs/track-and-service.md "Fares":
  riders weigh their own country's or city's fares, income charges by the stops. Fares by city (T-3766) lets a
  player set the two far apart. Limits: the panel takes 0.1x to 19.9x a city, a stored scale goes to 1000
  (`keepOwn`, game/income.ts), a curve point to $1,000 (`FARE_MAX`).
- **Old riders paying a new fare (T-3303):** still guarded by `takesMarketless`, and a score goes only from a settled
  solve (`scoreSettled`). From reading the code; `t3303-local-fares.mjs` was not rerun.
- **Huge fares on local riders:** riders go to about 0, so no money (Tokyo run below).
- **Line multiple:** the $1,000 check runs only when the multiple is raised (`setLineFare`), so raising the base
  afterwards passes it. Riders do see this fare, so it is not a source by itself.
- **Overflow, negative costs, currency:** nothing found in the code read. Scores are US$; currency is display only.

### Runs (8800's build, headless, not signed in, local saves)

| Save | Fares by city | Trips a day | Average fare | Fare income | Profit |
|---|---|---|---|---|---|
| Tokyo, t3302-tokyo-day77 | untouched | 3,143,361 | $3.99 | $1.25B | $1.09B |
| | Tokyo 19.9x | 27,031 | $35.86 | $97M | -$72M |
| | curve 10x, 6 neighbours 0.1x, Tokyo 19.9x | 0 | | $0 | -$168M |
| | Tokyo at 1000 (1000x) | 0 | | $0 | -$168M |
| New York, T-007-real-nyc | untouched | 11,864,566 | $3.06 | $3.63B | $1.68B |
| | New York at 19.9 (1.7x) | 10,264,962 | $5.19 | $5.33B | $3.37B |
| | curve 10x, others at 0.1, New York at 19.9 | 600,962 | $49.99 | $3.00B | $1.05B |
| | New York at 1000 (86x) | 14,725 | $806 | $1.19B | -$771M |

That New York save stores the scale itself (US default 11.6), so its settings are smaller multiples than the same
numbers in the Tokyo save. Its last row fits the fault: 0.1% of trips stay and pay $806 each. I did not split those
trips by home city, so that they are visitors is inferred from the code and from Tokyo falling to 0.

Not finished: a Japan-wide save (`t1733/japan-1930.save`), the closest to this game. The first try timed out at 5
minutes waiting for its first solve. Two later runs were stopped, one to correct the fare scales, one to report now.
So **whether the panel's own settings can reach $1.19T is untested.**

## Proposed fix

**Server, about 30 minutes with its test, plus a deploy.** In `indexGames`, leave a game off the profit boards when
its profit, or any city's profit, is over **200 x the game's points**. Points rows stay. It reads stored figures, so
this entry goes at the deploy with nothing deleted, and a later honest send lists the game again.

- It refuses this entry: at least 435 by its world points (under 2.74B), at least 1,317 if all its points are in Japan.
- Measured on 101 profit boards (world, the 60 largest, and country boards up to 50), first 50 rows each, 3,954 rows:
  - 2,767 rows had the same name on the matching points list. Highest 56.0 (Nagano, 1st), median 5.1, none over 100.
  - 1,187 had no match, so only a least possible ratio is known. Only this entry's three rows are over 50.
- These compare a place's profit with the same place's points. The rule uses the whole game's points, which are never
  fewer, so it is looser.
- **Not full proof.** Boards give 50 rows, the other boards were not read, names are matched by text, and a person's
  best profit and best points can be different games, which can hide a higher ratio. Before the deploy, count on the
  server's own score files, which hold both figures per game: the number over 200 should be this game alone.

What it doesn't stop: a made-up profit sent with made-up points, or a fare trick under 200 a point.

**Game rule, separate task, not sized.** If the fault is confirmed as the cause, charge a ride what its rider weighed,
or narrow the city multiples. This changes T-3753's decision and fares on real cross-city lines, so it is Anita's call.

## What would settle the cause

1. The server's stored figures for this game (day, points, profit per city): an ordinary point count with this profit
   points to fares, odd or round ones to a made-up figure.
2. Its saved game's fare settings. That is a private save, so it was not read; it needs Anita's yes.
3. The Japan-wide run with Tokyo 19.9x and the rest 0.1x: scratch `t6523/farecity4.mjs`, allow 25 minutes a solve.

Scratch (scripts, board copies, logs): `C:\Users\anita\AppData\Local\Temp\claude\s\793427739492\scratchpad\t6523`
