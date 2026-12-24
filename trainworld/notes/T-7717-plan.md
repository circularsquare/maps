# T-7717 plan: a game that ran out of memory with nothing left to lower opens without trips

By reading, 2026-12-24, on master ee4467689. Diagnosis: T-7717.md. Nothing was run.

**Two things first**
- **The save did open; it most likely died in play.** The task line says it dies while calculating. The gap is what happens next.
- **This goes against an earlier answer of Anita's.** 2026-11-23 (DECISIONS.md, T-3940 and T-4089): a game that died loading gets a warning, "never
  open-without-trips"; her words, "its a bit pointless to play the game without trips". On 12-24 she said yes to it for a game that lost
  the map's graphics twice (T-7628). Running out of memory wasn't in that question, so it waits for her:

Ask Anita: when a phone runs out of memory in a game, may the game open again by itself without trips? The player could look around and build, money stands still, and the Calculate trips button opens it with trips again. Today they get "Ran out of memory", and opening the save again loads it exactly as before. You said yes to this for lost map graphics on 12-24, and no for running out of memory on 11-23. I'd say yes.

## Simplest model
**Invariant: a game in a slot that ran out of memory opens again with less, and the last thing to go is the trips. Only a game that dies without
trips gets the out of memory screen.**

- One more step at the end of the list in `retryPlan`: fewer cores, no intercity trips, less detail, **no trips**.
- A phone starts at the end of that list, so its first death opens the game without trips.
- A reopened game that dies while loading goes straight to no trips. So nobody sits through more than two deaths in a row.
- What stops it repeating: a game opened without trips records that it ran **0 solving workers**, in the field that already holds the count.
  A death at 0 has nothing below it. No new field, flag or storage.
- The way in is the one T-7628 uses: `noTrips` on the choice. No new screen, card or string.

**Why nothing simpler works**
- *A lower size limit:* stations predict a phone's memory badly, and the figures miss what play adds (T-7717.md). It would hit games that run.
- *Trips off on every phone:* takes them from players whose game fits.
- *Counting two deaths, as for graphics:* one more stored count, and one more crash for the player. One tap undoes it either way.
- *Opening the same again after a death in play:* the likeliest result is the same death, and it needs a second rule beside the list.

## What changes
| Place | Change |
|---|---|
| `oomRetry.ts` `RetryPlan`, `retryPlan` | New kind `trips`. It is the answer where the function now gives up with "already the retry" and "nothing left". It gives up only at 0 workers, and as now where the address fixes the worker count |
| `oomRetry.ts` `retryDiedLoad` | For `trips`: a console line, and the slot returned with `noTrips`. No `startRetry`, so no note at the bottom of the map: the notice at the top says it |
| `oomRetry.ts` `withoutIntercityUrl`, `diedUnopened` | See Deletes |
| `loading.ts` `startWithoutTrips` | Records 0 workers through `noteLoadWorkers` (main.ts already calls it after the load's mark is made) |
| `loading.ts` `lastLoadDied` | Accepts a count of 0. The report's "while playing" becomes "load over, died later", since the old words were misread in this very report |
| `LoadingScreen.tsx` `LoadingScreen` | The button's condition loses its died-page half |
| `oomRetry.test.ts` | Below |
| `ui-panels.md` "Loading", `architecture.md` (the solving workers paragraph) | The list's new end, rewritten in place |

Main.ts needs nothing: `retryDiedLoad`'s choice already goes through `startLoad` and `client.start`, which start no trips and freeze the money.

## Readers (git grep, master)
- `retryPlan`: oomRetry.ts:28 (owner), :52, :106. The last is a load that fails in the page's sight: it saves, reloads and arrives at :52, so it needs no change.
- `diedLoad()`: loading.ts:442 (owner); oomRetry.ts:46, :77; oomRetry.test.ts:66
- `workers` in the mark: written loading.ts:408, :415, read :468, :476; `noteLoadWorkers` from demandClientMemory.ts:606, :618
- `startWithoutTrips`: loading.ts:224 (owner); main.ts:237, for every way of opening without trips. A Community view gets 0 too; it has no slot, so it still gets the screen.
- `diedUnopened`: oomRetry.ts:77 (owner), :82; LoadingScreen.tsx:19, :63
- `withoutIntercityUrl`: oomRetry.ts:80 (owner), :88; LoadingScreen.tsx:19, :63; DemandStopped.tsx:8, :19; oomRetry.test.ts:158, :169, :172
- `diedLoadReport`: loading.ts:426 (owner); FeedbackPanel.tsx:79; oomRetry.test.ts:68, :89
- `RetryKind` (loading.ts:367, RetryNote.tsx:14) stays as it is.

## Deletes
- `diedUnopened`, its import, and its branch in `withoutIntercityUrl` and in `LoadingScreen`: a died game in a slot now opens by itself. The one
  left on the screen died without any trips, where dropping intercity trips can't help.
- The "once only" rule for retries, in the code, its header comment and the docs.
- Nothing is kept beside the new rule, so there is no follow-up.

## What the player will see
On an iPhone:
1. They play. The tab dies and Safari reloads the page.
2. The same game opens by itself, as last saved: loading card, then the map. No failure screen.
3. The notice under the top bar: "Trips aren't calculated for this game. Money stands still." with **Calculate trips**. Both exist today.
4. Track, stations, lines and trains work and save. Trains are empty, rider figures too, and cash moves only when they build.
5. Calculate trips saves the game and opens it with trips. If it dies again, back to step 2.
6. If it dies even without trips: "Ran out of memory. Close other apps and tabs, then try again.", as today.
7. Opened later from the start menu, the save asks "This game ran out of memory the last time it loaded." and Open anyway loads it with trips, as today.

On a computer: the first death lowers cores, intercity trips or detail as now, with today's notes. If that load dies too, the game opens without trips
where today the out of memory screen comes. "Play without intercity trips" goes from that one screen and stays everywhere else.

Changelog, one item: "On a phone, a game that ran out of memory opens again without calculating trips. Calculate trips turns them back on."

**What it can cost:** a tab that died for another reason opens without trips once, and one tap brings them back. A game that would have lasted another
hour with trips asks for that tap too.

## Not covered
- A file whose tab dies before it is written to a slot: the screen, as today. The reported game was past that.
- The worker running out mid-game in the page's sight ("Demand ran out of memory"): its Save and reload loads with trips, as today. iOS kills the tab before that.
- It doesn't make the game smaller. The save may still die with trips on.

## Not asked for
- A line saying why: "This game ran out of memory, so it opened without trips." Today's notice says what is off, not why. I'd leave it out.

## Edit time, derived state, track rules, goals
Edit time: none, this runs only as a page starts. Derived state: none. Track rules: 0 added, 0 removed. Goals: I read the lines of GOALS.md on memory, loading and trips; none becomes less true.

## Tests and done
Expected results that change in `oomRetry.test.ts`, all from "the screen" to "the slot, without trips":
- case 6: a retry that dies while loading; a death in play with nothing left to lower
- case 9: the 1-core retry that dies. Its button assertions go with `diedUnopened`

New there: a phone's defaults (1 worker, intercity off, less detail on) dying in play gives the slot without trips; dying again from there gives the
screen; dying after Calculate trips gives the slot without trips again; the report has the new words.

Commands: `npm run test:ts --prefix trainworld/app src/game/oomRetry.test.ts`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change fix`.

One game run as a phone (iPhone user agent, the typical save of `checks/player-saves.json` in a slot): once it plays, copy the tab's `tw-load-started`,
leave, put it back and load the page (T-7121 found that a real crash hangs headless Chrome). It must open without trips, show the notice, and keep cash still for a
day; Calculate trips must bring the figures back. This proves the rule, not the memory: only a real iPhone can. No `perf_bench` run: the only change to what a page holds is not starting the trips' workers.

## Size
One landing, about 45 to 60 minutes. The two nearest took 55 (T-7630) and 40 (T-7628's last), launch to landing. Builder: any; it is not track work.
**How sure (a judgement):** the game reopens by itself: 95%. It then stays open on that phone: about 80%.

## Production files
- trainworld/app/src/game/oomRetry.ts#RetryPlan#retryPlan#retryDiedLoad#diedUnopened#withoutIntercityUrl
- trainworld/app/src/game/loading.ts#startWithoutTrips#lastLoadDied
- trainworld/app/src/ui/LoadingScreen.tsx#LoadingScreen
- trainworld/app/src/game/oomRetry.test.ts#*
- trainworld/docs/ui-panels.md
- trainworld/docs/architecture.md

VERDICT: simplest
