# T-6196 plan: a wait's time left never rises; past its end it says "Almost done"

Read-only plan, 2026-12-11, against master cb8c58c8f (T-6191 landed). Paths are under `trainworld/app/src/` unless they
start with `trainworld/`. Nothing was run. Evidence: T-6191's game run, artifacts/trainworld/scratch/t6191/change.md.
Revised after Neon's check (notes/T-6196-check.md): its three findings held against the code and are folded in, marked "(check)".

## What happened in the run (read from the code and change.md)
- The card's end, set at the network's arrival (9.0 s) from model x pace, was about 139.5 s; proven units (139 s left at
  36 s) never came under it. Spent at 139.8 s with the load not done, `loadEnd`'s spent branch (game/loadBarCore.ts:17)
  set `now + units`, the units having lapsed back up (editLeftOf adds a fifth of a lapse): "About 40 s left". The card
  went at 153.7 s. The first end was about 10% under, and the spent branch turned that into a rise.
- The whole-solve wait behind the card (`solveWait`) did the same: lowered at 58.8 s to the units' 81 s, which ran under
  at the tail (0 at 139.8 s, final about 174 s), then rose 0 -> 35 s. A running minimum of a figure that is low at the
  tail is biased low. Every wait goes through `tickWait` -> `loadEnd`, so every wait has the fault.

## Simplest model and invariant
- **Invariant: every wait's `end` is set once, at a quarter over the best figure at hand, lowered at most once (the
  first tick its units are proven, to a quarter over theirs), and never raised except by an event that adds work
  (`replace`: the network's arrival on the card, a held edit). Time left is `max(0, end - now)`; at 0 with the wait not
  done the text is "Almost done" until it ends.**
- Hold, not stretch: a spent end stays where it is. Her 12-11 "show the full load time then jump to done": no rise can
  come from running out, so the only cost of a low end is a held "Almost done".
- Margin `END_MARGIN = 1.25` on every figure `tickWait` takes in, as time from now: `now + (figure - now) x 1.25`. Why
  1.25: three cold loads of the same NYC save ran at about 1.31, 1.6 and 1.77 times the model (T-6184's run, v5826,
  T-6191's), so one load's learned pace can be about a quarter under the next. Lowering once (not every tick) is what
  stops the tail undershoot: with the margin but tick-by-tick lowering, T-6191's run still spends at about 141 s.
- **Why nothing simpler:** hold alone keeps the run's 14 s of a held text and the solve wait's 34 s; the margin alone is
  undone by tick-by-tick lowering at the tail (above). Dropping the units entirely loses the one correction of a too-high
  start (a fast browser's first load at FIRST_PACE); T-4209's blank until proven she rejected.
- **The one rise left on the card**: the network's arrival replacing a remembered load when the save's stops changed by
  over a fifth since (T-6184), at about 11 s, before any count she has watched for long. Kept: it is work added.

## Changes
- **game/loadBarCore.ts** `loadEnd`: drop the spent branch and its `since` input (a spent end stays). `Wait` gains
  `lowered?: true`. `tickWait`: stretch `model` and `units` by `END_MARGIN` as above, unless `margin: false` (a new
  input, default true, for a figure that already came out of a `tickWait`: (check)); pass `units` to `loadEnd` only
  while `!w.lowered`, then set `lowered` only when `units !== null` and `w.end` is set after the call, so a tick with
  units before any end can't spend the one lowering (check). The bar still takes `units` every tick as the bounded
  fraction, unchanged; `replace` clears `lowered`. Header, `loadEnd` and `FEW_MS` (:77-78) comments: the hold. New
  export `END_MARGIN`.
- **game/loadBar.ts** `leftText`: `ms <= 0` -> `t("loadBar.almostDone")`; comment loses "T-1654: always a figure".
  Readers it covers: ui/LoadingScreen.tsx:152 (card), game/loading.ts:478 (zone hovers, counted down to 0),
  ui/StatusTag.tsx:281 (the tag's loading tip).
- **ui/StatusTag.tsx** `afterChangeLeft` (:82-86): `ms <= 0` -> the same key, before "Less than a minute left"
  (check: same test as `leftText`). The reset effect at :108 (`tagSolve.all.end = tagSolve.view.end = undefined`) also
  clears `lowered` on both. `tickSolve` (:124-140) passes `margin: false` when its figure is `solveLeft` (:127-130, already
  stretched by `solveWait`'s `tickWait`, demandProgress.ts:108) and on the held edge's `replace` (:135-138, built from
  `w.end`, already stretched); only the raw `editLeftOf` figure takes the margin (check: else 1.25 x 1.25).
- **workers/demandClient.ts** :651 `submitNetwork` carry: add `lowered: job.lowered`.
- **i18n**: `loadBar.almostDone` in messages/en.json (beside :1567) and its note in context.json (beside :1556): "Loading
  card, zone hovers and status tag: the expected time has run out and the wait is not over yet." Other languages after
  her ack (docs/text-style.md "Other languages come after").
- **trainworld/checks/load-bar-model.mjs**: the spent cases (:133-139) become: spent, the end stays and time left is 0;
  units proven after that don't move it. New: a set end is a quarter over the model; units lower it once only (a second,
  lower units figure leaves it); `replace` then allows one more lowering; units with no end yet leave `lowered` unset
  (check). The bounded-units case (:95-101) takes the margin in its expected numbers, an intended change of rule; the
  held-edit case (:105-109) passes `margin: false` on its `replace`: first end 75_000 (60 s x 1.25), raised once to
  150_000, then counting down (check).
- **trainworld/checks/t3599-replay.mjs** :38: replay through `tickWait` on one `Wait` per part (it calls `loadEnd` with
  `since` today), so the replay follows the once-only rule.
- **trainworld/docs/ui-panels.md** Loading: :1838 "every model is the whole wait" gains the quarter margin; :1851-1853
  ("Only the workers' units ... rises once ...") becomes "lower it once, when first proven; a spent end stays";
  :1872-1875 "never climbs but the once the end is spent" becomes "never climbs; at its end 'Almost done' until the card
  goes". **trainworld/DECISIONS.md** Saves and performance: T-6196 line (hold, margin, lower once; supersedes T-6184's
  fifth-of-the-time stretch and T-6191's "raised when spent"; the lie below).

## Deletes
```
loadBarCore.ts         loadEnd's spent branch (`0.2 x (now - since)` and `now + units` once spent), loadEnd's `since` input
loadBar.ts             leftText's "always a figure, never a count that gives up" comment (T-1654)
loadBarCore.ts:77-78   the same comment's second copy on FEW_MS (check)
load-bar-model.mjs     'spent: a fifth of the time so far', 'spent: the units' time', 'spent twice' cases
ui-panels.md           "An end spent with the load not done rises once, to the units' time or a fifth of the time so far"
```

## Readers, from a search
| Thing | Readers (file:line) | Owner after |
|---|---|---|
| `loadEnd` | loadBarCore.ts:30; checks/load-bar-model.mjs:116-147; checks/t3599-replay.mjs:12, :38 | loadBarCore.ts `tickWait` |
| `tickWait` | workers/demandProgress.ts:108 (solve wait), :137 (zones), :279 (card); ui/StatusTag.tsx:139 (tag solve), :313 (tag wait, model null: unchanged); load-bar-model.mjs:79-108 | loadBarCore.ts |
| `Wait.end` reset / carry | ui/StatusTag.tsx:108; workers/demandClient.ts:651 | `lowered` goes with `end` |
| a time left of 0 | `leftText`: ui/LoadingScreen.tsx:152, game/loading.ts:478, ui/StatusTag.tsx:281; `afterChangeLeft` StatusTag.tsx:82-86 | loadBar.ts, StatusTag.tsx |
No check reads the card's words (grep "few seconds" over checks/). `FEW_MS` (loadBar.ts:13) is unchanged.

## What the player will see
On her NYC save in a fresh browser: "Loading 0%" for about 9 s, then "About 3 min left" (163 s, a quarter over the
model), counting down; the card goes at about 154 s with "About 20 s left" showing, the bar jumping to full. Reloading it:
"About 3 min left" from the first frame (192 s), lowered once only if the workers prove a quicker pace (about 30 s in),
going at about 154 s from "About 40 s left". A load that still runs past its end shows "Calculating trips 99%" and
"Almost done" until it goes (about half the bar if the units never proved themselves: her cap); the time never goes
back up. The same for a zone loading on the map and the status tag's "Calculating trips after your change…" hover. The
lie: a load as fast as the last reads about a quarter long and jumps to done (her "show the full load time then jump to
done"); a fast browser's first load reads up to about 2.5 times long until the units are proven.

New string (for her review, old -> new):
- `loadBar.almostDone` (new): "Almost done". Shown after the time left has counted to the end, in place of "A few
  seconds left" (card, zone hovers) or "Less than a minute left" (the tag's hover after an edit).

## Edit time and derived state
- **Edit time:** none. Two multiplications and one flag test per wait per 100 ms tick; nothing per edit.
- **Derived state:** one flag per wait, `lowered`, written only in `tickWait`, cleared with the end (replace, the tag's
  reset) and carried with it (`submitNetwork`). Nothing derived from it.

## Production files
`trainworld/app/src/game/loadBarCore.ts#loadEnd#Wait#tickWait#END_MARGIN`, `trainworld/app/src/game/loadBar.ts#leftText`,
`trainworld/app/src/ui/StatusTag.tsx#afterChangeLeft#StatusTag` (the :108 effect), `trainworld/app/src/workers/demandClient.ts#submitNetwork`,
`trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`; checks and docs: load-bar-model.mjs,
t3599-replay.mjs, docs/ui-panels.md, DECISIONS.md.

## Done command, tests, fixture
- `node --experimental-strip-types trainworld/checks/load-bar-model.mjs`; `npm run check --prefix trainworld/app`;
  `node trainworld/checks/i18n.mjs`; `node trainworld/checks/gates.mjs --change fix`.
- One game run (budget "App logic"): artifacts/trainworld/scratch/t6191/sample.mjs and summ.mjs copied to the worker's
  scratch, her save artifacts/trainworld/scratch/t6147/fetched/trainsworld-new-york-boblovespi-day-506.save, cold, Auto,
  own port, run past the solve's final. Stop rule: the card's, the tag's and every zone's time left never rise after
  the network's arrival; report how long "Almost done" showed, if at all, and the card's first figure against its real
  wait. No master run: T-6191's change.md is the baseline (the rise at 139.8 s).
- `t3599-replay.mjs T-007-real-nyc.json nyc2.json`: 0 rises; its off count is printed, not a gate (T-6191's call).
- Changelog: none new; T-6184's and T-6191's unreleased items ("starts at the whole wait and only counts down") become true.

## Estimate
About 35-45 min, Opus (one pure helper, two text sites, a check rewrite, one game run of about 12 min). Similar: T-6184's
build 14.1 min, T-6191's 33.2 min (agent-tokens.jsonl). Overlap: none. t6191 landed (cb8c58c8f); t6179's changed files
(workers/clockGround.ts, sim/ track and load files, docs/architecture.md, docs/code-map.md) touch none of this plan's.

VERDICT: simplest
