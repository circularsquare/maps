# T-7647: the trip explorer's distance fits the points clicked

Read on master, 2026-12-28, by code only. The two figures (Reggio to Messina 102 km, Cosenza to Reggio 100) are world data's.

## Present state

T-4753 made the two points' own 6 km areas answer before whole places. `farEnd` in `app/src/map/tripView.ts` still leaves them in
two cases, and then the panel's trips, distance and Drive row are averages over a whole place, while the map's line joins the
two points:

- `places()` keeps the areas' answer only where some period has `roadKm > 0`. Two points with no road between them (Reggio and
  Messina, across the Strait) have none, so they get the whole places' mean.
- With one end in the focused zone, the ladder is: far area with trips within 6 km, then the far **place** whole, and only then
  `places()`. That fits Cosenza to Reggio. docs/ui-trip-explorer.md already says the areas come first.

## The rule

The trip tool answers for the 6 km areas around the two points whenever both have one and they were worked out. Whole places
answer only where that gives nothing.

## The change, all in `farEnd`

1. `places()`: keep the areas where `workedOut(ps)` has a period with `km > 0`, not `roadKm > 0`. (`km` is the distance the
   header shows; it is 0 where the areas have no trips at all, and places without stations still fall to the rows' answer.)
2. Last step: after the far area, ask `places()` before the far place. `undefined` goes back as it is; an answer with
   `far.gid >= 0` is returned; else the far place as now, else what `places()` gave.
3. The comment above `farEnd` and "Which ends" in docs/ui-trip-explorer.md: the far area with trips first, then the two points'
   areas, then the far place, then both places whole; the condition is a distance, not a road.

About 6 lines. No new question to the workers, at most one more ask of a kind already there, and only for a far trip.

## Checks (row "App logic")

Typecheck and one game run with the trip tool: Reggio to Messina, and Cosenza to Reggio with Cosenza's zone focused. The panel's
distance is within about 12 km of the line's own (each area's centre is at most 6 km from its point), and the Drive row, where
there is one, is not shorter than the distance. No benchmarks.

## What the player sees

Before: "102 km apart" on a line of about 15 km. After: about 15 km, and the trips are those between the two areas, so the
count is much smaller than the whole places' (as T-4753 made it for Ise to Hamamatsu). No text changes.

## Stop and report if

- Cosenza to Reggio still answers with `far.gid` -1 after step 2: say which rung answered, and why.
- The areas' answer for Reggio to Messina is `farClosed` or has `km` 0. Don't add a second distance beside it.

## Production files

- `trainworld/app/src/map/tripView.ts#farEnd`
- `trainworld/docs/ui-trip-explorer.md`
