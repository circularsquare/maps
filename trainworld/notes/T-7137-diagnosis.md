# T-7137 diagnosis: 8 min gives 4 trams, 11 min gives 6 (Adapazari Line 5)

Diagnosis helper d7137, 2026-12-19. Probe: `artifacts/trainworld/scratch/d7137/probe.mjs` on her save
`artifacts/trainworld/scratch/orchestrator/na-1219/north-america-day-861.save` with the main tree's WASM; output `probe.json` beside it.

## What the save shows (line 238, "Line 5", lasso, 16.86 km path, 33.7 km lap, both runs turn back at Hanlikoy, node 10833)

| row | headway set | round trip | trams | trains/h run | headway run |
|---|---|---|---|---|---|
| Rush | 480 s | 2795 s | 4 | 5.15 | 11.6 min |
| Midday | 660 s | 2796 s | 6 | 5.45 | 11.0 min |
| Evening | 1080 s | 2790 s | 4 | 3.33 | 18 min |
| Night | 1620 s | 2787 s | 2 | 2.22 | 27 min |

The round trip is the same in every period (46.6 min). The brief's guess (periods using different round trips) is wrong.
`line_row_held` gives every row the same limit: shortest headway 480.0 s (7.5 trains/h), kind 3 (terminus) at Hanlikoy.
Both lasso directions end there, so each tram uses that end twice a round trip; nothing else shares it. Her 8 min is exactly that limit.

## Cause: `clamp_auto` floors the fleet when a headway asks exactly the track's limit

`sim/src/track/world/settle.rs` `fleet_for` -> `clamp_auto` (T-679, narrowed by T-6138). Rush, paired loop (each = 2, half trip t = 1397.6 s):
- want = ceil(1397.6 / (480 x 1.005)) = 3 a direction, so 6 trams (what 11 min also gives).
- asks 7.5/h sits inside [limit, limit x 1.005], so the clamp takes min(3, floor(7.5 x 1397.6 / 3600)) = floor(2.91) = 2 -> 4 trams.
- 4 trams over 2795 s run 5.15/h: rush runs every 11.6 min, worse than midday. Matches `line_tph` 5.1504 to the digit.

Flooring the trains that fit drops up to a whole train (two on a two-way loop) below the next slower headway's count. The comment's
reason ("rounding up would cross the limit and hold a train out") predates T-2607: a headway line now runs only the trains its headway
needs (`running_trains`) and the fraction over waits at the ends, so the ceil count runs exactly the limit.
The app copies the rule: `app/src/game/world.ts` `autoTrainsFor` (same floor), used by the schedule panel's preview counts and
the +/- tips (`ui/inspector/schedule.tsx`), `restHeadwayStep` and the weekend steps. Two copies of one rule.

## The rule

For a fixed round trip, a line's trains never go down when its headway gets shorter: trains(h) is non-increasing in h, every period,
weekdays and weekends, sim and panel alike. Round trip comes from the line, not the period's headway.

## Every place that breaks it

1. `clamp_auto` via `fleet_for` in `auto_counts` (weekday headway lines) and `weekend_counts_in` (weekend headways). Any line,
   straight or loop, whose headway is set to within 0.5% under its limit and whose limit needs a fractional count: count drops by
   ceil - floor (1, or 2 on a two-way loop). Same lines on weekends.
2. `autoTrainsFor` in the app: the panel previews and tips show the same drop.
Checked and fine: `trim_auto` (drops only whole trains waiting on full track, so a count stays at or above the limit's need, which is
at least any slower headway's), the `MAX_VEHICLES` floor in `fleet_for`, `auto_trains` (no limit), `train_cap` (count lines only).

## Fix I'd plan

Clamp to the ceil of the trains the limit runs, not the floor: `want.min(ceil(most_tph x trip_s / 3600 - 1e-6).max(1))` in
`clamp_auto`, and the same in `autoTrainsFor` (better: the panel asks the sim, one copy). At exactly the limit this is a no-op
(Line 5 rush gets 6 trams and runs every 8 min); it binds only inside the 0.5% slack over the limit, where it still keeps the count at
or above the slower headway's. Then check what the panel shows at the limit (held-trains warning for the fraction waiting).
A property test fits here: for a sweep of headways over a fixed trip and limit, counts never rise with the headway.

## Also seen (lead, not the bug)

The lasso counts as a paired loop (`LineService::paired`: a loop run both ways), so counts go in twos: midday 11 min takes 6 where
2796/660 = 4.2 needs 5, evening 18 min takes 4 where 3 would do. Both runs turn back at Hanlikoy, so a lasso tram alternates
directions and needs no halves. Worth checking whether `paired()` should exclude loops whose runs turn back (a balloon).
