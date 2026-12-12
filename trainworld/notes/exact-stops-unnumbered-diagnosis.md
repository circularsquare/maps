# Exact stops drawn with no number and missing from the list (her 12-11, 8800 build 0fd3d81e)

Read-only diagnosis. Her save: `artifacts/trainworld/scratch/exactstops/fetched/trainsworld-helsinki-day-113.save`;
diagnostics `C:\Users\anita\Downloads\trainsworld-diagnostics (22).json`; screenshots
`C:\Users\anita\Pictures\Screenshots\Screenshot 2026-12-11 184714.png` (whole loop) and `...184640.png` (Southwest
Väike-Õismäe zoomed in: one filled line-colour platform circle, no number).

## What she did (diagnostics, line id 39 = "Line 36")

- Line 39 started as a closed loop `[804, 805, 806, 807, 804]` (804 Väike-Õismäe, 805 Southwest Väike-Õismäe, 806
  Kadaka, 807 Rocca al Mare, by running order and her screenshot), running one way round.
- toggleStop x12 took every stop off and put them back: the line came back **open**, `[807, 806, 805, 804]`.
- lineExact on, then platformStop clicks on 805/806 (both sides) and 804; finalizeLineCrossovers twice. The line's
  `stops` end as `[807, 804]`; the side-1 clicks on 805/806 left stops in run 1 only (the way back).
- Her save's `LOW1` block (rail lines flipped from the both-ways default) lists line index 39: the line is still
  `one_way = true` from its loop days. `LineData::one_way` (net.rs) is documented as "kept on an open line, which
  ignores it, so it carries over a close".

## Cause

The two stations are real stops: the trains stop there on run 1 (the way back round the oval). Only the list and the
numbers hide them, because one reader treats the leftover flag as "no run 1" on an open line.

- `TrackApi::line_visits` (sim/src/track/wasm/lines.rs) emits run 1 only `if !d.one_way && !exact_closed(r0)`. With
  `one_way` left true on an open line, run 1 is dropped. `exactRows` (app/src/game/exactRows.ts) builds the list,
  the "2 stops" count and `buildVisitLabels`' numbers from it, so 805 and 806 get no row and no number.
- Everything else reads both runs: `tiers_in` gives tier 0 "on" via `runs::stops_at` (both runs), so the zoomed-out
  marker is drawn as a stop; `line_platforms` / `station_platforms` light the platform via `plat_pin` over both runs,
  so the zoomed-in circle is filled; routing and service use `line_runs_once(d)` = `exact_closed(r0) && (one_way ||
  balloon)` (net/cycle.rs) and `runs_once` (net/paths.rs, closed stops only), so trains serve run 1.

So the line has two answers to "does run 1 exist": `line_runs_once` (closure-aware, used by routing and service)
and raw `d.one_way` (used by `line_visits`).

## Invariant

Every stop either run makes is one numbered row in the exact list and carries its number on the map. The stations
drawn as "on" (`marker_tiers`) and the lit platforms (`line_platforms`) are exactly the list's rows. Whether run 1
exists has one owner, `line_runs_once(d)`, and no reader uses raw `d.one_way` for it.

## Cousins (same raw `d.one_way` read, closure not checked)

- `stopchip.rs` ~56 (`!updated && !d.one_way && !exact_closed`), `lines.rs` ~544 and ~608 (`open_two`), ~585.
- `platforms.rs` ~894, ~927, ~954, ~983, ~1048: exact click paths that skip run 1 work when `one_way` is set. On an
  open line with the leftover flag these act as if there were no way back (for example the 1-stop to 2-stop pairing
  at ~983).

## Fixed on master?

No. `git diff 0fd3d81e master` leaves `line_visits` and `exactRows.ts` unchanged. The three commits since then that
touch these files (T-6123, T-6144, T-6171) are about click pricing, passed-platform clicks and hover reads.

## Repeat?

No entry in notes/repeats.md. Same symptom as T-5263 (12-03, "duplicate or numberless bubbles"), but a different
cause: that one was the app guessing which platform a visit belonged to. This one is a run hidden by a leftover flag.
No open task in TASKS.md covers it.

## Proposed task

Line `track-rework` (or `stops`). Title: "Exact stops on a reopened one-way loop lose their way-back stops from the
list". Goal: a stop the trains make on the way back is always a numbered row and numbered circle. `line_visits` and the
cousins above read `line_runs_once` instead of `d.one_way`, or `one_way` is cleared when a loop opens, if her
"carries over a close" rule can go. Test on her day-113 save, line 39. About 45 minutes (median sim agent).
