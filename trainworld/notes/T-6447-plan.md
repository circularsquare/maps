**Her answer 12-13 (ask a-2026-12-13-137):** "refuse for now". Build the refusal version; closing the push up before wider-spaced track is not part of this task.

**Orchestrator call 12-13 (after the rebase onto T-6443):** spread.rs went over the 2,000-line limit, so the builder folded the platform-gathering loops and their sorting into one helper, `gather_members`, keeping each caller's behaviour. Part of this task; Neon reviewed the fold (artifacts/trainworld/review/t6447-review2.md, PASS).

# T-6447 plan: a station's spread checks neighbours at their real width

Written 12-13 against master 28801bcdf (T-6433 5a962230a and T-6439 c1890639d landed). Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`. Nothing here was run. One landing.

## What the code says
- `Network::spread_clear` (net/spread.rs) is the one guard that a station's pushed tracks keep `CLEAR_OTHER_M`
  (3.9 m) from every other track on their level. Its inner test is exact: it reads each neighbour track where it is
  laid (`track_laid_at`, stored profile included) plus its pushes.
- Three skip filters in front of that test size pieces at the default 4 m pitch (`params::outer_offset_m(n)`):
  - the grid search pad: `outer_offset_m(n_p)` for the pushed piece and `outer_offset_m(MAX_TRACKS)` (30 m) for the
    widest neighbour;
  - each neighbour's `max_f`: `outer_offset_m(nf) + push_f + TRACK_PITCH_M`. A neighbour is skipped for a sample
    when its centre line is further than `dp/2 + max_f + 2` m from the moved track;
  - the flat-crossing band (R72): `outer_offset_m(n_p) + |d| + max_f`.
- A double laid at 20 m spacing has its tracks 10 m off its centre line, not 2. Example: a station track at -2 m
  pushed to -5 m (island), a 20 m-spaced double centred at -18 m (near track at -8 m). The midpoint is 14.5 m from
  that centre, the skip bound is 1.5 + 6 + 2 = 9.5 m, so the neighbour is skipped and the push leaves a 3 m gap.
- When it bites: same-family track beside the platforms is mostly gathered as a lane by `lanes_around_in`, which reads
  real offsets, and the T-5088 pass in `spread_group` keeps it a pitch away. `spread_clear` is the only guard for
  other-family track (tram beside rail), track beside the S curves only, and track beside the pushes T-6433 now holds
  through forks and later stations to loose ends. That last case makes the miss easier to hit than before.

## Simplest model and invariant
- **Invariant: `spread_clear` never skips a piece unless every one of its tracks, at its laid offset plus its
  pushes, is further from the moved track than the clearance. How far a piece's tracks reach from its centre line is
  read from that piece's stored tracks (`Tracks`), never from a pitch.**
- One owner for the reach: new `Tracks::reach_m` (tracks.rs), the largest over its slots of |`slot_off_m`| plus, for
  that key, |d0| + |d1| of each of its stored eases. That is an upper bound on |`track_laid_at`|, cheap (at most 16
  tracks plus their eases), and correct for any spacing, platform-cleared offset or end ease.
- `spread_clear` reads it for the pushed piece and for each neighbour, plus that piece's largest push (as `push_f`
  already does). All three filters use it.
- **Why nothing simpler works:**
  - A wider constant (20 m pitch everywhere) is another guess: offsets cleared for platforms and end eases reach past
    it. It would also check far more neighbours on every spread.
  - Dropping the filters would check every track of every piece in the grid cells at every 5 m sample: slower
    previews for no gain.
  - Storing a reach per piece, or a world-wide widest reach, is derived state to keep in step with every Add a track
    and every ease write.
- **The one bound that stays a cap:** the grid pad must cover neighbours before any of them is known. It uses the
  widest bundle the track tool lays, `outer_offset_at(MAX_TRACKS, TRACK_PITCH_MAX_M)` (150 m), existing constants.
  The lie: a piece reaching further (16 tracks at 20 m plus platform strips) could escape, and only when its centre
  line lies in a 1 km grid cell the padded box doesn't touch. One line in DECISIONS.md.
- **Safe by construction:** the change only stops skips. A checked neighbour is refused only by the existing exact
  test (closer than 3.9 m, and moving closer). So no spread that keeps clear of every track is newly refused.

## Steps
1. **On master, about 10 min, before any fix.** Write `t6447_...` (see Tests) and run it on master's code.
   - It must fail at (a): the station places with its track pushed to 3 m from the 20 m-spaced double.
   - **Stop rule:** if (a) is already refused on master, stop and report the issue kinds printed. Something else
     guards that shape and the plan's cause is wrong. Build nothing.
   - If the 20 m-spaced double won't draw beside it, or its `Tracks::outer_off_m` isn't 10 m, in 2 tries, stop and
     report the shape needed.
2. **tracks.rs:** add `Tracks::reach_m` beside `outer_off_m`, with a one-line doc saying it is an upper bound on
   any track's laid offset (base plus stored profile, without station pushes).
3. **net/spread.rs `spread_clear`:**
   - One local reach for a piece: `edge_recs[e].reach_m()` plus the largest |d| of `pushes` and `others` on it.
     The pushed piece and each neighbour read it.
   - Grid pad: the pushed piece's reach, plus |d|, plus the cap above, plus `TRACK_PITCH_M` and the existing 10 m.
   - After the grid query, drop a candidate whose centre-line bounding box (the union of `geom::Piece::bbox` over its
     pieces) is further from the samples' box than its own reach plus the pushed side's reach, |d|, `TRACK_PITCH_M`
     and 10 m, times `k_max`. This keeps the wider pad from adding per-sample projections.
   - `max_f` and the flat-crossing band use the reaches in place of `outer_offset_m`.
4. **params.rs:** delete `outer_offset_m` (no reader left). `outer_offset_at` stays.
5. **Docs:**
   - docs/track-and-service.md, the `NoRoomToSpread` paragraph: add "a track laid at any spacing" to the list in
     brackets. The quad paragraph names `outer_offset_m` twice for `route_min_radius`, which already reads
     `outer_offset_at` at the route's spacing: say that instead.
   - docs/track-rules.md: a new row in "Track placement, offsets and spread", next free number (T-6443 takes R86):
     "A station's spread never moves a track within 4 m of a neighbouring track on its level, whatever its spacing."
     Code `net/spread.rs` `spread_clear`, `tracks.rs` `Tracks::reach_m`; check `t6447_...` and the two
     `t5088_spread_refused_...` / `t5088_two_spreads_...` tests. The rule exists in track-and-service.md but had no row.

## Readers, from a search (each with one owner)
| Thing | Defined | Readers | Owner |
|---|---|---|---|
| `spread_clear` | net/spread.rs:1296 | net/spread.rs:602 (`spread_clear_pushes`), :1031 (`spread_groups_raw`); `spread_clear_pushes` read at world/ops.rs:441 | net/spread.rs |
| `outer_offset_m` | params.rs:62 | net/spread.rs:1330, :1342, :1381 (all go); docs/track-and-service.md:419, :421 (names only) | deleted |
| `outer_offset_at` | params.rs:58 | wasm/beside.rs:213, wasm/draw.rs:458, :1350, wasm/route.rs:1218; new: `spread_clear` pad | params.rs |
| `Tracks::outer_off_m` | tracks.rs:403 | wasm/beside.rs:219, wasm/crossings.rs:334 (unchanged) | tracks.rs |
| `Tracks::reach_m` | new, tracks.rs | `spread_clear` only | tracks.rs |
| `Tracks::eases`, `slot_off_m` | tracks.rs:353, :387 | read only | tracks.rs |
| `MAX_TRACKS` | tracks.rs:18 | net/spread.rs:6 (import), :215, :1330 | tracks.rs |
| `TRACK_PITCH_MAX_M` | params.rs:56 | net/corridor.rs:340, wasm/draw.rs:327; new: `spread_clear` pad | params.rs |

## Same shape elsewhere
- **Not the same fault:** `lanes_around_in` (`place` reads `TrackRec::off`, defaulting to the 4 m slot, as
  `slot_off_m` does); net/corridor.rs:340 already reads `pitch_m`; invariants.rs `rail_gap` (fixed by T-6439).
- **Close, not built:** wasm/beside.rs `run_outer` sizes the run a new route is drawn beside by `outer_off_m`,
  without end eases. Drawing beside eased track could sit a little close; no report of it.
- **Copy, named:** `lanes_around_in`'s `place` closure repeats `Tracks::slot_off_m`'s default layout (in plane m).
  Not this task's to fold.

## Overlap with T-6443 (tree t6443)
- Same file, no shared function: T-6443 edits net/spread.rs `spread_group` and `room_out`, plus parting.rs; this
  edits `spread_clear` only in net/spread.rs.
- T-6443's plan relies on `spread_clear` refusing a squeezed track. Its fixtures are 4 m-spaced, where the reach is
  unchanged except on pieces with end eases, and there only a real clash changes the result. Land in either order;
  the second reruns `agent_cargo.py test t6443` and `test t6447` after its rebase.
- No other open tree (t6442 and t6448 are app-only) touches tracks.rs or params.rs.

## Deletes
- `params::outer_offset_m`.
- The three default-pitch sizings in `spread_clear`.
- The two stale `outer_offset_m` names in docs/track-and-service.md.

## What the player will see
Placing or editing a station's platforms next to track laid with wider spacing (or tram track beside rail, or track
beside the station's S curves or its held tracks past the platforms) is refused with the existing "No room to spread
out tracks here." where today the tracks were pushed into that track. Stations that already overlap in a save stay as
they are; only editing that station's platforms checks them again, and then refuses like a new one. No new player
text (the refusal is reused). One changelog item, track area, `--fix`: a station no longer pushes its tracks into
neighbouring track laid with wider spacing.

## Not asked for
- Idea: instead of refusing, the push could stop or close its S before the neighbour, the way `room_out` already
  stops at another station's platform. Friendlier, but it changes how stations lay out: want it as its own task?
- Idea: the refusal could highlight the track that is in the way. Want a task for that?
- Idea: a one-off scan of her saves for stations already overlapping a neighbour, so she knows how common it was.

## Edit time
- No whole-world scan, no loop over stops, pairs or lines, no cache skipped, no whole-save work.
- Per push: one reach per candidate (at most 16 tracks plus eases) and one box test, both cheaper than the per-sample
  projection each candidate already pays. The box cull drops candidates master kept, so the per-sample work should be
  at or below master's, except for genuinely wide neighbours, which are now checked as they should be.

## Derived state
None. The reach is read from the stored tracks on each call.

## Production files
- trainworld/sim/src/track/tracks.rs#reach_m
- trainworld/sim/src/track/net/spread.rs#spread_clear
- trainworld/sim/src/track/params.rs#outer_offset_m
- trainworld/sim/src/track/wasm/spread_tests.rs#t6447_a_spread_never_runs_into_wide_spaced_track
- trainworld/docs/track-and-service.md, trainworld/docs/track-rules.md, trainworld/DECISIONS.md

## Tests
- **New, wasm/spread_tests.rs `t6447_a_spread_never_runs_into_wide_spaced_track`.** Copy the shape of
  `t5088_spread_refused_against_unjoined_or_other_family_neighbour` case 2 (`route(&mut a, 2)`, a tram double via
  `set_route_kind(3)`, `place` with `TEMPLATE_ISLAND`, count 2, at x 2000), with `set_track_spacing(20.0)` for the tram.
  - Precondition it asserts: the tram piece's `Tracks::outer_off_m` is 10 m.
  - (a) Tram centred at y = -18 m (times `k`): its near track is 6 m from the station's outer track, which the
    island pushes 3 m toward it. Must show: placing is refused with `NoRoomToSpread`. On master it places.
  - (b) Tram centred at y = -22 m (near track 12 m away, 9 m after the push): the station places, as on master.
- **Existing, unchanged:** `t5088_spread_refused_against_unjoined_or_other_family_neighbour`,
  `t5088_two_spreads_past_lane_gap_cannot_squeeze_gap_below_pitch`, `t6206_a_crossing_track_never_stops_a_spread`
  (R72 band), the T-6433 and T-6414 hold tests. Each keeps its result.

## Done command, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6447` (step 1 on master, then after the fix)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (whole sim suite)
- `node trainworld/checks/gates.mjs --change fix`
- Budget row "Trip figures, sim", without `--full`: routes and capacity are untouched. No WASM build, no game run, no
  NYC figure diff.

## Estimate
- Similar finished Astra sim fixes: T-6439 8.6 min, T-6416 7.2, T-6423 10.4, T-6433 14.5 (notes/agent-tokens.jsonl).
- About 40 lines plus one test and two doc edits, one master run and one full suite: **about 20 min**. If step 1
  stops it, about 10 min.
- **Builder:** Astra (codex_agent.py).

VERDICT: simplest
edit time ok (box cull keeps per-sample work at or below master's)
derived state: none
visible: platform edits beside wider-spaced or tram track are refused instead of overlapping; existing stations untouched until edited
gaps: the grid pad keeps one cap (16 tracks at 20 m), recorded in DECISIONS.md; beside.rs `run_outer` ignores end eases, not built
