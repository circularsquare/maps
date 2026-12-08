# T-5798 design: a station spread shifts away from a nearby station

Design round, 2026-12-08. Read-only: no code changed, no game run. Sources: the T-5795/T-5796 diagnosis
(`artifacts/trainworld/review/t5795-diagnosis-2026-12-08.md`), its probe outputs
(`artifacts/trainworld/scratch/boblovespi/work/probe5.out.json`, `probe6.out.json`), `sim/src/track/net/spread.rs`,
`sim/src/track/wasm/stations.rs` (`upgrade_all_legacy_stations`), `docs/track-rules.md`, `notes/track-single-unit.md`.
Advisor not called.

## What the probe data says first

The 210 refusals split into two kinds, and only one of them is about a neighbour.

- **131 stand on a four-track piece 220-370 m long that is only the station**: the station at its middle, a two-track
  piece at each end and nothing else at those nodes (130 of 131; one end of one has a third piece). Every four-track
  piece of that length in the save holds a refused station; none of the 38 shorter four-track pieces (100-180 m) does.
  67 of them are refused alone (one station in the edit). Old platforms on all four tracks get faces drawn outward from
  the middle (`drawn_face`: upper half up, lower half down), so tracks 1 and 2 face into the gaps beside the outer tracks
  and the outer tracks must move 6 m. Those outer tracks merge back into two right at the piece ends, so their S
  (about 52 m at the 40 km/h floor for 6 m, plus `SPREAD_CLEAR_M` 20 m) has no room. **No rule about the nearby station
  changes that**: these stations fail on their own track. (Likely, from the code and the counts; the first step of the
  build confirms it, below.)
- **79 stand on double track**, all but one of them inside a two- or three-station edit: Redraw upgrades side-by-side
  old stations together (`legacy_cluster_of`), and they are refused because the station beside them is refused, or
  because their spread pushes the neighbour's tracks (today a gap outside the station's middle is widened by moving
  the *other* side: `lane_shifts`, `out_right`), and the neighbour is one of the short four-track pieces above. By the
  edit sizes: about 62 double + four-track pairs, 6 double + double pairs, 2 triples, 1 double alone.

The diagnosis's "145 within 20 m of another station" is a correlate: in this save each four-track station sits beside
another line's double-track station.

## The simplest model, and why it is not the 0.5 pick

The model that makes the problem disappear is E1 read literally: **a station's spread moves only its own tracks; every
other track is fixed, and the station shifts away from it.** It would also drop side-by-side clusters (T-4941,
`expand_cluster`, the cluster leader holding its partners' pushes, cluster pricing), which is the "spread as one
group" that already exists today. Cost: about 4 landings (spread.rs cluster code, legacy upgrade, pricing, the T-4941,
T-5170 r2 and T-5024 old-quad tests rewritten), and it changes what players see when they place a station beside
another line's station (the new one moves, the old one stays; a shared cross-platform strip becomes one-sided). It also
needs a call on plain neighbour tracks: Anita's 11-29 rule that Side platforms on the middle two of a quad push the
outer two, and the single-track rule (a neighbour track on another piece counts the same as one on the same piece),
mean plain neighbour tracks must stay pushable. Too wide for a P1 that should land in 0.5; filed as a follow-up only if
Anita wants it (question below).

## Options checked against the track rules

| Option | I3 / precedence | Single-track rule | Converts here |
|---|---|---|---|
| A. Shift away: when one side has no room, that side stays and the station's tracks move the whole width to the other side (pick) | Moves only tracks of stations being spread, which Redraw is the player's act on (E1); keeps the blocked side put (precedence 2 over 4) | Works per track lane, piece-blind | The doubles: about 62-78 |
| B. The neighbour's piece shifts by the needed metres in the same act | A neighbour that isn't being redrawn (plain track, a built station) moves by no act on it: breaks I3/E1. Where it is being redrawn, it is the four-track piece, which can't move | Piece-level move | Close to 0 (the neighbours are the ones without room) |
| C. Spread together as one group | Exists today (T-4941) and is what refuses: the shared strip splits 3 m each way and the four-track side can't take its 3 m | Group of pieces | 0 more |
| D. E1-strict, no clusters (above) | Cleanest on I3 | Piece-blind | Same as A here; more elsewhere; 4 landings |

Is Redraw a player act for both stations? Yes for Redraw all (it names every old station) and for a single Redraw on
its cluster (`legacy_cluster_of` partners are upgraded in the same click today). It is not an act on plain track or on
already-new stations nearby, so option A's retry may never move a track carrying another station's platform outside the
spread.

## The pick (option A)

**Rule:** when a station's spread has no room on one side, the tracks on that side stay where they are and the
station's tracks shift the whole width away from them instead.

- **How it works.** `lane_shifts` gives each lane of the run a shift today with the station's middle held still (F0).
  The shift is fixed only up to a constant, so two more frames exist: F_R holds the right-most lane still
  (`shift[i] - shift[last]`), F_L the left-most (`shift[i] - shift[0]`). `spread_group` tries F0 as today; if F0 is
  refused for room (the outside check, corridor or ramp, a hard stop, another station's platform in the S, the inner S
  cap), it tries F_R, then F_L. A frame is skipped if it would move a lane carrying a platform of a station outside the
  spread. The frame is picked by room only; `spread_clear` then accepts or refuses the picked one, as today.
  Nothing changes where F0 fits today.
- **What moves, how far.** Only the free side: typically a double's two tracks move 6 m away from the neighbour
  (track pitch 4 + strip 6 - the 4 m gap) where today the neighbour's tracks would have moved 6 m (or each 3 m in a
  cluster). Their S is the usual one for 6 m at the track's speed (about 104 m at 80 km/h), shortened down to the
  40 km/h length (52 m) where room is short.
- **Redraw.** `upgrade_all_legacy_stations` and `upgrade_legacy_station`: when a side-by-side group of old stations
  can't redraw together, redraw each one on its own in node order (each sketched, so later ones see earlier spreads).
  The one with room shifts away from its still-old neighbour; the neighbour stays old-style and keeps running.
- **Still refused (NoRoomToSpread, same issue, same "did not have room" count):** a station with stations or no room
  on both sides (boxed in); a station whose own tracks must move apart and have no room on their own piece (the
  four-track station pieces); a frame whose moved tracks fail `spread_clear`.
- **Routes.** No stop, cycle or route change. The moved tracks get the S speed cap (`track_limits`) as any spread does,
  so lines on them are retimed; with a 6 m S at line speed the time change is small.
- **Crossovers (T-5796).** A whole-width shift makes a longer S, which runs past a crossover more often. T-5796's tree
  draws a linked single's end where its host track is drawn (E16, `drawn.rs` `linked_end_offs`), so crossovers follow
  any spread with no rule of their own. Land T-5798 after T-5796.
- **Money.** Redraw stays free (`run_free`, charge 0). A new station placed with the fallback pays its spread as quoted:
  quote and charge come from the same trial.
- **Saves.** No format or level change: pushes are stored as today (`Station::spread`), undo restores them (R8).
- **Preview (R36).** `spread_shifts_with_nodes` (the station ghost's fast path, `wasm/across.rs` `pick_shifts`) keeps its
  own copy of the shift and outside check and would draw F0 where the edit uses F_R. Fold it into `spread_group` with
  the clearance check skipped (frames are picked by room, so it matches the edit whenever the trial passed). Deletes a
  second copy of the outside check. Hover then walks the moved lanes' ways out; watch for ghost lag, no benchmark.

**How many of the 210 it converts (estimate):** about 62-78 (the doubles), so roughly 130-148 stay old-style, nearly all
of them the four-track station pieces. If the build's first step shows the four-track stations do *not* need their own
tracks moved (their platforms face only outward), the pairs convert whole and the figure rises toward 140-190.

## Build

**Step 0, before any rule (about 20 min, in landing 1):** an ignored Rust test on the save's network
(`python trainworld/checks/save_net.py <save> <out>`, as `wasm/station_sweep_tests.rs` does with `T1964_NET`) that runs
Redraw all and, with a temporary reason tag in `spread_group`, counts the 210 by the check that refused and by whether
the station's own lanes had to move. Stop and report back if fewer than about 40 would convert under the rule; the
reason tag goes before landing.

Production files: `sim/src/track/net/spread.rs` (`lane_shifts` takes the frame, `spread_group` tries frames,
`spread_shifts_with_nodes` folded), `sim/src/track/wasm/stations.rs` (the two Redraw functions retry one station at a
time), `docs/track-rules.md` (one row), `docs/track-and-service.md` section 6.1 (the spread paragraph), any wiki page
that states how a spread moves tracks (grep `wiki/read` for "spread"), `changelog/next.json` via `tools/changelog.py`.

Track-rules row: `E17 | A spread with no room on one side keeps that side's tracks still and shifts the station's tracks
the whole width the other way. | exception to R16 | net/spread.rs spread_group | wasm/spread_tests.rs t5798_*`.

Landings (one agent's minutes, from similar finished spread work: T-4940 98 min Opus, T-4991 45 min Sonnet):

1. **About 90 min, Opus.** Step 0; frames in `spread_group`; one-at-a-time retry in Redraw; tests 1-3; the real-save
   count (before 761 upgraded / 210 refused, after the figure step 0 predicts) and 0 I5 breaks with T-5796 in; the row;
   one changelog item ("Redraw all now converts old stations that stand right beside another line's station, shifting
   their tracks away from it", area track, `--fix`). No new player strings.
2. **About 45 min, Sonnet.** Fold `spread_shifts_with_nodes`; test 4; the section 6.1 and wiki text.

Tests, each from a `docs/test-scenes.md` scene, premise checked on master first:

1. `double_line()`, then with the route tool a double drawn beside the main 8 m south of it (4 m between the inner
   tracks) for about 300 m around x 2000, turning away from the main at both ends, so its tracks part from the main
   just past a 120 m platform (a hard stop in `room_out`'s beside check; loose ends would not do, they stay open).
   Premise: a Side station placed on the main at 2000 is refused NoRoomToSpread on master (F0 pushes the turning
   double, which has no S room). After: placed; the main's two tracks move 6 m north; the turning double's rails don't
   move (I3); line L still runs (I1, I2).
2. Same scene, a Side station on the main and an Island station on the turning double (its own tracks would have to
   move apart, with no room), both made old-style with the `strip_faces` helper (as the T-5024 and T-5226 tests do).
   Premise: Redraw all gives [0, 2] on master. After: [1, 1], the main's station shifted away, the island one still
   old-style.
3. Turning doubles on both sides of the main: still NoRoomToSpread before and after (boxed in).
4. Scene 1's placement: the ghost's shifts (`pick_shifts` fast) equal the placed pushes (R36).

**Overlap with open trees.** `t5796` (drawn.rs, polylines.rs, invariants.rs, a new E16 row in track-rules.md: adjacent
row, trivial): land after it. `platform-seams-2` edits `wasm/stations.rs` and `net/stations.rs` in other functions
(not the Redraw ones): low rebase risk. `balloon-kind`, `t5671`: no shared files.

## For Anita

Side-by-side stations already spread "as one group" today (since T-4941): placing a station right beside another
line's station re-spreads both, and the existing one's rails move. This pick adds no grouping; it only lets a station
shift away when the other side has no room. Whether to go further later (a new station always shifts away and never
moves a neighbouring station's rails; option D) is her call. Recommendation: not in 0.5; file it after.

Separately, once step 0 confirms it: the four-track station pieces in this save (about 130 stations) can't be redrawn by
any rule about neighbours, because their extra tracks merge back to two right at the platform ends. They stay
old-style and keep running; a player can redraw one after lengthening its four-track stretch. Tell her with the
step 0 figures, not before.

## Brief decisions

- Pick option A as a fallback inside `spread_group`: F0 first, then F_R, then F_L; a frame never moves a track carrying
  a platform of a station outside the spread; frames picked by room only, `spread_clear` accepts or refuses.
- Redraw (all and single) retries one station at a time, in node order, when a side-by-side group fails.
- No new issue kind, no new player text; "did not have room" stays.
- Step 0 tally first, with a stop below about 40 conversions; reason tag removed before landing; the real-save count
  test may stay `#[ignore]` like `station_sweep_tests`.
- Land after T-5796. Landing 2 can go to Sonnet with this file as the brief.
- Not in scope: the four-track station pieces' own lack of room; option D.
