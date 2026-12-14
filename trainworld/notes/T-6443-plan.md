**Call mid-build (orch 21, 12-13, design round on the Code written review's two PLAN CHANGEs; artifacts/trainworld/claude-reviews/t6443-design.md has the why and the tests):** every lane that doesn't end together breaks a run (unmoved lanes too), and a run's "open" passes inward only: a track is forced open only if its run has an opener and the next moved track outward on its own push side is open (or there is none); else it keeps its own choice. `Seams` records unmoved lanes as Separate with each lane's push sign; `decide` walks each push side outer to inner (no `chunk_by` + any). Even legs and Hard stops stay Separate and count as not open. Add station test (e) and loose-end test (d) as the design file says; no existing test changes. R86 text: "...all stay apart when any of them has no room to close up, except a track inside a neighbour on its push side that closes up."

**Call mid-build (orch 18, 12-13, on the worker's stop):** a track that leaves evenly (held by T-6433 as landed) breaks a run: it keeps its own T-6433 profile, its reach is excluded, and the tracks on either side of it form separate groups. This matches "a track that carries on elsewhere breaks the group"; loose-end test (c) stays as written.

**Orchestrator calls 12-13 (orch 18):** the slightly higher track-moving price for inner tracks moved across the whole gap is accepted; no re-spreading on load (rails nobody touched stay put). Launch only after T-6433 lands, on top of it.

**Revised 12-13 after the Neon re-check (notes/T-6443-check.md):** finding 4 (an even stub dragging unrelated loose
tracks wide) is fixed by narrowing who shares a choice to a side-by-side run that ends together (below); finding 2
(an unbounded walk) by letting only non-even tracks open a loose-end choice; its fix 2 (several open choices on one
side) by the single re-walk at the largest reach.

**For Anita, plainly:** not hard. About 85-110 minutes of one agent, after the fix now being built for track drawn
off a station's end (it changes the same few lines, so it goes second). It takes away a choice made one track at a
time and puts one choice for the whole set of tracks in its place: no new special case, nothing new saved, nothing to
repair after edits. There is one small extra step in the code: before deciding, the game looks at all the tracks
together. With the rule I'd pick, all 14 tracks of your Niigata pair run straight between the two stations, and they
all curve in only when every one of them has room to. Tracks running on to loose ends follow the same rule (your
12-13 yes): side-by-side tracks that end at the same place all stay wide to their ends, or all curve back in; a
track that carries on somewhere else keeps its own curve. Stations already built keep their shape until you edit
one of them. Recommendation: build it, as one task.

**Her answer 12-13 (build to it):** "yes, inner ones curving back and outer ones staying wide at loose end should work
the same way". The loose-end case is in this plan, one landing.

# T-6443 plan: tracks between two big stations curve in all or none

Read-only plan, 12-13, against master 768f90983; nothing was run. Paths are under `trainworld/sim/src/track/` unless
they start with `trainworld/`. Builds on notes/T-6433-plan.md (with its check fixes), which must land first.

## Why the middle 4 curve in
Her pair are island stations, so each track is pushed by the number of platform strips between it and the middle:
the inner tracks move a little, the outer ones a lot (a 6-track island station already gives 0.5, 0.5 and 1.5 strip
widths per side). In net/spread.rs `spread_group`, each moved track walks out from its platforms (`room_out`). Where
it meets the other station's platform with the same push (`Stop::Station`, pushes agree within 1 mm), it decides
alone: run straight across the gap (`Return::Open`, held to the middle, the other station added to `seamed`) when its
own S and the other station's (`full + full_m`) won't fit in the gap, else close with its own S. The S grows with the
push (`geom::s_len`), so outer tracks can't fit theirs and run straight, while inner tracks fit and pinch in. Also,
the walk's reach scales with the track's push (`station_reach`, about 2x its S), so an inner track often never sees
the other station at all.

The Loose arm splits the same way: a track curves back (`Return::Loose`) when room before its loose end is at least
its 40 km/h S (`least`, which grows with the push), else it stays wide to the end (`Return::Open`). Near a loose end
the inner tracks curve back and the outer ones stay wide. After T-6433 an evenly pushed leg always stays wide to its
loose end; the T-5088 pass in `spread_group` already opens an outer loose track beside a held inner one (one way
only, which `t6414_an_outer_track_ending_leaves_the_inner_held` relies on).

## Simplest model and invariant
- **Invariant:** on each side of a station, a run of its moved tracks that end together makes one shared choice: all
  hold open (straight across the gap, or wide to their own loose ends) if any of them would on its own, else all
  close up.
- **"End together"**, exactly: tracks of this station's bundle (one `spread_group`'s lanes), on the same side, that
  sit side by side in lane order with no moved track between them that ends elsewhere, and whose own walks stop at
  the same thing: either the same next station's platform with pushes agreeing (`meets_alike`), or loose ends no more
  than `SPREAD_CLEAR_M` (20 m) apart along the track from each neighbour's in the run. Unmoved lanes and T-6433's even
  legs are skipped when forming runs (one doesn't move, the other already holds open on its own) and don't break one.
  A track stopped first by a junction or ramp, or carrying on to a different place, breaks the run. Tracks the two
  stations push differently are not `meets_alike` and keep their S.
- **Why runs, not all tracks heading the same way:** a forced-open track must never sit inside a track that curves
  in, or the curving one squeezes it (`spread_clear` refuses, or the T-5088 pass can't help, since it only opens an
  outer loose track beside a held inner one). Runs also stop an even stub held wide under T-6433, or a stub ending 2 km
  on, from dragging unrelated tracks wide and raising their price (check finding 4).
- "Open if any" rather than "close if all": closing the outer tracks would mean shorter, slower S curves (or none
  that fit), which is what the per-track rule already avoids. Only a non-even track opens a loose-end run (room <
  `least`, bounded by its `station_reach`); even legs never do, so no walk goes past T-6433's bound (check finding 2).
- The choice is made inside the one spread compute, from the walks it already does; the result is stored once in each
  station's pushes (`Station::spread`, LSS1) as today. The rule is symmetric (the sum `full + full_m` is the same
  from either side), and the existing seamed-neighbour refresh (world/ops.rs `apply_spread_updates`) re-runs it from
  the other station, so both agree.
- **Why nothing simpler:** a per-track threshold tweak (more room per track) still splits the bundle at some gap. Making
  every track's walk reach as far as the farthest changes what `Leaving::record` sees for every station, not only
  seams. A stored "seamed with" flag would be a second record that must follow edits. The true model is per-track
  rails (T-5489), someday.

## Changes
- **net/spread/parting.rs**, beside `Leaving`: a small bundle record `Seams`: per direction along the station's
  bundle, each moved lane's thing ahead (station `spread_node`, or loose end and its distance), whether it would hold
  open on its own, and its walk reach; and one method that forms the runs in lane order (rule above) and says per lane
  whether its run holds open. Direction is the side turned for `turned` lanes, as the T-5088 pass in `spread_group`
  does. One helper, `Network::meets_alike` (name free), returns for a `Stop::Station` whether the pushes agree and the
  other station's full S length; the Station arm and `Seams` both use it, so the agree test and `full_m` have one copy.
  The agree test uses T-6433's named "pushes agree" tolerance (it names the 1 mm in `first_even`); also use it at
  `room_out`'s same 1 mm test (refactor, same value).
- **net/spread.rs `spread_group`**, the second loop (over `walks`) splits in two:
  1. For every moved track and side: the `first_even` choice and its re-walk exactly as T-6433 leaves them, then
     record into `Seams` its thing ahead: a `Stop::Station` that meets alike (open on its own if `full + full_m >
     dist`), or a non-even `Stop::Loose` (open on its own if room < `least`).
     Then, on a direction where any track would open on its own, each track whose stop is `Stop::Hard(INFINITY)`
     (nothing in its walk's reach) re-walks once with the largest reach among those opening tracks on that
     direction, whatever they meet (check fix 2). It takes the new stop only if it is a station meeting alike or a
     non-even loose end, else keeps its old walk and stop. Runs are formed after the re-walks.
  2. The existing decision per track and side. The Station arm seams when its run holds open, instead of its own
     `full + full_m > dist`; else `fit_room` as today. The Loose arm holds open to its own end (`Return::Open`,
     hold = end, no S, T-6433's shape) when its run holds open, else as today.
- Hard arm, the non-even path, `Leaving`, the T-5088 pass (it stays: it also covers an inner track held by a Hard
  stop, which the choice doesn't), `room_out`'s walk and `push_at` are unchanged.
- **trainworld/docs/track-rules.md:** new row R86 after R85: "Side-by-side tracks of a station that end together, at
  the same next station pushing them alike or at loose ends within 20 m of each other, all stay apart when any of
  them has no room to close up, else all close up." Code column
  `net/spread.rs` `spread_group`, `net/spread/parting.rs` `Seams`; test column the two new tests. R85's "others close
  up as at any station" gains "(R86)".
- **trainworld/DECISIONS.md** Track: 12-13 (her T-6443 ask and her loose-end yes): the hold-open choice is per
  side-by-side run of a station's tracks that end together (R86), open if any would; not per whole side, so a forced
  track never sits inside a curving one and an even stub never drags unrelated tracks wide. Tracks pushed
  differently by the two stations keep their own S.
- **Changelog** (area track): "Tracks between two stations, or running on to loose ends past a station, now all curve
  in or all stay apart."

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `Stop::Station` | made net/spread.rs:1472 (`room_out`); read :1148 (branches), :1208 (Station arm) | `room_out` |
| `station_track_shift` | net/spread.rs:1209 only; def :817 | net/spread.rs |
| `seamed` | net/spread.rs:549-553, :614-618, :882, :947, :977, :1011, :1023, :1217, :1763, :1781; world/ops.rs:231-372, :407-437 | `spread_groups_raw` callers, `apply_spread_updates` |
| `Return::Open` | net/spread.rs:1203, :1214, :1245, :1256 | `spread_group` |
| `first_even`, `leaving.record` | net/spread.rs:1160, :1172; def net/spread/parting.rs:37 | parting.rs (T-6433 edits it) |
| the 1 mm "pushes agree" literal | net/spread/parting.rs:45, net/spread.rs:1213, :1468 | parting.rs once T-6433 names it |
| `walk` closure (reach per track) | net/spread.rs:1139, :1159, :1173 | `spread_group` |
| stored pushes held longer | `spread_clear` net/spread.rs:1293, `pushes_price` :1699, `Spreads` :130 via `spread_all` :1546 | `Station::spread` |

## Deletes
- The per-track `full + full_m > dist` seam test in the Station arm and the per-track `room >= least` choice in the
  Loose arm (one bundle choice replaces both). The two inline
  1 mm agree literals in net/spread.rs (named tolerance).

## What the player will see
Between two stations whose platforms push the tracks apart, the tracks either all run straight across the gap or
all curve in. Her Niigata pair: the middle 4 now run straight like the rest. Stations further apart than every
track's curve needs still have all tracks curve in, as today. Past a big station whose tracks end loose soon after
its platforms, the tracks either all stay wide to their ends or all curve back in; where the outer ones can't fit a
curve, the inner ones now stay wide too (each moved sideways all the way to its loose end, with no new kink there, as
T-6433 does for evenly spaced tracks). The choice covers tracks lying side by side that end at the same place; a track
carrying on somewhere else, and the tracks inside it, close up as before. Where the two stations push a track by different
amounts (different platform layouts), that track still bends between them. Existing layouts keep their shape until
either station is edited (platforms, length, track count), as station spreads always have (R8). No new text.

## Not asked for
- (Settled 12-13: the slightly higher track-moving price is accepted; no re-spreading on load; loose ends follow the
  same rule.)
- Idea: where two stations push a track by different amounts, its bend could sit in the middle of the gap instead of
  at one end.

## Edit time
One more pass over the bundle's moved tracks per spread compute (a few dozen at most). At most one extra walk per
moved track and side, only when a non-even track on that side would open on its own and this track's walk fell
short; its reach is that track's `station_reach` (or a station seam's), never an even leg's, so it stays within
T-6433's bound; each walk is linear in the pieces it covers. Forming runs is one pass in lane order. No whole-world scan, no skipped cache. Tracks held straight have no S, so `spread_clear`
samples the gap at 5 m as it did the S; about the same work. A track held wide to a far loose end is sampled to that
end (a 1 km stub about 200 samples), as T-6433 already accepts for even legs.

## Derived state
None. The choice lives only in each station's stored pushes; the existing seamed-neighbour refresh keeps the pair in
step after edits.

## Production files (for --files)
- trainworld/sim/src/track/net/spread.rs#spread_group#room_out
- trainworld/sim/src/track/net/spread/parting.rs#Seams#meets_alike
- trainworld/sim/src/track/wasm/spread_tests.rs#t6443_tracks_between_two_stations_curve_in_all_or_none#t6443_tracks_to_loose_ends_stay_wide_all_or_none
- trainworld/sim/src/track/wasm/mend_tests.rs#t6443_her_niigata_pair_runs_straight_whole
- trainworld/docs/track-rules.md (R86), trainworld/DECISIONS.md

## Tests, done command, fixtures
Write first; run `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6443` on master's code: the first must
fail on its mixed check.
- **New `t6443_tracks_between_two_stations_curve_in_all_or_none`** (spread_tests.rs: `route(&mut a, 6)`, `place` with
  `TEMPLATE_ISLAND`, count 6, at x=1000, `moves()` and `s160` for the pushes and S lengths). Pick the gap from those
  figures so the inner tracks' S pair fits and the outer tracks' doesn't, and wider than the inner tracks' walk
  reach. Must show: (a) at that gap, every moved track of both stations has 0 m S toward the other and each track's
  offset at mid-gap equals its push at the platforms (master: inner 4 close, outer 2 straight); (b) at a 2 km gap,
  every track closes with its full S on both stations, as master; (c) placing B first then A stores the same pushes
  for both stations as A then B; (d) removing B gives A back its full S on every track (as t5170 3b).
- **New `t6443_tracks_to_loose_ends_stay_wide_all_or_none`** (same 6-track island station, placed so its platforms
  end a set distance before the piece's loose end at 4000 m). Pick that distance from `moves()` and `geom::s_len` at
  40 km/h (`S_LEAST_V`) so the inner tracks' least S plus 20 m fits and the outer tracks' doesn't. Must show: (a)
  every moved track's push held to the loose end with 0 m S on that side, and each loose end's offset equal to its
  push at the platforms, so no kink (master: inner 4 curve back, outer 2 wide); (b) with 1.5 km to the loose end,
  every track curves back with its full S, as master; (c) at (a)'s distance, with slots 1 and 4 carried on as
  singles 1.5 km past the loose end (`draw_single`), slots 0 and 5 stay wide, and slots 1-4 curve back as on master
  (slots 2-3 end together but no track in their run opens; slots 1 and 4 end elsewhere and break the runs), and no
  `NoRoomToSpread`.
- **New ignored `t6443_her_niigata_pair_runs_straight_whole`** (mend_tests.rs, `load_real` as
  `t6416_her_niigata_parallel_tracks_cross_nothing` does, on artifacts/trainworld/scratch/orchestrator/fetched/
  niigata-day-26.save): recompute both stations' spread (`compute_station_spread_full`) and show every push toward
  the other has the same S length (all 0). Find the stations by name and print their ids.
- **Stop rules:** any other failing test, first of all `t5399_spread_double_to_spread_double_invariant`
  (offset_tests), `t5170_edits_never_respread_a_neighbour`, t5088, t5089, t6414, T-6433's new test, t5880, t6115,
  t6395, branch_tests, mend_tests, and any new `NoRoomToSpread`: stop at the first; report test, expected, got,
  and which you think is right.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then the ignored test with `-- --ignored
  --nocapture`; `node trainworld/checks/gates.mjs --change fix`.
- **Budget:** "Trip figures, sim" without `--full` (S curves at full speed never slowed trains, so routes and
  capacity don't move). No WASM build, game run or benchmark.

## Estimate and builder
Astra (codex_agent.py), per the orchestrator. Similar: T-6395 69 min and T-6394 71 min launch to landing (spread.rs
fixes, +25/-19 and +119/-71); T-6414 101 min with mid-build calls. About 75 production lines in, 15 out, two new
tests and one ignored real-save test: **85-110 min**, inside one run; no split needed (the loose-end part shares the
record, the re-walk and the fixture, so splitting would cost more than it saves). Launch only after T-6433 lands, on top of it: both edit
`spread_group`'s second loop and parting.rs; never beside another tree in net/spread.rs.

VERDICT: simplest (within today's storage; per-track rails, T-5489, is simpler still and someday)
