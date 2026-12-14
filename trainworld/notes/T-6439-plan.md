# T-6439 plan: the I3 check finds a rail by its own track, not within 30 m of a centre line

Written 12-13 against master 768f90983 (T-6414, 97a46b75b, landed after her build ebd40a6b1). Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`. Nothing here was run. One landing.

## What the code says
- The banner comes from I3, `EditProbe::rails_kept` (invariants.rs). For each rail point sampled before the edit, it
  works out where the point should be now, then asks `Network::rail_gap` how far the nearest rail of the pieces near
  the edit lies from it.
- `rail_gap` skips every piece whose centre line is more than 30 m from the point (`off > 30.0 * k`), and starts
  from `f64::INFINITY`. So "inf cm" means one of two things, and nothing else:
  - (a) the point is more than 30 m from every nearby piece's centre line, or
  - (b) the point is NaN: `f64::min` drops a NaN distance, so NaN also reads as inf.
- (a) is true by construction for the outer track of her bundle. 13 tracks at 4 m put track 0 24 m from the centre
  line (`params::outer_offset_m`), and each island strip between it and the centre adds 6 m (`PLATFORM_STRIP_M`).
  With one platform on that side it is at 30 m; with more it is further out. So every checked edit at piece 346's
  ends reports track 0 as moved inf cm, while the rail sits exactly where it was. That matches "it mostly looks fine
  on screen" and "red banners show often".
- (b): no NaN source found. `push_at` (net/spread.rs) gives NaN only for a push with `d == 0`, and `spread_group`
  makes pushes only for |d| >= 1e-6.
- invariants.rs is unchanged since ebd40a6b1, so (a) still happens on master for any rail more than 30 m off its
  centre line. One exception: if T-6414 made her gesture also re-spread the station (`Op::Spread`, which
  `moves_rails` skips), her exact gesture may stop showing the banner while the fault stays. Step 1 tells.

## Simplest model and invariant
- **Invariant: I3 measures each sampled rail point against its own track first (the piece or split part holding it,
  same key). Only a point that misses its own track is measured against every track of the near pieces, with no
  distance cutoff.**
- The point's own rail is already in hand: `rails_kept` builds `net.rail(part, p.key)` to work out the allowed move.
  Reading its position costs nothing extra. On a clean edit no point reaches the search.
- The general rule: how far a piece's rails reach from its centre line is read from the rails, never guessed with a
  fixed number. A piece's rails can lie up to 7.5 pitches (16 tracks) off its centre line, at up to 20 m pitch
  (`TRACK_PITCH_MAX_M`), plus station pushes.
- **Why nothing simpler works:**
  - A bigger constant is another guess, and it still fails for 16 tracks, a wide pitch, or several platforms.
  - Dropping the cutoff alone is right, but every point would then pay a projection plus every track of every near
    piece, on every test edit and every 8800 preview. Own track first is cheaper than today.
  - A per-piece reach (as the app's `edgePad` keeps) would be a second derived value to keep in step with the rails.
- **NaN:** a point whose gap is not a finite number within `RAIL_KEPT_M` is a break. A NaN must never pass, and its
  detail says the rail position is not finite instead of printing "inf cm". After the fix, NaN is the only way left
  to get a non-finite gap.

## Steps
1. **On master, about 10 min, before any edit.** Add a one-off `#[ignore]` probe in wasm/mend_tests.rs, `t6439_probe`.
   It loads artifacts/trainworld/scratch/orchestrator/fetched/niigata-day-26.save with `load_real`, as `t6416_...`
   does. It prints:
   - piece 346's track count, and each track's largest |`Rail::off_at`| over I3's five sample chainages (len*j/6);
   - every piece with 10 or more tracks, in case ids moved on load.

   Then it replays her gesture: a double drawn off piece 346's loose end on its two middle tracks
   (`set_route_join`, then `preview_route`, then `add_route`, as connect_tests.rs `t6422_...` does). It prints
   `invariants::take_noted()` after the preview and after the edit (call `allow_invariant_breaks` first).
   - **It reproduces** if an I3 "inf cm" is noted, or track 0 lies more than 30 m off its centre line. Go on to step 2.
   - **Stop rule:** track 0 within 30 m at all five samples and no I3 noted: stop and report the printed numbers.
     The 30 m cutoff is not her cause, and the NaN path is the lead. Build nothing.
   - If the gesture can't be replayed in 2 tries, the offsets alone decide.
   - The probe is deleted before landing.
2. **The regression test, run on master first.** Add it in invariants_tests.rs (see "Tests"). It must fail on master
   with an I3 "inf cm" before the fix. If it passes on master, stop and report: the fixture misses the fault.
3. **The fix** (invariants.rs):
   - `Network::rail_gap` becomes the one measure, `pub(crate)`. It takes the point, its own (piece, key) when that
     piece is live and has that key, the near pieces, and the caller's tolerance.
     - It reads the own track at the chainage the point projects to on that piece. Within tolerance: that is the
       answer.
     - Otherwise it returns the nearest of every track of every near piece. No distance cutoff, and NaN is kept, not
       dropped.
   - `EditProbe::rails_kept` passes `(part, p.key)` and `RAIL_KEPT_M`. It notes a break when the gap is not a finite
     number within `RAIL_KEPT_M`, saying "not finite" for NaN.
   - Update the module doc's I3 line: "within 1 cm of their own rail, or of a rail of the pieces near".
4. **Fold the test copy** (wasm/offset_tests.rs): `assert_rails_kept` loops its points through `Network::rail_gap`
   with the before-snapshot's `(e, key)` as own, every live piece as near, and its own `max_mm` as tolerance. Its
   copy of the search, and its 30 m cutoff, go.

## Readers, from a search (each with one owner)
- **`Network::rail_gap`**, owned by invariants.rs: defined at invariants.rs:286, called only at invariants.rs:520.
  After the fix it is also called by `assert_rails_kept`.
- **The 30 m cutoff:** invariants.rs:291 and wasm/offset_tests.rs:1271. Both go.
- **`assert_rails_kept`**, owned by wasm/offset_tests.rs (defined at :1263). Callers, unchanged:
  - wasm/connect_tests.rs:487, :597, :690, :737;
  - wasm/offset_tests.rs:1315, :1328, :1345, :1349, :1351, :1364, :1375, :1379, :1386, :1405, :1409, :1427, :1942,
    :2147, :2168, :2222, :2250, :2258, :2336, :2555, :2577, :2592, :2603, :2620;
  - wasm/spread_tests.rs:1892.
- **`RAIL_KEPT_M`**, owned by invariants.rs:22: read at invariants.rs:521 and wasm/t4112_tests.rs:69. Unchanged.
- **Read only:** drawn.rs `Rail::pos_at`, `Network::track_pos_at` (drawn.rs:383), net/paths.rs `Network::project`.
  The spread_tests.rs `rail_gap_m` closures (:3553, :3683, :4169) measure between two named rails. They are not this
  search, and stay.

## Same shape elsewhere
- **Built here:** invariants.rs `rail_gap` and wasm/offset_tests.rs `assert_rails_kept`, the only two fixed-radius
  rail searches.
- **Not the same fault:**
  - app/src/map/snapIndex.ts `edgePad` already derives its pad from the rails.
  - net/spread.rs `lanes_around_in` bounds a search for pieces beside, not rails, by `MAX_TRACKS * LANE_GAP_M`.
- **Same shape, not built here:** net/spread.rs `spread_clear` pads its grid search, and sizes each neighbour, with
  `outer_offset_m(n)` at the default 4 m pitch. A neighbour laid at a wider pitch (up to 20 m) can reach past that,
  so a spread could pass the clearance check while running into it. That changes which spreads are refused, so it
  needs its own test. I'm unsure a player meets it, so it goes as an ack, not a task: "spread clearance reads
  neighbours' real width (`Tracks::outer_off_m`)".

## Deletes
- The fixed 30 m cutoff in `Network::rail_gap` (invariants.rs) and in `assert_rails_kept` (wasm/offset_tests.rs).
- `assert_rails_kept`'s own copy of the nearest-rail loop. It calls the shared measure.
- The step-1 probe `t6439_probe` in wasm/mend_tests.rs.

## What the player will see
Nothing in a published game: I3 runs only on 8800, in dev builds and in tests. On 8800, editing next to a wide bundle
with platforms no longer shows the red "rail moved inf cm" banner. A real move further than 30 m now shows its real
distance, and a NaN rail says "not finite". No player text and no changelog item (internals).

## Not asked for
Nothing. Idea, not built: the 8800 banner could name the piece's track count and the point's distance from its centre
line, so the next false alarm is quicker to read. It isn't needed once the search has no cutoff.

## Edit time
- No whole-world scan, no loop over stops, pairs or lines, and no cache skipped.
- With checks on (tests, 8800), each sampled point reads its own rail once. Today it projects onto every near piece
  and reads every track within 30 m. Less work per edit and per preview.
- The no-cutoff search runs only for points that miss their own track: none on a clean edit.
- Release builds: I3 is off, so no change.

## Derived state
None. The measure reads the stored rails on each call.

## Production files
- trainworld/sim/src/track/invariants.rs#rail_gap#rails_kept (and the module doc's I3 line)
- trainworld/sim/src/track/wasm/offset_tests.rs#assert_rails_kept
- trainworld/sim/src/track/invariants_tests.rs#t6439_an_outer_rail_past_30_m_keeps_its_place
- trainworld/sim/src/track/wasm/mend_tests.rs#t6439_probe (step 1 only, deleted before landing)

## Tests
- **New, invariants_tests.rs `t6439_an_outer_rail_past_30_m_keeps_its_place`.**
  - Fixture: `scenes::straight(13, 2000.0, &[(1000.0, "S")])`: 13 tracks with an island station across them (docs/test-scenes.md).
  - Precondition it asserts: track 0's drawn offset (`Rail::off_at`) at the station is more than 30 m. That keeps
    the test meaningful.
  - Then it draws a double off the piece's east end on its two middle tracks (`set_route_join`, `preview_route`,
    `add_route`, as `t6422_...`). The end is far enough from the station that no re-spread is in the op.
  - It must show: the preview and the edit note no I3. The world's own `test_noted_clean` and its drop check assert
    this, with no extra assert needed. On master it fails with I3 "inf cm".
  - If `straight` won't lay 13 tracks, or track 0 stays within 30 m, in 2 tries (track count, station place), stop
    and report the shape needed.
- **Existing:** every `assert_rails_kept` caller passes unchanged. Their figures are kept: the fold changes only the
  search, not the tolerance.

## Done command, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6439_probe -- --ignored --nocapture` (step 1, on master)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6439` (step 2 on master, then after the fix)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (whole sim suite: every test edit runs I3)
- `node trainworld/checks/gates.mjs --change fix`
- Budget: Rust tests only. No WASM build, no app typecheck, no game run, and no NYC figure diff (routes, capacity
  and the service are untouched).

## Estimate
- Similar finished sim fixes by Astra: T-6416 (her save plus a fix) 7.2 min, T-6423 10.4 min, T-6145 14.8 min, T-6422
  12.5 min (notes/agent-tokens.jsonl).
- This one adds a probe compile and a full suite run, about 60 lines in all: **about 30 min**. If step 1 stops it,
  about 10 min.
- **Builder:** Astra (codex_agent.py).

VERDICT: simplest
edit time ok
derived state: none
visible: no 8800 false "inf cm" banner beside wide bundles; nothing in a published game
gaps: spread_clear's default-pitch neighbour bound, same shape, unsure a player meets it; filed as an ack, not built
