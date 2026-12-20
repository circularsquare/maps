# T-7261 plan: no edit places or builds a curve tighter than its track allows

**Call made mid-build, 12-20 13:21 (orchestrator, to t7261):** The watch saw agent_cargo.py test t7261_ fail 3 times in a row. Stop retrying. If it is the step-1 test on her Sao Paulo save and no piece there shows the off-centre tight curve, that is the plan's stop rule: report what you found. Otherwise report now with the failing test's name, what it expected and got, what you changed between the runs, and your read of which is right. No further runs before that report.

**Call made mid-build, 12-20 13:30 (orchestrator, to t7261):** review findings: trainworld/notes/T-7261-review.md (Opus): the production code is correct; master refuses that outward shape too. Fix only the test setup of t7261_inside_track_curve_is_refused: give the outward case a corner whose rail is at least 31 m. Then run t7261_her_sao_paulo_hairpin after the fix, the full agent_cargo.py test --full, and gates.mjs --change fix, and report. A failing test: fix your own code and keep going; ask before you change an existing test's expected result, loosen a check or change a rule.

**Call made mid-build, 12-20 13:39 (orchestrator, answering t7261's question 1):** Neither as asked: no gate override. The curve limit is a track rule a player meets, so it belongs in track-rules.md. Add one row (next free id) with this wording, which only states the existing rule from track-and-service.md 6.1: 'No track is drawn or built tighter than its kind's smallest radius, on every track of a bundle, not only its centre line.' Fold your three tests into at most two if they overlap, and name them in that row's test cell, code cell naming check_edge. Anita is asked to OK the wording before landing; carry on and report. Question: "gates.mjs --change fix refused the 3 new T-7261 track tests as unnamed in docs/track-rules.md (t7261_her_sao_paulo_hairpin, t7261_inside_track_curve_is_refused, t7261_construct_refuses_a_tight_blueprint). The approved plan says 0 rows added/removed/rewritten in track-rules.md because the curve limit lives in track-and-service.md 6.1 (nearest rows R89 and R90 already have 5 checks; R104 has 4). Options: (1) leave track-rules.md untouched per plan and let orchestrator override the gate, or (2) add a curve-limit row in track-rules.md naming the 3 tests. I would pick (1) to keep the plan settled T"

Written 12-20 against master d853138c7, from Neon's diagnosis (notes/T-7261.md), checked against the code. Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`. Nothing here was run. One landing, about 60 min, Gemini Neon.

No goal is made less true (9b): every new refusal says "curve too tight", which Track 4 and Track 9 list. The plan does
what she asked (9c); it is narrower than Neon's proposal (see "Why nothing simpler").

## Simplest model and invariant
- **Cause, as far as the code shows.** `Network::check_edge` fits only the piece's centre line. A track stored off that line
  (`TrackRec::off`, and the stored ease profile `TrackEase`) is never checked. Drawing from a track that sits off its
  piece's centre (a station's outer track) stores the centre line moved outward by `aim[0]` and puts the track back on the
  inside with `off` (`route_op_as`). The centre line passes at 25 m while the rail runs much tighter. The draw preview then
  labels the rail line (`preview_route` moves `verts` back by the shift), which matches the 11 and 17 km/h tags in her
  picture (11 km/h is a radius of about 8.5 m). Plan-time checks exist only for 3+ tracks (`tight_inner`) and Add a track
  (`tight_for`). Neon was unsure which path made her piece; step 1 settles that on her save before any code changes.
- **Invariant (one owner, `Network::check_edge`):** on every arc of a piece, every track whose laid offset (own offset plus
  stored eases, `track_laid_at`) lies more than half the default spacing (`TRACK_PITCH_M / 2`, 2 m) inside the centre line
  has ground radius minus that offset at least its kind's `min_radius`. Tracks within 2 m are covered by the centre line's
  check, as today: a standard double at 25 m stays legal, and a piece of 3+ tracks needs the 29 m it needs today. So the
  rule players already have is unchanged; it now holds for every track, every edit path, in one place.
- **Construct builds no curve problem.** `apply_checked_core` forgives problems already there before the edit (the `before`
  list). It no longer forgives an `Issue::Geom` on a piece whose built track count (`built_tracks`) the edit raises. That
  closes "i can construct it too" for tight blueprints an older save already holds.
- **Why nothing simpler works.** Checking each track in each tool (Neon's list: draw, reshape, move, track count, double
  up, crossovers) repairs eight places and misses the ninth. The final check sees every edit. Without the Construct
  clause, old tight blueprints stay buildable, which is half of her report.
- **Kept out, on purpose:** station spread pushes (R104 and the station's own curve check own those; counting them would
  refuse stations on 25-30 m curves that are allowed today, a visible change); ease lengths after a reshape squeezes them
  (R89's `min_ramp_len` sets them at lay time; a squeezed ease is an S, not this bug); folding `tight_for` (it refuses
  with its own message and is stricter: it counts a new track 2 m in, so it would change when Add a track refuses).

## Steps
1. **Her save first (stop rule).** New ignored test in wasm/mend_tests.rs, loading her Sao Paulo save from
   `artifacts/trainworld/scratch/t7261/fetched/sao-paulo-day-926.save` (env `T7261_SAVE`; the orchestrator copies it there
   from Downloads, `trainsworld-1581360765879713963-1-trainsworld-sao-paulo-day-925-day-926.save`, and lists it in
   docs/test-scenes.md "Her saves"). It finds the station named Palmeiras-Barra Funda (`scenes::station_named`) and, for
   every piece within 300 m, prints: id, kind, built, track count, centre-line least radius, each track's inward laid
   offset on its tightest arc, and the issues `validate` gives it. Run it on master first. **Stop and report** (Ask Anita
   not needed; orchestrator) if no piece there has a track more than 2 m inside a centre line whose radius minus that offset
   is under 25 m: the cause is elsewhere and the plan is wrong.
2. **validate.rs `check_edge`:** after `fit_min`, call a new `Network::tight_track(e, &f) -> Option<usize>` (same file).
   For each arc of `f.pieces` with `k != 0` and `turn() >= MIN_TURN`, and each track of the piece: inward offset = the
   largest of `track_laid_at(e, key, s) * k.signum()` at the arc's start, middle, end, and every `OFFSET_STEP_M` inside the
   arc when the piece has eases. If inward > `TRACK_PITCH_M / 2 + 1e-6` and `ground_radius() - inward < min_radius - 1e-6`,
   return the arc's vertex (`f.piece_at_vertex`). Push `Issue::Geom { edge: e, issue: GeomIssue::RadiusTooSmall(j) }` unless
   the centre-line fit already holds that issue.
3. **world/history.rs `apply_checked_core`:** before the undo, note `built_tracks` of each edge in `der.edges`; after it,
   the edges whose count went up are the ones this edit constructs. The `before` filter keeps any `Issue::Geom` on those.
4. **wasm/route.rs `route_op_as`:** delete `tight_inner` and its two calls (drawn pieces, express pair). The raised `r_min`
   (`route_min_radius`, `outer_m`) stays: it is how the tool lays a wide enough curve, not a check.
5. **Tests** (below), then the step 1 test asserts her piece is now flagged and prints the count of pieces flagged by the
   new check alone on her save, NYC and Tallinn (`city_saves`). The counts go in the report.
6. **Docs.** docs/track-and-service.md section 6.1: after the minimum radius sentence (the "Minimum radius 25 m" bullet), add:
   "A track more than 2 m inside its piece's centre line keeps that radius itself; one nearer is measured at the centre
   line, so a standard double's inside track runs at 23 m." The quad bullet's sentence "A tighter curve is refused
   (`RadiusTooSmall`) when the route is planned, never by the network's check, so tight pieces of 3 or more an older save
   got from Add a track still load and edit." becomes: "The network's check (`Network::check_edge`) refuses any edit that
   leaves such a track tighter, and Construct never builds a blueprint that breaks it; tight pieces in older saves load and
   run as before."
7. Changelog, one raw item (`tools/changelog.py add`, area track, `--fix`): "Track drawn off a station's outer track could
   curve tighter than the minimum radius. It is now refused, and Construct refuses a blueprint that is already too tight."

## Readers, from a search (owner of the curve limit: `Network::check_edge`)
- **`check_edge`**: net/validate.rs:149 (`validate`), :231 (`validate_only`). `validate` callers: world/reroute.rs:438
  (`TrackWorld::check`, every checked edit and preview), bin/realsave.rs:567 (prints, not checked on load), bench.rs:248,
  params.rs:957 (test). `validate_only`: world/history.rs:522.
- **`tight_inner`**: wasm/route.rs:1341 (defined), :1342, :1416. Deleted.
- **`before` forgiveness**: world/history.rs:1522 (edited); :538, :572 (sketches, unchanged); `same_issue` owned at
  world/reroute.rs:683, unchanged.
- **Read only**: `track_laid_at` drawn.rs:544; `built_tracks` compile.rs:405; `fit_min` geom.rs:445; `Piece::ground_radius`
  geom.rs:142.
- **Stays, a second copy of the formula**: `tight_for` addtrack.rs:158 (called at :152), Add a track's own earlier refusal.
- **Construct**: wasm/links.rs `construct_run_ops` -> `commit`; the blueprint quote trials the same edit (`construct_batch`),
  so the quote shows the refusal too.

## Deletes
- `tight_inner` and its two refusals in wasm/route.rs `route_op_as`.
- docs/track-and-service.md: "never by the network's check, so tight pieces of 3 or more an older save got from Add a track
  still load and edit".
- DECISIONS.md 2026-11-30 (T-4776) line "refused when planned, not by the network's check": the orchestrator replaces it
  with "2026-12-20 (T-7261): The curve limit is checked once, in the network's check, on every track more than 2 m inside
  its piece's centre line; Construct never forgives a curve problem on the piece it builds. notes/T-7261-plan.md".

## Track rules
- Rows added 0, removed 0, rewritten 0. No row in docs/track-rules.md states the curve limit; it lives in
  docs/track-and-service.md 6.1 and Goal Track 4. This plan enforces it; nearest rows R89 (ease length for the radius),
  R90 (`tight_for` in its code column, unchanged) and R104 (spread curve never tighter than the kind's tightest), all
  unchanged. A new row would only restate 6.1.

## What the player will see
Drawing, reshaping, moving or adding track whose inside track would curve tighter than the minimum radius (25 m rail,
50 m high speed, 18 m tram) is refused with the existing "curve too tight" message, also in the preview, so the ghost
turns red where it used to show an 11 km/h curve as fine. Construct (and its quote) refuses a blueprint that is already
too tight, with the same message. No new text.

**Older saves.** Nothing changes on load: the check never runs on load (bin/realsave.rs:567 says so), lines keep running,
trains keep the speeds they had. A piece already too tight can be deleted whole, reshaped, or have track beside it edited,
as today (the same problem before an edit is forgiven). Two things are refused until it is reshaped: constructing it if it
is still blueprint, and splitting it (a station on it, deleting part of it), because a split piece gets new ids and today's
forgiveness matches by id. That already happens to older pieces whose centre line is too tight; this adds the ones whose
inside track is.

## Not asked for
- Splitting an old too-tight piece is refused (above). OK as is, or forgive a curve that was already there, matched by its
  centre and radius? That is about 20 more minutes.
- Idea: count station spread pushes too, so a station on a 25-30 m curve whose inside track is pushed in is refused. Want it?
- Idea: Add a track refuses a second track on a 25-27 m curve, while drawing a double there is allowed. Make Add a track
  follow the same rule as drawing (fold `tight_for` into this check)?

## Edit time and derived state
- Edit time ok: per checked piece, arcs times tracks times a few samples (5 m steps only on eased pieces). No whole-world
  scan, no loop over stops or lines, no cache skipped. The Construct clause reads one count per touched piece, only on a
  refused path.
- Derived state: none. Offsets and the fit are read from the stored piece at check time.

## Production files
- trainworld/sim/src/track/net/validate.rs#check_edge#tight_track
- trainworld/sim/src/track/world/history.rs#apply_checked_core
- trainworld/sim/src/track/wasm/route.rs#route_op_as
- trainworld/sim/src/track/wasm/mend_tests.rs#t7261_her_sao_paulo_hairpin
- trainworld/sim/src/track/wasm/spread_tests.rs#t7261_inside_track_curve_is_refused#t7261_construct_refuses_a_tight_blueprint (beside the private `straight_double`)
- trainworld/docs/track-and-service.md (6.1 and the quad bullet)

## Done command and tests
- Tests, each showing one claim:
  - `t7261_inside_track_curve_is_refused` (spread_tests.rs; fixture: its `straight_double`, or the spread end
    of `t6417_a_laid_ghost_from_a_spread_end_is_the_preview_or_is_not_shown`): a single track drawn from the station's
    outer track with a corner turning toward the inside, tight enough that the rail is under 25 m while the centre line is
    over it, is refused with `Geom:RadiusTooSmall` in preview and `add_route`; the same corner turning outward is laid; a
    standard double drawn at 25 m is still laid.
  - `t7261_construct_refuses_a_tight_blueprint`: that refused shape laid as blueprint with `TrackWorld::sketch(op, false)`
    (no check, as an older save holds it); `construct` on it is refused with `Geom:RadiusTooSmall` and nothing changes; an
    unrelated edit beside it is still accepted.
  - `t7261_her_sao_paulo_hairpin` (ignored): step 1, then her piece flagged; prints the counts.
- If an existing test now fails with `RadiusTooSmall`, read its shape: a fixture that lays an inside track tighter than
  25 m gets a wider curve (setup, allowed); a changed expected result is asked first (CLAUDE.md "A failing test").
- Commands: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`;
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7261_her_sao_paulo_hairpin -- --ignored --nocapture`;
  `node trainworld/checks/gates.mjs --change fix`.
- Budget: "Trip figures, sim" row without `--full` and without the NYC figure diff (no route or capacity changes). No
  benchmark, no game run, no held-saves run (the load path is untouched).

## Estimate
- About 60 lines of Rust plus about 90 of tests. Similar recent fixes: T-7258 (+125 lines) and T-7260 (+102) built in 12-15
  min and landed about 45-70 min after launch. **About 60 min**, Gemini Neon; about 15 min if step 1 stops it. Without the
  Construct clause, about 45.

VERDICT: simplest
