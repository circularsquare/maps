Size: about 90 min, one landing

**Her answers 12-13 (asks -109, -110), build to these:** (1) a station edit moving a loose-ended carried-on track
sideways all the way to its loose end: "oh ok. yeah that seems fine, as long as it doesn't introduce a new kink at the
end" (so the loose end must show no new kink; a test shows it). (2) the small drift of a double drawn onto other track
straight ahead: "uhhh yeah i think keep as is?" (out of scope; leave it).

**Call 3 (orchestrator 18, 12-13, design round artifacts/trainworld/claude-reviews/t6433-design.md; replaces call (1)'s obstacle list):** only track the push does not already cover is an obstacle. An even push holds across every node, forks included and onto every arm, along all track its station's stored push already covers plus the stroke just laid (the Covered set), holds open to a loose end, and closes with its normal return curve just before the first track it does not cover. Nothing added later on held track (fork, branch, station, continuation) ends or moves the hold. t6115 keeps its expectations; the later-station test becomes "keeps the hold through it", plus a branch cut into the held stub moves no stub rail. R85 wording as in the design file.

**Calls mid-build (orchestrator 18, 12-13, on the Code written review artifacts/trainworld/claude-reviews/t6433-code.md, two PLAN CHANGEs):** (1) Hold every even leg's push to its first obstacle (fork, station, ramp, track it meets, or loose end), not only legs that end loose, so a continuation, branch or station drawn later onto the stub never flips it back to the 4x-full S and never moves its far part sideways (existing rails stay put; her single-track principle). This also ends the small drift of a double drawn onto other track; her "keep as is?" on that (ask -110) was about not spending work on it, and this removes the case rather than adding a special one. The walk stays bounded by that first obstacle. (2) `even_hold` shares `first_even`'s leaving-leg test (one copy of the rule), so a same-count stroke ends on its click.

**Plan check fixes (notes/T-6433-check.md, build these too):** (a) the even re-walk to the loose end must not branch:
past `at + 4.0 * full + SPREAD_CLEAR_M`, extend only the main way along `track_step`, stopping at the first fork,
station, ramp or loose end (no unbounded `way_out` walk). (b) `route_op_plain`: guard on `shift + p != 0.0`, not
`shift != 0.0`, and widen by the drawn offset, so a pushed single track with zero shift still moves. (c) handle drawing
from open ground onto a station end (`free == [true, false]`) the same way as off one, mirroring `offs_b`.

# T-6433 plan: a track drawn straight ahead off a station keeps its offset

Read-only plan, 12-13, against master d6e4c472b; nothing was run. Paths are under `trainworld/sim/src/track/` unless
they start with `trainworld/`. Sources: T-6414's worker report r-03fd3a17 (the 8800 measurement and its named cause),
notes/T-6414-plan.md (calls 1-4 and orchestrator 10's L2 drop at its top), DECISIONS Track 12-13 (-50/-51).

## Where the wobble comes from
Not `end_eases` and not `laid_lens` (L2 was never built). On her shape (double off a side quad's top two, far end
clicked straight ahead on open ground, 600 m) the near end owes no ease and the far end has none. Two moves of the
same 3 m are summed with different shapes:
- **The stroke** (wasm/route.rs `route_end_targets` -> `end_target_offs`, then `route_op_plain`'s `lay_verts`): the
  start is shifted onto the tracks' *unpushed* middle (`end_target_offs` subtracts `push_at`, T-5880), but a free end
  stays at the click, which is in the *drawn* frame. So the laid line climbs 3 m, from the unpushed tracks to the click:
  a lead-in on the quad's heading, then one arc through the end (T-418).
- **The station's push** (net/spread.rs `spread_group`): T-6414 holds it from the joint, then closes it on the S of
  `push_at` (two arcs) over at most 4x full, about 435 m here (the Hard arm with nothing in reach, or the Loose arm
  capped at `max`). That is where her figure bottoms out.
- `Rail::stored_at` adds the two (drawn.rs). An arc rising and an S falling over different lengths: +0.3 m at 100 m,
  -0.46 m at 435 m, back to the click at 600 m. Master's S was 1x full, hence 2.5 m.

## Simplest model and invariant
- **Invariant:** a stroke is laid in one frame at both ends: the unpushed one. Where a station's even push carries
  onto a track that ends loose, the push holds to that loose end. Drawn = laid + push is then the stroke as clicked,
  straight from its real start (the pushed tracks at the joint) to its real end (the click): her "stored as single
  tracks" (DECISIONS 12-13).
- The push stays stored once in `Station::spread` (T-5880): deleting or re-spreading the station still moves both
  sides of the joint together. No ease or base offset holds a push.
- **Why nothing simpler:** the route side alone (free end moved into the unpushed frame) leaves the S: drawn 7 -> 4 m,
  worse. The spread side alone (hold to the loose end) adds the climb: drawn 7 -> 10 m. Matching the push's shape to
  the stroke's arc needs a second copy of the route's fitting rule inside `push_at`. Laying the stroke in the drawn
  frame with no push on it is T-5880's jump when the station goes. The true model is per-track rails (T-5489).

## Changes
- **net/spread/parting.rs:** a named tolerance for "pushes agree" (today the literal 1 mm in `first_even`), and
  `Network::even_hold`: for the tracks a stroke starts on at a joint, the one push `d` their station holds there
  (every track pushed by the same station by the same `d` within that tolerance, and the joint within
  `within_full_spread` of the platforms, which is `first_even`'s own distance test), else none.
- **net/spread.rs `spread_group`:** when `first_even` names a leg, its re-walk has no reach limit, so a loose end past
  4x full is found; the **Loose arm** then holds open to the loose end (`Return::Open`, hold = end, no S) whatever
  the room. The Hard and Station arms and the non-even case stay as they are; the T-5088 pass already keeps outer
  loose lanes open beside a held inner one.
- **wasm/route.rs `route_end_targets` / `route_op_plain`:** `route_end_targets` also returns the start's `even_hold`
  when the far end is free (read from `end_target_offs`'s picks; route.rs keeps no copy of the rule). `lay_verts`
  then lays the stroke from the *drawn* start (shift + p) through the player's PIs to the click, and the existing
  `moved_left` back to the centre line moves it by -(shift + p), so the tracks' base offset stays `shift` and the
  free node lands at the click minus p. `route_shift`'s preview labels (wasm/draw.rs:227) sit on the drawn line.
- **docs/track-rules.md R85:** "...run straight on, to their loose end if they end loose; others close up as at any
  station." R5's check column adds the new test. **DECISIONS.md** Track: the 4x-full lie now covers only legs that
  meet track; a stroke from evenly pushed track to open ground is laid in the unpushed frame.
- **Changelog** (area track, `--fix`, `--note "fixes unreleased T-6414"`): only if T-6414 has shipped by landing.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `first_even` | net/spread.rs:1172; def net/spread/parting.rs:37 | parting.rs |
| even re-walk reach, Loose arm | net/spread.rs:1173, :1196-1207 | `spread_group` |
| `Return::Open` / `Loose` | net/spread.rs:1199, :1203, :1214, :1243-1256 (T-5088 pass) | `spread_group` |
| `within_full_spread` | ends.rs:340 (`opened_spreads`); def net/spread.rs:1508 | net/spread.rs |
| `route_end_targets` | wasm/route.rs:1214 only; def :1706 | route.rs |
| `end_target_offs` | wasm/route.rs:1711, :1713 only | route.rs |
| `moved_left` | wasm/route.rs:1268; wasm/draw.rs:231-232 | draw.rs |
| `route_shift` | wasm/route.rs:115, :1215; wasm/draw.rs:227; wasm/crossings.rs:547 | route.rs |
| held pushes (longer on loose legs) | as T-6414-plan.md's "Stored pushes" row; `spread_clear` net/spread.rs:1293 samples them | `Station::spread` |

## Deletes
- The 4x-full S on an even leg that ends loose (it holds open instead). The literal 1 mm in `first_even` (named).

## What the player will see
A single or an evenly spaced pair drawn off a station's end into open ground runs where the station's tracks are, in
a straight line to where it was clicked, with no drift in or out. Track drawn onto other track is unchanged, including
the 80 m bend she approved (`end_eases`, not touched here). Track already laid keeps its shape until its station is
edited. No new text.

## Not asked for
- Deleting (or placing) a station now moves a loose-ended track carrying on from it sideways all the way to its loose
  end, 3 m on a side quad; today it moves only its first 400-ish m. Is that fine?
- A double drawn off a station onto other track straight ahead still drifts a little (the push's S against the stroke
  and its end ease). Fixing it changes the start or last-80 m bend she approved. Leave it?
- Idea: the 4x-full cap could go for legs that meet track too if the clearance sampling were made cheaper.

## Edit time
The even re-walk walks to the leg's end node, linear in its pieces, once per spread compute. `spread_clear` samples a
held push every 5 m: a 600 m stub about 120 samples (today about 90), a 5 km one about 1,000. No new whole-world scan.

## Derived state
None. The push is stored once on the station; the stroke's laid line is stored on its piece as today.

## Production files (for --files)
- trainworld/sim/src/track/net/spread/parting.rs#first_even#even_hold
- trainworld/sim/src/track/net/spread.rs#spread_group
- trainworld/sim/src/track/wasm/route.rs#route_end_targets#end_target_offs#route_op_plain
- trainworld/sim/src/track/wasm/draw.rs (route_shift preview labels, if needed)
- trainworld/sim/src/track/wasm/spread_tests.rs#t6414_a_double_off_a_quad_carries_straight_on#check_held_single (and the new test)
- trainworld/docs/track-rules.md (R85, R5 check column), trainworld/DECISIONS.md

## Tests, done command, fixtures
Write first, run `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6433` on master's code; it must fail.
- **New `t6433_a_double_drawn_straight_ahead_off_a_station_keeps_its_offset`** (spread_tests.rs, T-6414 test 1's
  `quad_end(TEMPLATE_SIDE)` and `set_route_join`, far click at the pair's *drawn* middle + 600 m straight ahead). Must
  show: every 5 m, each track's `track_off_at` stays within 2 cm of its value at the joint (master: 2.5 m; T-6414:
  0.46 m); the far end's drawn middle within 1 cm of the click; the stored push held to the loose end; after
  `remove_station` both joints met within 1 mm (T-5880).
- **Expectations that change** (rewrite, don't loosen): T-6414 test 1's `p.s[1].abs() < 1e-3` and `p.l[1] >= full`
  become "held from the joint to the loose end, no S"; `check_held_single`'s `onto.s[1].abs() < 1e-3` becomes "held to
  the single's loose end" (it serves t6414 tests 2-4, whose singles end loose).
- **Stop rules:** any other failing test (t6115, t6183, t6197, t5880, t6070, t6233, t6186, t5088, t5089, t6394,
  branch_tests, mend_tests, offset_tests, connect_tests, passing and loop tests), and any new `NoRoomToSpread`: stop at
  the first, report test, expected, got, and which you think is right.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `node trainworld/checks/gates.mjs --change fix`.
- **Budget:** "Trip figures, sim" without `--full` (only loose stubs lose an S); orchestrator's NYC figure diff at
  landing. No WASM build, game run or benchmark.

## Estimate and builder
Gemini Neon. Similar: T-6414 L1 (+144/-122, a day of mid-build calls), T-6394 71 min start to landing. About 40
production lines in, 10 out, one new test, two rewritten helpers: **75-95 min**. Never beside T-6121 or another tree
in net/spread.rs `spread_group`.

VERDICT: simplest (within today's storage; per-track rails, T-5489, is simpler still and someday)
