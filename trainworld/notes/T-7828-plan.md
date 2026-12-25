# T-7828: track drawn beside a curve gets one curve, so its ramps fit

**Call made mid-build, 12-25 17:09 (orchestrator, to the landing agent):** both limits on which stored arcs may join are part of the rule. (1) Their plane radii match within 1% (`JOIN_RADIUS_REL`; 2% before). (2) The arcs under `MIN_CUT_ARC` between them turn the heading by at most 1e-4 rad in all (`JOIN_KINK_RAD`). The second one is needed because short arcs no longer count toward the joined curve's turn or circle: something has to refuse a group whose headings don't add up. A refused join only gives the corners the game gives today, so a limit that is too strict costs smoothness in a rare case and never lays something wrong. Anita's Manila curve still joins with both (1,804 m, 0 of 50 up at Pasig).

**Call made mid-build, 12-25 15:34 (orchestrator, to t7828):** Review of the diff: C:/Users/anita/projects/maps/artifacts/trainworld/review/t7828-T-7828-code-written-20261225153201556675-opus.md. Fix all four findings; read each finding's Fix line. The rule behind 1 and 2: where no arcs were joined, the line must come out exactly as on master (stored corners, master's test, no split over 90 degrees, per arc). Where arcs were joined, a later turn-in with a smaller radius must not beat the stored look's nearest one. For 3, take the circle from the two ends and the total turn, replacing both averaging blocks. For 4, judge the first look by the route's own minimum radius (route_min_radius), so tram and busway are right. Extend beside_ends_inside_a_curve by two rows only: a single unjoined curve over 90 degrees keeps its one corner, and a joined curve over 90 degrees gets the fewest equal corners. When that test and check pass, stop and report 'Code written' with what a line without joined arcs does now, argued from the code; I have it read again before the full run, the r2.mjs replay of Anita's Manila save and the before/after pictures.

**Call made mid-build, 12-25 15:45 (orchestrator, to t7828):** Second review: artifacts/trainworld/review/t7828-T-7828-code-written-20261225154307470486-opus.md. The four are fixed; one new fault: straight track with several joints or ramp ends gets a false corner hundreds of metres long, because tiny rounding arcs are joined before the length test. Settled as one rule: only stored arcs of at least MIN_CUT_ARC can be joined, and only when their plane radii match within a small percentage as well as lying on one circle within 0.02 m. Shorter arcs and tiny straights between two such arcs are passed over; they never start, end or shape a joined curve. So a straight with kinks gives no corner, exactly as on master, and two slight curves of different radii keep a corner each. Add one row to the same test: a diagonal straight with two ramp ends or joints about 400 m apart gives no corner. The leftover on shrunk arcs isn't worth more code. When that test and check pass, go straight on: rebase onto master, agent_cargo.py test --full, WASM, edit-work.mjs --saves typical then big, held-saves, the r2.mjs replay of Anita's Manila save, the before and after pictures (beside-before.png, beside-after.png, same view, with Pasig River Ferry in it), a changelog item and gates. Any changed expectation in an older test: report expected and got first.

**Call made mid-build, 12-25 16:46 (orchestrator, to t7828):** The last read before landing (artifacts/trainworld/review/t7828-T-7828-final-20261225164342847681-astra.md) found two real faults, both only in the joined path of net/beside.rs. (1) cut passes every slice between two arcs to joined_circle, and delta sums their turns, arcs under MIN_CUT_ARC included: a short arc must never shape a joined curve, so only the arcs that are joined count toward its turn and its circle, and an arc under MIN_CUT_ARC that turns the other way between them is bridged like a tiny kink, within JOIN_ARC_TOL, or stops the join. (2) line 100 takes the minimum radius from self.route_kind, but high-speed sits in route_hsr: use self.route_kind_of(tracks), as route.rs:1140 does. Test rows in beside_ends_inside_a_curve: the review's example for (1) (two left arcs of 1,000 m radius, 10 m each, a 0.1 m right arc of 500 m between: joined at 1,000 m or not joined, never 1,015 m), and the joined 120 degree curve now checks center and radius of both corners, not only their count. Runs with nothing joined stay exactly as on master. Then that test, check, WASM, the Manila replay again (0 up at Pasig), gates, and report. Skip the full Rust run, edit-work and the held saves: the landing agent runs them.

**Her words, 12-25 afternoon** (Manila, saves day 66 and 70, diagnostics 51): "if i try to extend it with one click past pasig ferry station, past the river that it has to ramp over, then i zoom into pasig ferry station, oh no, the
track clearly clips through the existing platform. thats not good. it should bend aroudn it, like it usually does. (it does handle it properly on the next station, comandante.)"

Files in `artifacts/trainworld/scratch/t7828/`: both saves, the diagnostics, and scripts that replay her clicks on day 66 (`r2.mjs`, `joined-arcs.mjs`, `replay.mjs`, `load.mjs`). A builder copies them to its own scratch folder and changes
the WASM and save paths.

Later, told the cause: "oh ok. yeah i guess there wasn't really a bug then, it was just a slightly unintuitive ramping behavior." Kept, since the same cause makes the curve tighter (115 km/h beside a 160 km/h line).

## Cause (replayed on her save)

- The new track isn't on the platform's level. It is one level up (8 m) from about 490 m before Pasig River Ferry, over the platform, to the river. The line beside it stays on the ground past the station and climbs 180 m after it. A
  station moves out only tracks on its own level (R87), so nothing bends. Comandante St is past the river, where the track is down again.
- It climbs early because no ramp fits later on. The neighbour's curve is one 1,796 m curve, stored as several short arcs, cut where its own ramp and joints are. `beside.rs` `cut` makes one corner of each arc, and a ramp has to
  fit inside the arcs it meets (`bridge.rs` `slice`). `lay` finds no place, `route.rs` lifts the clicked end instead (`raise_end`), and the track stays up all the way to the river.
- The same short corners give the new track a 925 m curve beside the neighbour's 1,796 m one, so trains would be held slower there.
- 5 first clicks by 10 second clicks: 27 of 50 are up at Pasig. Plain routes over the same ground, not beside: 0 of the 17 that were laid.
- **The fix, tried through the present game's own route call**: the laid corners given back as clicked corners raise it again wherever it was raised; with the arcs of one curve joined into one corner, all 16 pairs tried stay
  on the ground at Pasig.

## What the player will see

Track drawn beside a curve follows it as one smooth curve, climbs just before the river as any track does, and bends round the platforms it passes on the ground.

## The change

1. `cut`: arcs that run on from one another become one arc before corners are made of them: one corner where the tangents at its two ends cross.
   - **Same curve** is judged in the plane, by curvature and centre: turning the same way, and the joined arc within 0.02 m of the stored ones all along. Ground radii differ a little with latitude, so they aren't compared; the corner's
     ground radius comes from the plane radius at the joined arc's middle, as `cut` does now.
   - **A straight of a few centimetres between them** (from rounding when a curve was split) doesn't part them, by that same 0.02 m.
   - **A joined curve turning more than 90 degrees** (`PI / 2`, as `tangent_arc` has it) is cut into the fewest equal arcs of at most that.
   - **What lays today still lays**: one longer corner can leave a start that comes in less room, or a tight inside curve too little easing. Where `beside_ends` finds no clean line with the arcs joined, it looks once more with them as stored.
2. Nothing else: the ramp search, the spread, the bundle, the strings and what a save stores stay. **No rule row changes** (R87, R89, R90 hold as written).
3. No other code joins arcs (checked), so `cut` is the one place.
4. The comment at `beside_ends` naming T-1722 stays true.

## Edit time

The same searches over fewer corners. The second look is at most 17 small fits, only where the first finds nothing. No count.

## Done

- Her clicks, replayed as `r2.mjs` does (5 by 10): none that is laid is up at Pasig, none refused that master lays, and the new track moves out round its platform as at Comandante St. Its curve there is within 1% of the neighbour's
  radius plus or minus the spacing. One screenshot at Pasig on her save, zoomed in as hers.
- `beside_ends_inside_a_curve` extended (a new test would need a rule row): beside a curve stored as three arcs, one of them ramped, on the inside and the outside, the new track has one corner there.
- No other expected result changes; if one does, stop and ask.
- Left alone: a curve made of different radii still gives a corner each. Nobody has hit that.

Stops and waypoints: not touched. Files: `wasm/beside.rs#cut`, `#beside_ends`, `wasm/beside_tests.rs`. About 50 minutes. Second check `notes/T-7828-check.md`: pass with fixes, all in above. The first plan (copy the neighbour's heights) failed its check, `notes/T-7828-check1.md`.
