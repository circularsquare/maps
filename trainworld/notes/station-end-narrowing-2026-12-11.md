# Fewer tracks off a station's end (her 12-11 ~14:50, ~15:05). Read-only, master 41a006adc/291d15041, nothing run.

## In plain words
- **A double off a 4-track station's end works on master today.** So do a single off a 4-track, and a single off a
  double when you click one of its tracks or bend off to one side. Each new track carries on one station track, the
  station's curve runs onto it, the other tracks end there. T-6115 made this so (12-11 morning; her 8800 build
  0fd3d81e has it). T-6170 (14:28 today) did not take it away.
- **One shape is still refused**: a single drawn dead straight off a double island station's end with no track
  clicked. The game joins that single to both station tracks (a merge), and a merge on the curve is refused (R59).
  Stations whose tracks aren't pushed apart (side platforms) refuse nothing here.
- **Why it reads as a repeat:** T-6170's wording calls the leftover refusal "narrowing", and its translator note says
  "extending fewer tracks off an island station's dead end". That describes the 12-10 refusal she already had
  removed, not what master does. Under her rule, 2 of a quad's 4 tracks is continuation, not narrowing.
- **The 12-10 repeat:** T-5880 (12-10) refused every track-count change at a station's curve. She objected that night
  ("it isn't a track-count change, two single tracks carry on"). The follow-up note said she was right and the
  refusal came from the plan, not from her. T-6115 put it back per track.
- **Fix:** correct the wording (10 min, no code); then make the last refused shape a carry-on: a straight single off
  a station's pushed double end takes one track instead of joining both. About 45-60 min of one agent.

## Evidence: master at a station's dead end
- `ends.rs` `opened_spreads` :286-361, per station-pushed track across the laid end: one partner on the new piece
  (`track_partner`) -> carries on, station re-spread onto it; joined otherwise (`connects_key`) -> `refused`; not
  joined -> ignored. `world/ops.rs` :207-211 makes `refused` into `StationCurve` (was `NoRoomToSpread` before 41a006adc).
- The push reaches the end when the curve back doesn't fit before it (`net/spread.rs` :1178-1184, `Stop::Loose`): the
  usual case, since a station's piece ends 10 m past its platform.
- Double off quad: `wasm/route.rs` `bundle_ends` :2046-2163 links each new track to one free track (`Join::Link`).
  `spread_tests.rs` `t6115_...` :3209 lays (4,2), (4,1), (3,2), (2,1 picked), (6,3), rails within 1 mm.
- The refused shape: `route.rs` `single_track_pick` :1709-1718 (T-3609/T-3956) leaves an unpicked dead-straight single
  off a bare double end `Join::Auto`, joined to both. Asserted refused: `spread_tests.rs` :1622-1636, `offset_tests.rs`
  `t6114_...`. Through stations: a branch on the curve moves past it (E29, `draw.rs` `branch_end`) or `BranchNoRoom`.

## Evidence: history
- To 12-10: allowed; the station's push was copied into the new track's eases (T-5127, 920fe5150).
- 368fd8dc9 (T-5880, 12-10): any end meeting a push refused unless "plain" (two ports, same count). Her answer
  a-2026-12-10-7 refused only turnouts on the curve.
- Her 12-10 ~23:00, a-2026-12-10-28 and her-8800-2026-12-10-evening.md item 2: double off a quad refused.
  T-5880-quad-branch-question.md: "She is right ... The refusal was added by the T-5880 plan, not by her."
- a78010730 (T-6115, 12-11): per-track carry-on, turnouts still refused. S12, a-2026-12-10-39: "a limit to lift later"
  (T-6121).
- 41a006adc (T-6170): no change at dead ends; new `StationCurve` documented as "turnout or narrowing". Cause: the
  issue was worded from a category name instead of the per-track rule, and no doc line says which shapes reach it.

## Every "narrow" wording for this
- `sim/src/track/net.rs:1049` (`Issue::StationCurve` doc) and `world/ops.rs:995` (`SpreadPlan.refused` doc).
- `docs/track-and-service.md:672-673` (working tree, uncommitted): "fewer tracks ... today a pushed dead end refuses it
  as `StationCurve`": wrong, only a merge is refused. Master said "narrowing off a pushed dead end is refused".
- `app/src/i18n/context.json:1224`: "including taking fewer tracks off it ... extending fewer tracks off an island
  station's dead end": wrong the same way. Player string en.json:1226 and track-rules.md R59: no "narrow".
- Other "narrow" uses (corner radii, wedges, test scene `narrow_piece`) mean something else; leave them.

## Fix: the simplest model
- Rule (notes/track-single-unit.md): at a station's pushed end each new track carries on exactly one station track,
  the rest end there. A track joined to two curving tracks (a merge) is the only turnout.
- Words: net.rs:1049, ops.rs:995, track-and-service.md 672, context.json 1224 say that, with no "narrow"/"fewer".
- Code: `route.rs` `single_track_pick` skips the T-3609 `return None` when a station push is non-zero at that end (the
  test `opened_spreads` uses), so `end_pick` links one track. `spread_tests.rs` :1622-1636 flips to laid, one track
  carried; `t6114` needs another refused shape or goes. 45-60 min (T-6115, the bigger per-track change: 60-70 planned).
- Then check whether any player action still reaches `StationCurve`; if none, the issue and string can go (keep
  `refused` for load and mend).
