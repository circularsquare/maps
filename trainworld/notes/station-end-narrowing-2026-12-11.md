# Fewer tracks off a station's end (her 12-11 ~14:50, ~15:05, ~15:15). Read-only, master 41a006adc/291d15041, not run.

## Verdict first: a quad end right after a pushed station, carried on as two doubles or four singles
- **The first piece is still allowed. The second piece from the same end is newly changed, by T-6170 (41a006adc,
  14:28 today).** By reading, not run. The first double or single off the quad's end is laid as on 8800 (0fd3d81e).
  Once that piece is laid, the end has two ports. T-6170 added a `branch_end` arm (`wasm/draw.rs`, `End::Node(j)` with
  `n == 2`, about :1125) for a plain two-port joint inside a station's curve: it slides the new track's start past the
  curve as a branch. The second double (or second single) is then not joined to the quad's free tracks. It lands as a
  junction on the first piece past its curve, or is refused `BranchNoRoom` ("Track cannot branch off just past this
  platform..."). On 0fd3d81e a plain joint fell to `_ => return Ok((end, None))` (unchanged), so `bundle_ends` joined
  the free tracks one to one and `opened_spreads` allowed it (b69d0f7fe: a second double to the end joins the other two).
- `branch_end` never asks whether the branching tracks end loose there. Free tracks of the quad are still pushed at
  the end (t6115 step 2 keeps their pushes), so `hit_on_edge` fires on them as on a carried track.
- **No test on master asserts `StationCurve` for a case 0fd3d81e allowed.** Both `StationCurve` asserts (spread_tests
  :1622-1636, offset_tests `t6114`) were refused on 0fd3d81e too, as `NoRoomToSpread`. The changed case has no test.
  t6115 step 4 picks a carried track (a real turnout, refused on 0fd3d81e), never a free one.
- T-6146 (a3f2a57a4) only filters Auto pairs onto a single's own track (`keep_on_track`). It does not touch
  `bundle_ends` links, so it does not change this case.
- Fix: in that `branch_end` arm (and the `End::Edge` one), slide only when the branching tracks meet a track that
  already carries on across the node. When they end loose there it is continuation: leave the end as clicked.
  Test: t6115 gains "second double onto the free two" and "four singles one by one", each laid one to one. About
  30-45 min. To confirm first: one test run of that case on master.

## Plain words on the rest
- A double off a 4-track station's end works on master, as do a single off a 4-track and a single off a double with
  a track clicked or bent to one side. The single refused shape: a single drawn dead straight off a double island's
  end with no track clicked. It joins both station tracks (a merge on the curve, R59).
- T-6170's words call that "narrowing" ("extending fewer tracks off an island station's dead end"), which describes the
  12-10 refusal she already had removed. Under her rule, 2 of a quad's 4 tracks is continuation.
- Earlier repeat: T-5880 (368fd8dc9, 12-10) refused every track-count change at a station's curve. She objected
  (a-2026-12-10-28: "it isn't a track-count change, two single tracks carry on"). T-5880-quad-branch-question.md:
  "She is right ... The refusal was added by the T-5880 plan, not by her." T-6115 (a78010730) restored it per track.
## Evidence
- `ends.rs` `opened_spreads` :286-361, per pushed track across a laid end: one partner (`track_partner`) -> carries on;
  joined otherwise (`connects_key`) -> refused; not joined -> ignored. `world/ops.rs` :207-211 -> `StationCurve`.
- A push reaches the end when the curve back doesn't fit (`net/spread.rs` :1178-1184): the usual case, since a
  station's piece ends 10 m past its platform.
- `wasm/route.rs` `bundle_ends` :2046-2163 links each new track to one free track. `spread_tests.rs` `t6115_...` :3209:
  (4,2), (4,1), (3,2), (2,1 picked), (6,3) laid, one piece each.
- Refused merge: `route.rs` `single_track_pick` :1709-1718 (T-3609/T-3956) leaves the straight unpicked single `Join::Auto`.
- History: allowed to 12-10 (push copied into eases, T-5127 920fe5150); T-5880 refused all; T-6115 per track; S12
  (a-2026-12-10-39) "a limit to lift later" -> T-6121. Cause of today's confusion: the issue is worded from a
  category ("turnout or narrowing"). No doc says which shapes reach it, and no test covers the second piece.

## Every "narrow" wording for this
- `sim/src/track/net.rs:1049` (`Issue::StationCurve` doc), `world/ops.rs:995` (`SpreadPlan.refused` doc).
- `docs/track-and-service.md:672-673` (working tree, uncommitted): "today a pushed dead end refuses it as
  `StationCurve`" (wrong: only a merge is refused). `app/src/i18n/context.json:1224`: "including taking fewer tracks
  off it ... extending fewer tracks off an island station's dead end" (wrong the same way).
- Player string en.json:1226 and track-rules.md R59: no "narrow". Other "narrow" uses mean something else.
## Fix: the simplest model
- Rule (notes/track-single-unit.md): at a station's pushed end each new track carries on exactly one station track,
  the rest end there. A track joined to two curving tracks (a merge) is the only turnout. Only a turnout slides (E29).
- Words: net.rs:1049, ops.rs:995, track-and-service.md 672, context.json 1224 say that; no "narrow"/"fewer". 10 min.
- `draw.rs` `branch_end`: the loose-end check above (30-45 min, first).
- `route.rs` `single_track_pick`: skip the T-3609 `return None` where a station push is non-zero at the end, so the
  straight single links one track. spread_tests :1622-1636 flips to laid; `t6114` needs another refused shape or goes.
  45-60 min. Then, if no player action reaches `StationCurve`, its issue and string can go (keep `refused` for load
  and mend).
