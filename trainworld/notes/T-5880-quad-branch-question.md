# Extending two tracks of a quad station as a double (her 12-10 evening, report 2)

Read-only answer from master (57cf7d2d7). Nothing run.

## In plain words
- She is right: this is not a change in track count, and nothing in the track model needs it refused. Two single tracks
  carry on, one to one, and the other two still end where they ended.
- The refusal was added by the T-5880 plan, not by her. Her calls were: refuse track that can't curve back in before a
  junction or another station, and refuse a turnout on a station's curve. The plan also refused "a track-count change
  where a station's curve reaches", because its test for "track carries on" was written per piece (two pieces, same
  number of tracks), not per track.
- The part that works out a station's curve already follows each single track on its own across a node: a track with
  exactly one partner across carries the curve onto it; a track with none ends loose. So the curve would run onto the
  double's two tracks, and the quad's other two stay as they are.
- Fix: decide "carries on" per track. A curving track with exactly one partner on the new piece carries on (the station
  redraws its curve onto it); a curving track with two or more partners is a turnout, still refused (her rule); tracks
  not connected to the new piece are ignored. No new text; the same refusal stays for real cases (no room to curve back
  before a junction, ramp or station on the double).
- What stays wrong after it: the ghost still starts nearer the centre line than the rails (it aims without the
  station's push). The built track lands on the rails. That is T-6113's (after T-5881).
- Estimate: one agent, about 60 minutes (T-5880's last run took 68). Can land before 0.5.

## What goes wrong if the refusal is only deleted, and the real fix for each
| Part | What happens in today's model | Real fix |
|---|---|---|
| Drawing | Quad rails are drawn with the push; the double starts where they'd be without it: a 1.5-3 m break at the joint (and a lead line where it's over 0.5 m). | Per-track rule: the station's curve runs onto the double, so both sides carry the same push. |
| Station's spread | Not recomputed (only same-count joints reopen it), so the push stays "open" to an end that is no longer an end, with no curve back. The next platform edit would then lay the curve, so the look depends on edit order. | Same per-track rule (`opened_spreads`); the recompute (`compute_station_spread_in`, `way_out` through `track_partner`) already walks one to one. |
| Eases | Fine: since T-5880 new eases never hold a push. Before T-5880 the push was copied into the ease (the jump-on-delete bug). | None needed. Old saves' copies are T-6070's; its load step must use the same per-track rule or old quad-to-double joints break on load. |
| End aiming (ghost) | Aims without the push (`end_target_offs`), drawing adds it: ghost near the centre. | T-6113 (aim at the one rail position of T-5881), then T-6114 (one end picker). Not needed for the built result. |
| Pairing | New doubles link one to one onto adjacent quad tracks (`bundle_ends`, Join::Link), which the per-track rule needs. Two doubles at one loose node are T-6081's. Old "connect to every same-way track" joints aren't one to one, so they'd still be refused. | T-6081 for the loose-end window; T-5489 would make every joint per track. |
| Saves | Nothing new: the curve on the double is a push on its tracks, saved like any curve past a plain joint. | None. |
| Simulation | Routes by stored connections, so trains run either way; without the fix the double gets no curve speed limit and trains are drawn jumping. | Comes with the per-track rule (curve speed limits read per track). |

## The build (one landing)
- `ends.rs` `opened_spreads`: replace the per-piece `plain` (two ports, same count) with, per pushed track meeting
  the laid end: exactly one partner on the laid piece -> open the owner; two or more -> refuse; none -> skip.
  Crossover singles and the station's own split halves stay exempt. Same function serves mend.rs.
- Test (spread_tests.rs): a quad island at a dead end, extend two adjacent tracks as a double: rails meet at the joint
  within 1 mm, the double carries the curve, quad's other two unchanged; delete the station, rails still meet; a turnout
  at the same joint still refused. Rows: R8 (wording "plain continuation" -> "a track carrying on one to one"), I3.
- Docs: track-rules.md R8 only. Changelog: none (T-5880 is unreleased).
- Risk: non-adjacent picks (tracks 0 and 2) part the route into separate pieces with their own S; stacked on the
  station's curve they may be refused for clearance. Leave that refused; say so if a test shows it.
- T-5489 (single-rail track, after 0.5) would remove the per-piece notion entirely; this fix is the same rule inside
  today's model.
