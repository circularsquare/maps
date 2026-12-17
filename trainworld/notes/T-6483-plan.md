# T-6483 plan: the last guesses at which track was clicked go; R57 and R69 fold into R66

**Call made mid-build, 12-17 13:19 (orchestrator, to t6483):** Opus review: PASS (artifacts/trainworld/claude/t6483-review.md, no findings). Now run the full Rust suite (venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full) and the source gates (node trainworld/checks/gates.mjs --change delete). General rule (trainworld/CLAUDE.md 'A failing test'): fix your own code and carry on; ask before you change a test's expected result, loosen or skip a check, or change a rule. Keep her 12-17 call: a brand new single started at the end of a double picks the nearer track. Then report with Fate: done or Fate: left.

**Changed since the old plan (12-17, against master 880969492):** its L1 is done: T-6820 (56a647301) laid R105 through `carry_on`
and a real Y, and removed the straight-on exception. What is left is the old L2 (two Rust deletes, one lookup, the row fold),
re-read on today's code, plus one open question about the app's pick at a double's end, which only an app landing waits on.

## Question for Anita

When you start a **new** single-track stroke by clicking the loose end of a double (not carrying on a run), should the click
name one track, or none?
- **One track (today).** Zoomed in, each track's end has its own arrow; the click takes the nearest, and the single joins
  only that track and runs its way. The Y joining both tracks comes only when you switch to single while carrying on a
  run, or zoomed out where the double draws as one line. Nothing to build.
- **None.** Any click on a double's loose end with single track picked joins both tracks through the Y, as when carrying
  on. The per-track arrows go at those ends, and there is no way left to join just one track of a double's loose end
  (you would branch off one track a little way back instead). An app change, about 45 min, its own task.
- **My pick: one track.** It is what you said this morning ("i do think we want a single track drawn off the double to only
  connect to 1"), it keeps Track goal 5 (the track you clicked), and it costs nothing. The Rust part below holds either way.

Read-only plan. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/` or `app/`. Nothing built or
run. Sources: notes/T-6476-plan.md landing 4, notes/T-6820.md, the stopped builder's findings, her answers
a-2026-12-17-9/10/11 (notes/asks-log.jsonl), artifacts/trainworld/review/double-single-merge-options-2026-12-17.md.

## 1. Model and invariant
**A click is turned into a track end in one place, `Network::clicked_end`; a pick that names no track at the node is no
pick, never a nearest-by-heading or nearest-by-offset substitute.** No new state: `TrackPick` already is the fact.
- What stays, and why it is not a guess: `link_ends` stores `Join::Link` on a single meeting a loose or hand-linked end
  (plain extensions keep what they store today, the builder's finding). `bundle_pick`, `bundle_widen`, `carry_on` and
  `single_track_pick`'s no-pick branches are the rules for strokes with no click (R105, R13's fan, the T-3609 split
  into singles). The app's T-3190 block in `trackSnap.ts` `snap` widens where the pointer counts as a double's end
  node; the track comes from `joinPoint`/`pickTrackEnd`, which pick the nearest visible end (the documented rule,
  docs/ui-building.md "Where tracks appear as one, the map sends no pick unless separate arrow targets show which track
  the click takes"). Under "one track" none of the app changes.
- **Why nothing simpler:** deleting `link_ends` changes what plain extensions store; routing all picks through
  `clicked_ends` instead of `clicked_end` would put a single's own-track link through the window code for k = 1 with
  no gain. Replacing `carry_pick_across` wholly by `clicked_end` was weighed: its connected half reads the compiled
  `connector`, which `joined_ends` may not match at converted nodes; not worth the risk in a delete task.

**Rule rows: -2, +0.** R57 and R69 removed, R66 rewritten to her approved wording (a-2026-12-17-11, "66 seems fine"):
"New tracks join tracks one to one, side by side around the clicked track (else the middle), across pieces; more fan onto
the outer ones, fewer leave the rest free." R105 stays its own row (her 12-17), Code cell still "exception to R66". The
click rule needs no row: it is in docs/ui-building.md already and is the only sane reading of R66's "clicked track".

## 2. Changes
1. **wasm/route.rs `carry_pick_across`:** the "Fallback when not connected: match lateral offset" half goes. In
   `drawn_tail_merge`, a pick that names a track not connected to the host there now skips that host (`continue`, as for
   any other host that doesn't fit), instead of guessing a host track at the same offset. No pick keeps today's no-pick
   rule (the double's other track from the tail's link). Reason: the stroke then does not start on the clicked track, so
   it is not this tail merge (Track 5). Picks slid by a station already arrive moved (`resolve_plain_ends` takes
   `branch_end`'s pick).
2. **wasm/draw.rs `link_pick`:** the per-port heading loop goes. It takes the stroke heading as now (`stroke_view`), asks
   `Network::clicked_end`, and answers only when that end is `pk.piece`'s own end at `r.node` (an end followed across
   to another piece is left to `bundle_ends`, as today) and that port is not `linked_onto` a host; the Loose/Link check
   stays.
3. **wasm/route.rs `end_target_offs`:** the k == 1 lookup of the pick among `ends` (the one before the "single piece
   across, straightest" fallback) goes. At a node a pick is answered by `link_pick` or `end_pick`; mid-piece by
   `single_track_pick`'s split branch; a lone single by the next fallback. If a test reaches it (stop rule in 9), keep it
   and name the case in the report.
4. **Fold (docs and comments only):** both pick paths already share `Network::clicked_window` (`clicked_ends` at a node,
   `pick_window` mid-piece). track-rules.md: R66 gets the wording above; its Code cell is the union of R57, R66 and R69's
   (`clicked_ends`, `clicked_window`, `bundle_pick`, `bundle_widen`, `nearest_pairs`, `pick_window`, `branch_end`,
   `pair_route_ends`, `end_target_offs`, app/src/map/trackSnap.ts `pointerJoin`, `snap`), its Check cell the union of
   their tests; rows R57 and R69 deleted. References retargeted to R66: net/conns.rs comments above `nearest_pairs` and
   in it (T-5121/T-6150 note), wasm/route.rs `end_target_offs` (R69 comment), wasm/conns_tests.rs (R69 doc comment,
   R13/R57 comment), docs/track-and-service.md "(R69, T-6189, `pick_window`)".
5. **Only if she answers "none"** (its own task, app only): `joinPoint` returns no pick and no arrow targets at a node
   whose only piece is a 2+ track loose end while single track is drawn; the T-3190 comment, docs/ui-building.md's
   end-picking paragraph, wiki/tracks.md "Merges" and a changelog line follow. The Rust above is unchanged by it.

## 3. Readers (grep on 880969492, tests left out)
```
carry_pick_across  wasm/route.rs:1482 (owner)  :832 drawn_tail_merge
link_pick          wasm/draw.rs:1123 (owner)   wasm/route.rs:1661 end_target_offs  :1813 link_ends
clicked_end        net/conns.rs:974 (owner)    :994 clicked_ends  wasm/stroke.rs:522 TrackPick::ahead
end_target_offs    wasm/route.rs:1650 (owner)  :1637 route_end_targets; k==1 pick lookup at :1697
R57 / R69 refs     net/conns.rs:1576 :1647  wasm/route.rs:1717  wasm/conns_tests.rs:324 :379
                   docs/track-and-service.md:1149  docs/track-rules.md:98 :102
joinPoint (app)    app/src/map/trackSnap.ts:282 (owner)  :277 withJoin; pickTrackEnd trackEndPick.ts:11 (owner) trackSnap.ts:307
```
One owner each, as listed; nothing else reads the deleted halves.

## 4. Deletes
- `carry_pick_across`'s lateral-offset fallback (about 15 lines).
- `link_pick`'s heading loop over the node's ports (about 20 lines), replaced by one `clicked_end` call.
- `end_target_offs`' k == 1 pick lookup, if unreachable (5 lines).
- Rows R57 and R69.

## 5. What the player will see
Nothing, with her pick "one track": the deletes remove paths no ordinary click reaches, and the fold is wording. A tail
merge started from a track that isn't on the double it would merge off now draws as an ordinary stroke from the
clicked track instead of jumping to the double's track at the same offset; hard to meet. With "none", see the question.

### Not asked for
None.

## 6. Edit time
No scan, cache or whole-save work added; `link_pick` swaps a port loop for `clicked_end`'s, same size.

## 7. Derived state
None.

## 8. Production files
```
trainworld/sim/src/track/wasm/route.rs#carry_pick_across#drawn_tail_merge#end_target_offs
trainworld/sim/src/track/wasm/draw.rs#link_pick
trainworld/sim/src/track/net/conns.rs#nearest_pairs
trainworld/sim/src/track/wasm/conns_tests.rs#t6188_t6189_branch_joins_picked_pair_and_copies_its_ways
trainworld/docs/track-rules.md  trainworld/docs/track-and-service.md
```
(net/conns.rs and conns_tests.rs: comments only.)

## 9. Done command and tests
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `node trainworld/checks/gates.mjs --change delete`.
No new test: the existing ones state the rules (`a_single_from_a_clicked_track_joins_only_that_track` and the
`double_end` fixture in wasm/trackedit_tests.rs; `t4067_four_tracks_connected_by_singles` in wasm/connect_tests.rs for
`link_pick`; R105's five tests). **Stop rule:** any test that changes result after a delete: put that delete back, name
the test and the case it states in the report, and go on with the rest. No game run (nothing a player sees).

## 9b. Goals
No new refusal or rollback. Track 5 ("starts and ends on the track you actually clicked") is helped: a pick is never
swapped for a nearby track. Track 8: -2 rows. The "none" answer would arguably make Track 5 less true at a double's
loose end (no way to join one track there), which is one more reason it goes to her before anything is built.

## 10. Estimate
**About 50 min, Gemini Neon** (deletes 15, fold and references 15, full suite and gates 20), about +10/-45 code, -2 rows.
Similar: T-6718 (+107/-157), T-6807 (+31/-14). Plus about 45 min for a separate app task only if she answers "none".

VERDICT: simplest
