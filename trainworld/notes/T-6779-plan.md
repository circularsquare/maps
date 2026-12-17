# T-6726 design 2: every join lays correctly, nothing refused for it (12-17, for T-6779)

**Call made mid-build, 12-17 01:28 (orchestrator, to t6779):** Review findings: artifacts/trainworld/gemini/t6779-review.md (2 findings). Finding 1 is settled by the mid-build call at the top of notes/T-6779-plan.md on master: no second record limit; re-easing an end replaces its earlier ramp records (ends.rs flat on a platform-covered end included), so tracks keep within the existing 16; delete MAX_STORED and the 32-record decode checks; if no bound can be shown, stop and report the case. Finding 2: end_ops back to Vec<Op> as the plan says. Fix both, then run agent_cargo.py test --full and report. General rule: fix your own code and carry on; ask before changing a test's expected result, loosening or skipping a check, or changing a rule.

**Call made mid-build, 12-17 01:29 (orchestrator, to t6779):** You're right, thanks: case A disproves the 16 bound. The call at the top of notes/T-6779-plan.md on master is replaced (02:10): no per-track storage limit tied to editing; the save decode keeps only a generous corrupt-data guard (a high cap on the count, well above what editing makes), MAX_STORED goes; the 16-record merge limit in corridor.rs stays; re-easing an end replaces its own earlier ramp records rather than adding slivers beside them (flat on a platform-covered end included); case A's assertion stands. Then finding 2 (end_ops back to Vec<Op>), agent_cargo.py test --full, and report. General rule: fix your own code and carry on; ask before changing a test's expected result, loosening or skipping a check, or changing a rule.

**Call made mid-build, 12-17 01:34 (orchestrator, to t6779):** Note on world/ops.rs: t6769 also changes apply_spread_updates and keeps it. Keep your ops.rs edit to the few lines the end_ops caller needs and touch nothing else there. t6769 lands first; I'll have you rebase onto it before your landing.

**Call made mid-build, 12-17 01:42 (orchestrator, to t6779):** Two failing tests. t5418_lte1_lte2_roundtrip_frame_and_validity: yes, update its expectations to the revised storage rule (17 records per track and 257 per piece now load; only a count over the 65,536 corruption guard is refused); say so in notes/T-6779.md. t5427_eased_pieces_merge_with_their_profiles: keep its expected result (the merge). First find which change of yours makes the two pieces Unlike (ends.rs ramp/flat replacement or reroute.rs easing) and fix the code so eased pieces that merged before still merge; only if the fixture builds a state no edit or load can produce, fix its setup and say exactly why. If neither holds, stop and report what you found. Then the full suite again. Also: T-6764 is landing on master now (it touches world/history.rs and world/reroute.rs); after the suite is green, rebase your tree onto master (node trainworld/checks/agent-tree.mjs rebase t6779; resolve, then agent-tree.mjs continue t6779) and rerun the suite once. General rule: fix your own code and carry on; ask before changing any other test's expected result, loosening or skipping a check, or changing a rule.

**Call made mid-build, 12-17 02:40 (orchestrator, to t6779):** Great work. The one left item is already fixed on master: T-6777 (8aa3ee2f4) changed t6518_held_saves_keep_station_pushes to allow the fit's own 10 mm on pieces split on load. Rebase onto master (node trainworld/checks/agent-tree.mjs rebase t6779; resolve, then agent-tree.mjs continue t6779), run only that ignored test (agent_cargo.py test t6518_held_saves_keep_station_pushes --ignored) and agent_cargo.py check, then report with Fate: done if it passes. No full suite needed unless the rebase brings conflicts in sim/.

**Mid-build call (orchestrator 1, 12-17 02:10; replaces the 02:00 call, which the worker disproved: a track can hold 16
interior records and still need an end ramp, case A):** storage has no per-track record limit tied to editing. The save
decode keeps only a generous guard against corrupt data (a high cap on the count, well above anything editing makes), not
32; `MAX_STORED` goes. The 16-record merge limit in net/corridor.rs stays as it is (it decides merges, not storage).
Re-easing an end still replaces its own earlier ramp records instead of adding slivers beside them (ends.rs `flat` on a
platform-covered end included), so repeated edits can't grow a track without end. Case A's assertion stands.

**Call before build (orchestrator 23, 12-17):** case D, if reachable, bends the branch's last ramp to meet the host's
moved rails. Her answer: "let it bend yeah ... thatd only really happen as a result of a station edit in which case its
kinda just a secondary consequence of that" (a-2026-12-17-3).
**Call before build (orchestrator 23):** leave `world/ops.rs` as it is (T-6769 holds `apply_spread_updates`); skip the
plan's revert of the ops.rs `match`. This tree builds on master, where T-6726 has landed: work from master's code.

## Production files
```
trainworld/sim/src/track/world/reroute.rs#lay_joins#end_ops
trainworld/sim/src/track/ends.rs#apart_join#unmet_joins#end_eases
trainworld/sim/src/track/lateral.rs#MAX_STORED
trainworld/sim/src/track/save/blocks/late.rs#*
trainworld/sim/src/track/net.rs#Issue
trainworld/app/src/game/issues.ts#TEXT
trainworld/app/src/i18n/messages/en.json
trainworld/app/src/i18n/context.json
```

Read-only, design6726, master d23af7f50 plus the uncommitted t6726 tree. Her 12-17: "i dont want that refusal. they
should just join correctly." Goal T4 lists the only reasons a drawn track is refused; rails not lining up isn't one.
Paths under `trainworld/sim/src/track/`. Nothing here was run.

## 1. How a new join's rails end over 0.5 m apart today
"New join" = a pair `set_conns` adds in this edit between two pieces of 2+ tracks (singles' leads are R9, on purpose).
Ramps come only from `end_eases` (ends.rs), and only for ends a producer marked laid (`Op::Laid`); `end_target` picks
one place for each laid end to go.

| Case | From the code | Drawing normally? |
|---|---|---|
| A. Record cap | `end_eases` drops a piece's whole new ramp list when a track would hold over `MAX_RECS` (16) records (`fits`, ends.rs:440); same via `stale_ends` after a station push (world/ops.rs:396). The pair stays, the rails stay apart. | Yes, rare: a track that piece merges filled to 16 records (8 parts with a ramp at each end; `joined_eases` lets a merge reach exactly 16), then a new join at its end. The tree refuses it. |
| B. Pair on an end nobody eases | A producer stores a pair through `Op::Conns` on an end it did not mark laid; `end_eases` never looks at it. | Not found: every edit producer marks its track laid or pairs by construction (notes/fake-hops-2026-12-16.md table), and the tree's full suite with the refusal met none. The tree's own test makes one by hand. |
| C. A laid end with two partners | `end_target` meets one partner: the straightest port's (ends.rs:240), or none at all for a 2+ end fanned onto a piece of another count (`else { None }`, ends.rs:262). The other partner stays a pitch away. | Not by `store_joins`: it pairs a laid narrower track 1-to-1 (`narrow` window) and a laid wider one as a taper whose rails each have one partner. Explicit-pair producers (`keep_on_track` allows R13 tapers, `pick_pairs(passing)`) could; none did in the suite. |
| D. Branch partway along a host | "A virtual end supplies a target but never owes an ease on the host" (ends.rs:328). If an edit moves the host's rails at a blueprint node and re-ids them, the new pairs to the unmarked branch stay apart. | Unconfirmed. Would need a host whose rails move at the node in an edit of the host (a track count change, say) with a planned 2+ branch on it. |
| E. A ramp batch fails | `if let Ok` around the store and ramp batches (reroute.rs:110, 121; ops.rs:398; mend.rs:249-255). | No: an internal error. The tree already rolls it back as one (`Internal`); keep that. |

## 2. Model
**Invariant: every stored pair between two 2+ pieces has rails that meet, because its ramp is made from the pair.**
`lay_joins` stays the one step. It stores the pairs, then eases from the pairs this edit stored (`Touch.joined`), not
only from the producers' laid marks:
1. Store joins (as the tree).
2. For each new 2+ pair whose rails are over `MEET_M` apart, add one end to the ends to ease: the end on a piece this
   edit changed (`t.edges`) that is a real end there; if neither end qualifies, both (end_eases' order then moves one
   and the other sees it meet). A host's partway end never bends, so its branch's end is the one that moves (D).
3. `end_ops` once, with no cap refusal (A, below).
4. A new pair still over `LEAD_M` apart is taken back out of its node's pairs (C only: an end can sit on one rail).

The cap (A): `MAX_RECS` exists to stop piece merges (merge refused, the joint stays a node: a harmless outcome). An
end ramp has no harmless outcome, so it doesn't count against it. The save check (save/blocks/late.rs:351) gets its own
ceiling, `MAX_STORED = 2 * MAX_RECS`, since that check is the only other reader; merges keep 16.

Why nothing simpler works: refusing breaks T4 (her no). Leaving the gap is master's fake hop (breaks T3, L2). Laid
marks only (today) misses A and B. Easing both ends of every pair moves placed track (breaks T1 and R3). Dropping
every apart pair with no ease would quietly undo real joins in B. Step 4 alone covers C because no ramp can put one
rail end on two rails a pitch apart without moving placed track.

What a player sees instead of the refusal:
- A: the join lays and its rails meet, on any track, however many bends it has.
- B: the joined track's end bends onto the rail it joins, as when it is drawn.
- C: the rail joins the one track it lines up with; the wider piece's extra rail ends at a buffer, as when a narrower
  track is drawn onto a wider one today (R13).
- D: the branch's last ramp bends to meet the host's moved rails.
- E: unchanged ("That edit failed and was undone"), never expected.

## 3. Changes to the t6726 tree
Kept: `lay_joins` and all four callers (`apply_rerouted_inner`, `apply_spread_updates` stale block, `mend_one`,
`sketch_ended`), `Touch.joined` with `set_conns`' report, `Touch::is_empty`, `merge_derived`, the one `issues` vec,
`mend_one`'s unsketch on `Err` (now only E), `settle_old_joins`' `old_set` clause (load, separate from the refusal).
- **world/reroute.rs** `lay_joins`: steps 2 and 4 replace the `apart_join` refusal; `Err` only from a failed batch.
  `end_ops` goes back to `Vec<Op>` (no `fits`, no `JoinApart`).
- **ends.rs**: `apart_join` becomes `unmet_joins(&joined, over) -> Vec<(node, [RailEnd; 2], [real; 2])>` (same
  `end_pos_m` measure the review asked for); `end_eases` keeps no `fits`, and goes back to `(piece, recs)` (the node
  was only for the refusal).
- **world/ops.rs** `apply_spread_updates`: the covered-ramp `match` goes back to master's two lines.
- **lateral.rs**: `MAX_RECS` comment says merges; add `MAX_STORED`. **save/blocks/late.rs**: per-track check uses it.
  **world/load.rs** `store_missing_ends`: filter by `MAX_STORED` (old saves as saved).
- **Deleted**: `Issue::JoinApart` (net.rs) and its arms in wasm/copy.rs `named`, wasm/rebuild.rs `culprits`,
  world/history.rs `recheck_issues`; app issues.ts `JoinApart`; `issues.joinApart` in en.json and context.json.
- **legacy_merge_tests.rs**: revert the tree's fixture change (it was made to pass the refusal). If the test then
  fails, stop and report: that is an expected-result question.

Tests (wasm/conns_tests.rs unless said; each written after the fix):
- A `t6726_a_join_onto_a_full_track_lays_its_ramp`: the t5427 merge fixture (offset_tests.rs:2388) at 16 records,
  then a double drawn onto its end: accepted, rails meet within `MEET_M`, save round-trips. Ease both ends 5 more times:
  each track stays at or under `MAX_STORED` (if not, stop: the bound is wrong).
- B `t6726_an_unmarked_join_gets_its_ramp`: 3-track into 2-track, a loose narrow rail paired by `Op::Conns` to a free
  wide rail a pitch away: accepted, stored, rails meet.
- C `t6726_a_join_its_rail_cannot_reach_is_left_out`: the tree's test reshaped: accepted, no `JoinApart`, that pair
  not stored, the node's other pairs unchanged.
- D `t6726_a_branch_partway_meets_its_moved_host`: only if the builder finds a host edit that moves rails at a
  blueprint node and re-ids them (15 minutes' look); else D is struck in this note, no test.
- E: none (not reachable).

## 4. Rules, goals, what she'd see
Track rules: 106 rows before and after. R9 and R13 Code cells name `lay_joins` (as the tree); R9's Check cell swaps
`t6726_join_apart_gap_rolls_back` for test B. docs/track-and-service.md joins paragraph: drop "the game refuses the
edit for now, a known gap against Track 4"; say each new pair is stored with the ramp that makes its rails meet, and a
pair its rail can't reach is not stored.
Goals: T4 kept (the refusal goes); T3 and L2 kept, better (no new fake hops); T1/R3 kept except possibly D; T2, T5-T9
untouched; T8 no rows added.

Not asked for, as a question: in D, if it happens, a planned branch's last ramp moves when the track it joins partway
is edited (that track's rails moved there). OK, or should the edit leave the branch's end alone and the join out?
I'd let it move: it's what station pushes already do to a joined track's end.

## 5. Estimate
Astra. Similar: T-6718 26 min, T-6625 38, T-6762 43. Code 20 (lay_joins steps, reverts, deletes, cap), tests 15,
runs 25 (`agent_cargo.py test --full`, the three ignored held-save tests, `wasm`, held-saves.mjs, app typecheck,
gates): **about 60 min**, same tree, one landing. No new player string; one string deleted.

VERDICT: simplest
