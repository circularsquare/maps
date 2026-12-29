# T-8235: reviews at 00a0b5ff4 (12-29)

## What to do (orchestrator)

- **Opus 1:** yes. No edit may be refused that master allows: a planned branch that would bend too tightly keeps its gap, the edit goes through. One guard for all pairs, not a second one.
- **Opus 2:** yes, with a fork row in the test.
- **Opus 3:** the two runs on the saves are being made here (tree t8235); you get the table.
- **Opus 4:** a planned branch left apart whose station is already gone: only if laying the branch's end again at Construct falls out of the same list in a few lines. Otherwise leave it and say so.
- **Opus 5:** the "unless" wording is the track lead's; leave the doc line as it is.
- **Neon 2:** leave it. The track lead wants the check as strict as it is; the red pill on 8800 for an old gap that stays open is fine, players don't see it.
- **Neon 3** is Opus 2 seen from another side: one mend for both. **Neon 4:** add that order (station planned, branch planned, station built, branch built) to the test. **Neon 1:** the save runs are being made here.

## Opus

**T-8235 review: joined track beside a station meets after an edit**

I only read the code; nothing was run. `t8235-notes.md` is 0 bytes, so I used the diff, the plan and the builder's commits `00a0b5ff4` and `f7751d3ef`. Line numbers are at `00a0b5ff4`, under `trainworld/sim/src/track/`.

**Simplicity:** this is the simplest model that works. It adds no stored state, one test (`wide_join`) decides which joins must meet, and the fix sits in the meeting list that both real edits and Construct's layout read. I would not store a meeting position.

**1. Deleting a station can now be refused because a planned branch would bend too tightly. Fix.** `ends.rs:348`
- Planned nodes are now on the list, so a planned branch that met the pushed rail is laid again when the station goes or changes.
- These pairs go straight into `laid`. Only joins that were already apart go through `laid_tight` (`ends.rs:365`).
- If the 3 m ease puts an inside track under the minimum radius, `tight_track` raises a new fault and `apply_checked_core` (`world/history.rs:1524-1568`) refuses the whole edit.
- The player sees "The curve is too tight" on deleting or resizing a station beside a tight planned branch. Before this change the edit went through and left the gap.
- Fix: put the newly listed planned-node pairs through the same guard. I read this path but have no scene for it.

**2. At a fork, the wrong end can be chosen and the join stays open. Fix.** `ends.rs:355-356`
- Take a station's piece A joined to B and C. A's end has an ease, A already meets C, and B is apart with no ease.
- The rule picks A alone. If C has followed A by then, `end_target` returns None for A because it already meets a partner (`ends.rs:480` in the base tree). B was never queued, so its gap stays.
- If A is processed first, A bends onto B, so the rail on the station's own piece moves, which the plan meant to avoid.
- Fix: prefer the eased end only if it has no other partner at that node. Otherwise use the normal `follows` rule. Add a fork row to the test.

**3. The named cause is real, but it isn't shown to be what made the seven old gaps. Run the plan's checks before landing.**
- Deleting a built station beside a planned double branch did skip the planned node, and that is mended at its owner.
- That edit leaves no station there, while all seven saved gaps are beside one. At Queens Plaza, piece 900 has both a +3 m push and a -3 m ease, which this scene doesn't explain.
- The builder's note lists the seven joins and Queens Plaza at 180 m and back to 200 m as "still to come". Those are the only checks on real broken track.

**4. A planned branch already left apart in a save stays apart. Decide, not blocking.**
- If its station is already gone, no station edit will reach it, and constructing the branch keeps the 0.9 to 3 m jump.
- The changelog line "joins up again when you change the station" doesn't cover this case.
- Laying the branch's end again at Construct would cover it without moving any built track.

**5. What moves, against the goals and rules. OK.**
- Built track that stayed before can now move, in one case: a join between two pieces of two or more tracks, already apart, where this edit moves one of its rails. Only the ramp at that end moves.
- That fits R9 and R59, and Track goal 1 as the plan reads it. Beside a planned branch, only the branch moves, never the host (`real_ends`).
- No row is added to the track rules (Track goal 8). The new "unless that would bend one too tightly" is only in `track-and-service.md`. Goal 8 counts an "unless" as a rule, so the track lead should confirm it belongs there.

**6. Loads and undo. OK.**
- Stored track isn't changed on load, which is right for goal 1. A planned branch may be drawn mended in Construct's layout.
- Undo restores the old eases and pushes through the recorded inverse, and the test checks the 3 m gap comes back.

**7. The "left open" case will keep showing the red I8 pill, and has no test. Minor.** `invariants.rs:108`, `invariants.rs:322`
- `push_join_breaks` reports any open join on a pushed piece whose rails an edit touches. That includes joins left open on purpose and old gaps the edit didn't move.
- Published players don't see it, but 8800 will on each such edit. Only the look at opening is exempt.
- No test row covers a mend that is too tight. Add one with point 1.

**8. Work per edit and expected results. OK.**
- Each edit adds one read of the joins at up to 15 planned nodes per pushed piece.
- `laid_tight` (`net/validate.rs:330`) can copy the whole push index for each node with an open join to mend, previews included. Such nodes are rare (seven found in the saves counted), so a big network shouldn't notice.
- No existing expected result was changed. The new rows were added to `t6395_a_branch_on_a_station_curve_matches_a_fresh_spread`.

VERDICT: FIX 1, 2, 3

## Neon

Simplicity check: extending `MeetingPairs`/`stale_ends` without storing a second copy of meeting positions or follower flags is the simplest model that fits (no new saved state, no extra repair pass on load).

1. **Builder's notes and required plan runs are missing** ([t8235-notes.md] is 0 bytes; [T-8235-plan.md]).
   The plan's Queens Plaza refusal run on `boston-3jez86gn.save` (station 1112 to 180 m and back to 200 m, printing pushes, end eases, offsets on 938/949/900 and the first failing condition), the 7-station check on the two player saves, and the pre-fix reproduction print are all absent.
   *Player impact:* no verification that the 7 real-save gaps actually close on edit, nor diagnosis of why Queens Plaza refuses returning to 200 m.

2. **`push_join_breaks` (I8) fires false-positive breaks on old-save gaps that an edit intentionally leaves open** ([t8235.diff], `invariants.rs` `note_push_ends` / `push_join_breaks`; [t8235.diff], `ends.rs` `stale_ends`).
   `note_push_ends` checks every end and planned node of every pushed piece in `Derived::rails` for unmet 2+ joins (`> LEAD_M`). If an old save has a 3 m gap at one end of a pushed piece and an edit either touches that piece without moving that node (`now.gap(*was).abs() <= MEET_M`) or skips mending it because `laid_tight` would bend a curve too tightly, the gap stays open by design — yet `push_join_breaks` reports an I8 break.
   *Player impact:* on dev/8800 (or `?invariants=1`), the red I8 invariant banner fires after valid edits on old saves with pre-existing gaps.

3. **`stale_ends` lets `eased_end` override `follows` even when only one piece was pushed** ([t8235.diff], `ends.rs` `stale_ends`; [T-8235-plan.md]; [track-rules.md] R59).
   `let follows = if eased[0] != eased[1] { eased } else { follows };` runs unconditionally rather than only breaking the tie when both pieces are in `met.pieces` (`follows == [true, true]`). If the edited station's pushed piece `A` already has an end ease and the unpushed continuing piece `B` does not, `stale_ends` flips `follows` and re-eases `A` onto `B` instead of easing `B` onto `A`.
   *Player impact:* editing a station beside a gap can bend the station's own rail onto the unpushed neighbour's stale position instead of bringing the neighbour's end to meet the station (breaking R59).

4. **The planned-branch test skips the plan's build-order reproduction** ([t8235.diff], `wasm/spread_tests.rs`; [T-8235-plan.md]).
   In `t6395_a_branch_on_a_station_curve_matches_a_fresh_spread`, `built == true` constructs the station *before* adding the branch, and `built == false` deletes the station before `construct_all()`. Neither case tests the plan's suspected reproducer (station planned -> branch planned -> station constructed -> branch constructed) or constructing both together.
   *Player impact:* the exact sequence suspected of producing the 3 m jumps in player saves is not covered by a regression test.

5. **Checked and clean:** on-load behaviour is unchanged ([invariants.rs] still calls `push_end_breaks` only, so built track stays put on load); `follow_cut` ([t8235.diff]) handles cuts at and before planned nodes cleanly; no existing test assertions were changed; R9, R59, and [GOALS.md] T8 (no new track rule rows) are preserved.

VERDICT: FIX 1 2 3 4
