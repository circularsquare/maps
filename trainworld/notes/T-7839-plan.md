# T-7839: A deleted copy leaves its line group behind

**Call made mid-build, 12-27 08:58 (orchestrator, to t7839):** One review finding, accepted as a plan change; notes/T-7839-plan.md on master is updated (step 1 and its last section), it wins. lone_group_op must test the OUTERMOST group of the deleted line's chain: the last entry of line_group_outer[i], or line_group[i] when that list is empty, with that entry's name and look. The rest stays: exactly one other live line carries that group at any depth, and carries it as its own group, then chain_ops' op that gives it an empty chain. Case: unnamed top-level G holds line X and nested H, H holds line A; delete A: H is gone and X must be in no group; undo brings G, H and A back; a nested group left with one line still stays. Add that case to the same test. Then what your report did not mention: the one game run of the plan (copy a line, delete the copy with the Lines tab open: does the group's row go at once), and the changelog item (changelog.py add, text in the plan). Run agent_cargo.py test (not --full) and gates, and end the report with 'Fate: done'.

Written 2026-12-27 by a planning agent, from the code; nothing was run. One landing, Neon (sim only), about 25 min. P3.

## What happens

Copy a line that is in no group: the game puts both in a new group. Delete the copy and the first line stays alone in that group.

## Cause, read in code

- `lines.rs` `copy_line` gives a source with no group `new_line_group()`, in the same edit as the copy.
- `lines.rs` `remove_line` sets only `Op::Line { id, data: None }` and never looks at the group.
- Rail, bus and ferry lines all copy and delete through these two, so all have the fault.

**A copy-made group can't be told from one the player made by dragging.** Both store a number and nothing else (`line_group`, with an empty `line_group_name` and a default `line_group_look`), in the game and in the save. Telling them apart needs a mark in a new save block with a new save level, and groups in older saves would still have none. Not worth it for a P3.

What can be told is whether the player did anything to the group: named it, gave it a bullet, or put it in another group.

## The rule

**Deleting a line never leaves one line alone in a group the player has not named, given a bullet or nested.** A group with any of those stays with one line, and so does any group a line is dragged out of (ui-inspectors.md: "stays listed with one line").

The cost: an unnamed group the player made by dragging two lines together also goes when one of the two is deleted (question for Anita in the report).

## The change

1. `groups.rs`: a helper `lone_group_op(&self, gone: u32) -> Option<Op>`. With `g` the OUTERMOST group of the deleted line's chain (the last entry of its outer groups, or its own group when it has none): None when `g` is 0, or when `g` has a name or a bullet. Else walk the live lines' `group_chains` once. If exactly one other line has `g` at any depth, and has it as its own group, return `chain_ops`' op that gives that line an empty chain.
2. `lines.rs` `remove_line`: when the helper gives an op, the edit is `Op::Batch(vec![remove, op])`, else the plain op as now. The same `op` goes down all three paths (constructed bus, planned bus or ferry, rail). One edit, so one undo brings back the line and the group. lines.rs has 1,999 of its 2,000 lines, so the helper must be in groups.rs and `remove_line` may have to give up a line; T-7977 frees about 11.
3. `crossovers.rs` `run_and_clean` puts the edit it is given inside a second `Op::Batch` when it also clears unused crossovers. Every reader of `Op::Batch` found recurses (`ops.rs` `last_line`, `edge_set_in`, `sets_rates`; `history.rs`), so no change is expected there.
4. Docs, one sentence each: `docs/track-and-service.md` "Line groups" after "A group lasts while at least one line carries it", and `docs/ui-inspectors.md` beside "stays listed with one line".

The app needs nothing: an open group panel closes itself when its group is gone (`GroupInspector.tsx`, `gone`).

## Production files

- trainworld/sim/src/track/wasm/groups.rs#lone_group_op
- trainworld/sim/src/track/wasm/lines.rs#remove_line

## Checks

- Extend `copy_defaults_are_one_answered_edit` (`sim/src/track/wasm/tests/line_tests.rs`), after its last redo: delete the copy, the source's group is 0; undo, both are in the group again; name the group and delete the copy, the source keeps it; undo, copy once more and delete one of the three, the other two keep it. No existing expected result changes.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`. No routes or trains move, so not `--full`.
- One game run: copy a line, delete the copy with the Lines tab open. The group's row should go with it, not one edit later (the app's quick message for `removeLine`, `clockWord.ts`, names only the deleted line). If it lags, report it rather than widening the task.
- Strings: none. Changelog: `changelog.py add "deleting a copied line no longer leaves a group with one line" --area other --fix --task T-7839`.

## Stop

**Stop and report if** any test other than the one above fails on a group's number, or if undo brings back the line without the group.

## Fixes from the check (T-7839-check.md, 12-27; they win over the text above)

1. A group whose bullet has only a color of its own counts as customized: test `line_group_look[i] != GroupLook::default()`. The extended test covers a color-only bullet and a nested group.
2. Read `n.line_group` and `n.line_group_outer` directly instead of cloning `group_chains`.
3. Changelog with `--area bug --fix --task T-7839 --by <tree>`; `agent_cargo.py wasm` before the game run.
4. No question in the report: an unnamed group without a bullet of its own goes, whoever made it (settled).

## Plan change accepted by the orchestrator (12-27 08:57, from the Opus review)
The rule is about the outermost group, not the deleted line's own: unnamed top-level group G holds line X and a nested group H with line A alone; deleting A ends H, and G must not stay with X alone. A nested group left with one line still stays, because that line's own group is not the outermost one. No extra branch. The test grows by this case (delete A: X is in no group; undo: G, H and A are back).
