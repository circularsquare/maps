# T-6897 plan: a line group stays until the player deletes it

**Call made mid-build, 12-17 18:28 (orchestrator, to t6897):** Scope change from Anita (12-17): 'lets do groups just keeping 1 line for now. also i guess we dont even need the trash can button then. to delete a group you just drag the last line out.' So: no trash button and no Delete group string; the show-on-map (crosshair) button stays as it is today. Still do: a group keeps 1 line (no dissolve below 2, in the sim and the app's mirror), it disappears only when its last line leaves, and R renames the group (with the Help line 'Rename the open station, line or group'). Drop the context.json entry for Delete group.

**Call made mid-build, 12-17 18:46 (orchestrator, to t6897):** Review findings: trainworld/notes/T-6897-review.md on master (Neon, VERDICT FAIL): LinesTab.tsx homeOf reads the stale l.group instead of groupChain, so a line dragged out of a group is hidden while the edit is pending. Fix it (and any other finding in the review that is real; say which you skip and why), rerun typecheck, gates and your one game check, and report. Ask with question.py before changing a test's expected result or loosening a check.

Written 12-17 against master bf5d8e167, read only (nothing run). Paths are under `trainworld/` unless they say
otherwise.

## Her ask, and the part this landing can't give
Her 12-17: groups of 1 or 0 lines, deleted by hand with a trash button where Show on the map is now, and R to rename.

**1-line groups are simple; 0-line groups are not, in today's model.** A group is not stored anywhere by itself: it is a
number on each line (`LineData::group`), with its name, bullet and the chain of groups around it copied onto every line
in it (`group_name`, `group_look`, `outer`; docs/track-and-service.md "Line groups", sim net.rs:582-584, :1286-1288).
A group with no line in it at any depth has nothing to carry it, so it can't exist. Keeping one needs groups stored once
in their own table (below, "Second landing"). This landing gives everything else and says plainly that a group goes
when its last line leaves it.

## Simplest model and invariant (this landing)
- **Today a group is repaired after every edit:** `settle_groups` (sim/src/track/wasm/groups.rs) drops any group with
  fewer than two members (lines straight in it plus groups straight under it) and moves its member up, after every
  membership edit (`run_chains`) and after deleting a line (`remove_line`, wasm/lines.rs). The app mirrors it for the
  click-time guess (`settle` in app/src/game/groupAhead.ts), and both lists drop groups under two
  (`lineGroups`, `groupTree` in app/src/game/lineGroups.ts).
- **Invariant:** a group exists while at least one line is in it at any depth; only the player's delete (or its last
  line leaving) ends it. Nothing merges or dissolves groups by count.
- **This is a delete, not a new rule:** `settle_groups`, its TS mirror and the two `< 2` filters go. No new sim op.
- **Delete is an edit that exists already.** The trash button sends `groupMembers` with the group's own members (its
  direct lines and direct groups, from `groupTree(...).get(g)`) moved to the group around it (`group: parent`, 0 at
  the top). `set_group_members` then leaves no line carrying `g`, so it is gone, and anything inside it moves up one
  level, the same as a dissolve did. One undo step, wakes no demand (editTraits.ts `groupMembers`), no question asked,
  as Delete line has none (T-2919: undo brings it back).
- **Why nothing simpler works.** Keeping `settle` and lowering its threshold to one still dissolves a group whose
  last line leaves into a nameless state, and keeps two copies of a rule. A new `removeGroup` op would duplicate
  `set_group_members`.
- **Track rules:** none. Rows added 0, removed 0.

## Places that change
- **sim/src/track/wasm/groups.rs:** delete `settle_groups`; `run_chains` runs `chain_ops` on the chains as given. Doc
  comments of `set_group_members` and `set_line_group` lose "a group left with one member stops being one".
- **sim/src/track/wasm/lines.rs `remove_line`:** only the line's own op; the group chain ops and the import go.
- **app/src/game/groupAhead.ts:** delete `settle` and its call in `groupGuess`; the header comment loses `settle_groups`.
- **app/src/game/lineGroups.ts:** `lineGroups` and `groupTree` keep groups of any size; the file header and both doc
  comments say so.
- **app/src/ui/inspector/GroupInspector.tsx `GroupInspector`:** the locate button inside `NameEdit` becomes a trash
  button (`Icon.bin`, as SavesPanel and StartMenu use), hover and label the new string below. Its click sends the
  `groupMembers` edit above and, when the edit is answered ok, clears the selection if it is still this group (as
  LineInspector's `remove` does). `NameEdit` gets `hotkey={RENAME_KEY}` (ui/toolKeys.ts), as LineTitle has. The file's
  header comment drops "Show on the map".
- **app/src/ui/HelpPanel.tsx:** the R row reads the changed string below.
- **app/src/i18n/messages/en.json:** the new and changed strings (other languages go through the usual pass).
- **docs/ui-inspectors.md:** the Lines tab paragraph ("A group left with one member is no group ...") and the group
  view's Title paragraph. **docs/track-and-service.md** "Line groups": the dissolve sentence goes; say a group lasts
  while a line carries it, and that delete moves its members up.

## Readers, from a search
- **`settle_groups`** (owner groups.rs:171): groups.rs:141 (`run_chains`), lines.rs:10 (import), :1071 (`remove_line`).
- **`settle`** (owner groupAhead.ts:14): groupAhead.ts:68. `groupGuess` is called from game/editGuess.ts.
- **`lineGroups` / `groupTree`** (owner lineGroups.ts:15, :29): diagram/view.ts:332, game/groupsClosed.ts:36,
  main.ts:337, ui/LinesTab.tsx:389, ui/inspector/GroupInspector.tsx:72, ui/inspector/LineGroup.tsx:15, :34,
  ui/inspector/SchedulePanel.tsx:459, ui/stationLines.ts:31. Every one reads `ls[0]` or iterates members; with one
  member or more that holds. The group schedule button already needs two running rail lines (docs/ui-panels.md:1676).
- **`groupMembers` edit:** ui/LinesTab.tsx:535-536 (drops), workers/clockEdits.ts:591, protocolEdits.ts:335,
  editTraits.ts:173, map/buildSound.ts:33, game/groupAhead.ts:30.
- **`RENAME_KEY`** (owner ui/toolKeys.ts:43): LineTitle.tsx:122, StationInspector.tsx:320, BusStopInspector.tsx:78,
  HelpPanel.tsx:159. Only one panel is open at a time, so R never opens two editors.
- **`lineTitle.show`:** GroupInspector.tsx:213 (goes) and LineTitle.tsx:123 (stays, the line panel keeps its button).
- **Saves:** loading never settled (save/blocks/early.rs, mid.rs `read_lgn1`), so saves need nothing; an old save
  holds no group under two.

## Deletes
- `settle_groups` (groups.rs) and the group chain ops in `remove_line` (lines.rs).
- `settle` (groupAhead.ts).
- The `< 2` filters in `lineGroups` and `groupTree` (lineGroups.ts).
- The group view's Show on the map button (its string stays for the line panel).

## Strings (old -> new, exactly as shown)
- New, the trash button's hover and label: (none) -> "Delete group"
- Changed, Help's R row: "Rename the open station or line" -> "Rename the open station, line or group"
- Reused, the group view's pencil hover now names the key: "Rename, or double click the name" -> "Rename (R), or
  double click the name" (`nameEdit.renameTip`, already in the game)
- Gone from the group view: "Show on the map" (still on the line and station panels)

## What the player will see
A line group no longer breaks up when it drops below two lines: drag a line out of a two-line group, or delete one of
its lines, and the group stays with one line, keeping its name, bullet and colour. A group holding just one inner group
stays too. In the group view's title, the crosshair (Show on the map) is replaced by a trash button, hover "Delete
group"; a click takes the group away, its lines and inner groups move up one level (out of any group at the top), the
panel closes, and Undo brings it back. R opens the group's name editor, as it does for a line or station. A group whose
last line leaves it is still gone; that is the second landing. Double click on a group's row in the Lines tab still
fits the map to its lines. Changelog: one item, area lines: "Line groups keep one line; a group is deleted with its
trash button, and R renames it."

## Not asked for
- None. (Making a new group from one line, with no second line to drop on, would need a control she didn't ask for;
  today a group is still made by dropping a line on another. Ask only if players ask for it.)

## Second landing (a new task, for her call): groups with no lines
- **Model:** groups stored once in their own table (id, parent, name, bullet look), each line keeping only its own
  group id. Membership and nesting are read from the table; a group with no lines stays until deleted. The per-line
  copies (`group_name`, `group_look`, `outer`), `group_chains`, `chain_ops` and `edit_group`'s rewrite of every line
  go: renaming a group becomes one row. The save already writes nested groups as a table (`LGN1`); it widens to every
  group, and old saves build the table from their lines' chains at load.
- **Work:** a group op in the undo history (sim), the snapshot sends the table, `lineGroups`/`groupTree` read it, the
  Lines tab lists a group with no lines (sorting, filters, the eye, figures, and every `ls[0]` there are written for
  one or more lines), the group view shows an empty group, and a drop onto an empty group's row joins it.
- **Size:** about 2-2.5 hours, two landings (sim and save, then app). Builder: Claude Opus or Neon for the sim part.
- **Question for her:** is a group with no lines worth that, or is "a group stays while it has a line" enough for now?

## Edit time and derived state
- **Edit time:** less than today: membership edits and line deletes no longer run the settle loop over every line.
  Nothing added per edit or preview.
- **Derived state:** none new. (The per-line copies of group names are derived state the second landing removes.)

## Production files
- trainworld/sim/src/track/wasm/groups.rs#settle_groups#run_chains#set_group_members#set_line_group
- trainworld/sim/src/track/wasm/lines.rs#remove_line
- trainworld/app/src/game/groupAhead.ts#settle#groupGuess
- trainworld/app/src/game/lineGroups.ts#lineGroups#groupTree
- trainworld/app/src/ui/inspector/GroupInspector.tsx#GroupInspector
- trainworld/app/src/ui/HelpPanel.tsx
- trainworld/app/src/i18n/messages/en.json
- trainworld/docs/ui-inspectors.md
- trainworld/docs/track-and-service.md

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (sim changed), then `agent_cargo.py wasm` for the
  game run.
- `npm run check --prefix trainworld/app`
- One game run with one screenshot (the sim changed, so App logic rather than UI only): a fresh Berlin game
  (`?new=1`), two short lines by `act.drawTrack` and `act.newLine`, dragged together in the Lines tab into a group (the
  player's path), then one dragged out. It must show the group still listed with one line; then open the group view,
  screenshot the title (trash beside the pencil) to scratch/t6897/t6897-title.png, press R (name box opens), Esc, click
  the trash: the group is gone from the Lines tab, the line is ungrouped, the panel is closed; Ctrl+Z brings the group
  back.
- `node trainworld/checks/gates.mjs --change feature`
- No unit test: removing a rule, checked by the run.

## Goals
No goal is made less true. No refusal or rollback added.

## Estimate and builder
- About 25 lines removed in sim and app, about 25 added in the UI and strings, two doc paragraphs. Similar: small UI
  landings with a sim touch run 40-60 min including the WASM build. **About 45-60 min.**
- Builder: Astra. Budget: App logic (Rust tests, typecheck, 1 game run with its screenshot), one step up from the UI
  row the brief named, because the dissolve rule is in the sim.

VERDICT: simplest for 1-line groups and the trash button; 0-line groups need the stored group table (second landing),
which is simpler than today's model too, at about 2-2.5 hours.
