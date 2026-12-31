# T-8493: rebuild selected track as monorail, rubber-tired metro or maglev

**Call made mid-build, 12-30 23:23 (orchestrator, to t8493):** Review findings in C:\Users\anita\projects\maps\artifacts\trainworld\review\t8493-T-8493-code-written-20261230231903227370-neon.md. Check each finding against the code, fix the real ones and name the others.

**Call made mid-build, 12-31 00:29 (orchestrator, to t8493):** The second review (Opus) asks for three mends: C:/Users/anita/projects/maps/artifacts/trainworld/review/t8493-T-8493-final-20261231002444116437-opus.md. All three are right. 1: rebuildQuote gets its own stop sign in stopSign.ts, called off at each new ask and by callOffFor; a skipped or called off answer (an empty array, or a price of 0 from rebuild.rs:1234) must never be shown as a quote, so add one app test for that. 2: rebuild_quote opens with begin_quote like the other quotes with services. 3: the wiki page levels-and-tunnels.md and the comment at params.rs:455 say the new rule. Also add the two missing cases from its Neon section to an existing crossover test (a host already of the new kind; a reason from an unpicked crossover). Then the full Rust run, typecheck, and one edit-work count with --saves typical. Report done.

**Call made mid-build, 12-31 00:59 (orchestrator, answering t8493's question 1):** Leave the count to the landing: it runs edit-work on the joint tree, typical and big. No rebase. Finish what is left (full Rust, typecheck, the wiki and the comment) and report done, with one line for the landing naming which steps of edit-work your change could touch. Question: "T-8493 edit-work --saves typical stopped before measuring because master sim changed in track/net/cycle.rs. The check requires node trainworld/checks/agent-tree.mjs rebase t8493 which commits work in progress, and worker rules say never commit. Can you rebase the tree now or explicitly authorize that command, or should I leave the count for landing? I recommend an orchestrator rebase now so I can rebuild WASM and finish the count."

## Settled after the check (12-30, notes/T-8493-check.md, pass with fixes; this wins over the text below)
- **Quote:** `rebuild_quote` runs its trial with `Pricing::None` (it prices by `full_price` and `trains_to_buy`), so no scan of the whole network.
- **All readers of the old 1, 2, 3** change too: `issues.ts#refusalSpec`, `EdgeLook.kind` in `protocolState.ts` and its narrowing in `clockWordPieces.ts`, `pieceAhead.ts#KIND_OF_OP` and `#pieceGuess` (not `#withShown`; its `joins` test widens to rail-like kinds), both draws in `edit_fuzz.rs`.
- **Counts:** `refused` and `skipped` hold only pieces the player selected, never the crossovers step 4 adds.
- **The refusal names the kind that is the odd one out:** where a monorail, rubber-tired or maglev piece meets rail, `JoinsOwnOnly` carries the higher join group, as `validate.rs` does, whichever way the change goes.
- **Step 7:** a piece refused for its shape takes its whole joined group with it in one go, never one piece per round.
- **`family_ops`:** the train choice resets for every kind outside train (not only tram), and the way back is read beside the way out. Waypoints follow their piece: say so in one line of the report.
- **Expected results that change (approved):** `rebuilds_between_rail_and_tram` (the quote now holds the trains, so it equals what is charged) and `t4483_retyping_rail_leaves_monorail_alone`.
- **Tests:** the neighbor checks go into `track_changes_type_with_all_it_joins` (R109's slot). The game run uses a scene from docs/test-scenes.md; if it doesn't come up in two runs, stop and report the shape you need.
- **Order:** after T-8473 landing 1 and T-8476. Production files also: `app/src/game/issues.ts`, `app/src/workers/protocolState.ts`, `app/src/workers/clockWordPieces.ts` (find their folders).

Track lead's planner, 2026-12-30. **Read** = from the code on master, **counted** = grep, **guess** = neither. No game, build or test was run.
Second half (some tracks of a bundle): `T-8494-plan.md`.

Her words, 12-30: "when we select track we should be able to rebuild it not only as tram/train/high speed, but also as rubber tire or maglev or
monorail (if those modes are enabled)."

## What the player sees
- The selection bar's type buttons are: train, high speed, tram, monorail, rubber-tired metro, maglev. A type shows when its mode is ticked in Modes,
  the game already has some, or the selection holds some. Train always shows. With the default modes the bar looks as it does today.
- Blueprint changes at once, free, with undo. Built track: pick the type, see the price, Rebuild, answer the question. No undo after. As today.
- Every line that runs wholly on the changed track becomes a line of the new type and gets that type's trains, bought in the same edit.
- Track that would end up joined to another type is outlined red and stays as it is, with the text the game already has:
  "Monorail track can only join other monorail track."
- To change one line of a joined network, select everything joined to it, or remove the joining track first.

**Left out:** cable (always two tracks in a loop) and busway (buses). They are not offered, and a selection of only cable or busway keeps the bar it has today.

## What is there now (read)
- A piece of track holds one type. Saves already store all nine (`TrackKind`, Maglev = 8), so **the save level doesn't change** and the real networks
  are not rebuilt.
- The buttons are filtered to types that join train track, and show only when the selection holds train, high-speed or tram track (`Blueprint.tsx#BlueprintBar`).
- **The quoted price leaves out the trains.** `rebuild_quote` gives only `full_price`; `rebuild_pieces` also charges `trains_to_buy`. Tram to train does this today already.
- The type travels as 1, 2, 3 (regular, high speed, tram), mapped separately in at least four places: `game/rebuild.ts` `KIND`,
  `blueprintPick.ts#kindPicked`, `pieceAhead.ts`, and the sim's `rebuild_pick` and `set_edges_kind`.
- `wasm/rebuild.rs#kind_ok` refuses any type outside the piece's own join group (`Issue::KeepsKind`), before looking at what is joined.
- `family_after`, `tram_after` and `family_ops` move stations and lines only between train and tram.
- `plan_edges` tries the whole selection, drops the pieces blamed, and tries again, up to 200 rounds. One joint to a type that stays would peel a long
  line off one piece per round.
- R109 and `GOALS.md` Track 4 both say a type outside train, high speed and tram joins only its own. **This plan keeps both as written.**

## Design
1. **One number for a type: the sim's `TrackKind` plus one, and 0 for no change.** So 0, 1 and 2 keep their meaning and only tram moves, from 3 to 4. The 1/2/3 maps go. 3 is now street tram, which is refused, so a missed caller fails its test instead of
   doing something else. Callers that pass 3 (counted): 12 in Rust tests (`rebuild_tests.rs` 10, `bridge_tests.rs` 1, `move_plan_tests.rs` 1), the list in `checks/incremental-state-rows.mjs`, and `edit_fuzz.rs`, which draws 0 to 3. The other test files the check names pass 0, 1 or 2 and stay as they are.
2. **`kind_ok` asks what is offered, not the join group:** the target is rail-like (not cable, not busway) and so is the piece.
3. **Joined track changes together or not at all.** Before any trial, group the changing pieces by what they are joined to. If the target's join group
   differs from that of a track joined to the group that stays, the whole group is refused with that joint's `JoinsOwnOnly`. One pass, no rounds.
   - Why whole: a line left half converted runs nowhere, and the player would pay for it.
   - Why not cut the joint for them: it breaks lines without being asked, and needs two separate track ends at one place.
   - "Joined" here is by node, as `check_node_with` judges today. A change to only some tracks never reaches this: T-8494 allows it only between ordinary and high speed.
4. **Crossovers** whose host pieces all change go along (selections leave crossovers out today). They join the selection before planning (`rebuild_pick`, and `set_edges_kind` for blueprint), so the price, the preview and the refusals, which are read from the plan's ops, have them too.
5. **Stations:** `family_after` returns the target type instead of tram or regular. Platforms are clamped to its limits (monorail 40-120 m, rubber-tired
   40-200, maglev 40-320, tram 20-80, read). A station with platforms on both changing and staying track refuses the group, as train to tram does today.
6. **Lines:** a line's type is read from its stops (`Network::line_type`), so it follows by itself. A running line is on joined track, so step 3 keeps it whole.
   The player's train choice is dropped where the new type doesn't have it, as for tram.
   - *Not taken from the check:* a refusal for a line that is already broken and has stops on two separate networks. It doesn't run before or after, and refusing would stop a rebuild because of a line the player can't see running.
7. **Everything else is refused by checks that exist:** monorail below ground, curves under the type's minimum (monorail 30 m, maglev 100 m), slopes,
   platforms too close to a joint. Such a piece takes its whole group with it when the join group changes; within train, high speed and tram it is
   refused alone, as today.
8. **Price:** the full price of what changes at the new type's rate, plus stations whose type changed, plus trains. Nothing back.
   **The quote gets the trains too** when a line changes type, so the question asks for what is charged. That needs the lines timed again, which today's trial skips (`trial_check`): one `trial_with` per choice, the work Rebuild itself then does, called off when the choice changes. Level and high-speed quotes keep today's trial.

## Landings
1. **Sim: any rail-like target** (about 280 lines plus tests, guess; Opus). Steps 1 (sim side) to 8.
2. **App: the buttons and one type table** (about 120 lines, guess; Sonnet). Lands in the same round, since the numbers change on both sides.

## Production files
- `trainworld/sim/src/track/wasm/rebuild.rs#kind_ok`
- `trainworld/sim/src/track/wasm/rebuild.rs#family_after`
- `trainworld/sim/src/track/wasm/rebuild.rs#tram_after`
- `trainworld/sim/src/track/wasm/rebuild.rs#family_ops`
- `trainworld/sim/src/track/wasm/rebuild.rs#plan_edges`
- `trainworld/sim/src/track/wasm/rebuild.rs#rebuild_pick`
- `trainworld/sim/src/track/wasm/rebuild.rs#rebuild_quote`
- `trainworld/sim/src/track/wasm/links.rs#set_edges_kind`
- `trainworld/sim/src/bin/edit_fuzz.rs`
- `trainworld/checks/incremental-state-rows.mjs`
- `trainworld/app/src/ui/Blueprint.tsx#BlueprintBar`
- `trainworld/app/src/game/rebuild.ts#kindOffered`
- `trainworld/app/src/game/blueprintPick.ts#kindPicked`
- `trainworld/app/src/game/blueprintPick.ts#pickedState`
- `trainworld/app/src/game/pieceAhead.ts#withShown`
- `trainworld/app/src/workers/protocolEdits.ts`
- `trainworld/app/src/workers/clockEdits.ts#rebuildArgs`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/docs/ui-building.md`
- `trainworld/docs/track-and-service.md`

## Tests (Rust)
R109's row is full (five, counted), so one of its tests is replaced and the refusals go in a table that exists.
- **`rebuild_tests.rs` `t4483_retyping_rail_leaves_monorail_alone` becomes `track_changes_type_with_all_it_joins`**, in its place in the row:
  - A separate metro line of three stations becomes monorail: one edit, same line and stops, monorail trains, platforms at most 120 m, and the cash paid is the price quoted, trains included.
  - The same line joined at one end to train track that stays: nothing changes, the whole line is refused (`JoinsOwnOnly`). With both selected all of it changes, crossovers too.
  - As blueprint: free, and one undo brings back types, platforms and lines.
- **`edit_table_tests.rs`, rows in a test that has a row:** the layout now allowed (separate train track to monorail), and its neighbors still refused: cable (`KeepsKind:Cable`), busway (`KeepsKind:Busway`), underground track to monorail, a 60 m curve to maglev.
- **One expected result changes, approved by this plan:** the old test rebuilds a regular and a separate monorail piece as high speed, then regular. Old (read): one changes, the monorail is refused with `KeepsKind:Monorail`. New: both change.
- Tram to train tests may quote a higher price now that trains are in it. The builder lists each, old and new; if one changes for another reason, stop and ask.

App: typecheck and one game run: monorail on in Modes, a separate built metro line selected, Rebuild, its line runs. On master the button isn't there, so there is nothing to compare.

## Player text
| Key | Where | Old | New |
|---|---|---|---|
| `blueprintPick.toMonorail` | "Rebuild 2.5 km to ..." | none | monorail track |
| `blueprintPick.toRubberTyred` | same | none | rubber-tired metro track |
| `blueprintPick.toMaglev` | same | none | maglev track |

Reused as they are: the type names on the buttons, `rebuild.*`, `issues.monorailJoin`, `issues.rubberTyredJoin`, `issues.maglevJoin`.
`blueprint.hsrTip` ("Costs {factor}x as much as regular track") is reused on every type with a price factor above 1: high speed 1.5x as today, and maglev 4.5x (read).
Monorail, rubber-tired metro and tram have factor 1 and show the name only.
Changelog, area track: "Rebuild track as monorail, rubber-tired metro or maglev".

## Checked by a person
- The bar with six type buttons: does it still fit on one row, and on a phone. This is the likeliest thing to look wrong.
- A line converted on a real save looks right on the map: platforms, trains, colors.

## Order
- After T-8476 (shares `links.rs`) and T-8473 landing 1 (shares `blueprintPick.ts`). T-8460 and T-8484 share only docs.
- T-8438 also changes `links.rs`, `protocolEdits.ts` and `clockEdits.ts`; whichever lands second rebases.
- Before T-8494 landing 2, which changes the same functions.

## For Anita
Nothing. Real rubber-tired networks stay normal metro, as she said on 12-30.
