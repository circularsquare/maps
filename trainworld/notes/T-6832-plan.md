# T-6832 plan: one Ctrl+Z undoes a stop edit with the crossovers it built

Planner: read-only Opus planner, 12-17. Diagnosis: T-6807-diagnosis.md (tree t6807) question 3, second lead.

## What really happens on master (the diagnosis is half right)

A panel stop edit made outside Edit stops answers, then `game/world.ts#edit` sends `finalizeLineCrossovers` as a second
message. `crossovers.rs#finalize_line_crossovers` makes up to two commits:
- the stale auto blueprints it cleans go in with `EditMode::free(false)`: a second, Recorded undo entry. One Ctrl+Z takes
  back only that cleanup (the diagnosis's case);
- the crossovers it builds go in with `EditMode::charged()`, which is `EditHistory::Final`: the whole undo history is
  cleared. Ctrl+Z then has nothing to take back. On an end-stop drop that needs a new turnback on built track, this
  is what usually happens.
Either way the stop stays dropped. This dates from T-5049/T-5054. T-6804 and T-6816 (today's undo landings) did not
cause it. T-6804's unpriced restores do mean an undo can't work out a refund from built value, so what an entry paid has
to be stored.

## Simplest model and invariant

**Invariant: one player action is one undo entry. Every commit the worker makes while applying one edit message joins
that message's first entry, and the entry keeps the construction money it charged: its undo gives that money back and
its redo charges it again.**

- **The owner** is the worker's `clockEdits.ts#apply`. It already joins an action's later commits (T-4185 `join_edit`:
  auto fast, kind headways, copy badges). The page stops sending the finalize as its own message. The edit message
  carries `finish: <line>` instead, and `apply` runs the finalize right after the op, with join on. Nothing can come
  between the two, so no second entry is ever made. Merging an entry after the fact would let a click that landed
  between them take the crossover (it would then go back to blueprint on that click's undo, and the line would stop
  running).
- **Sim:** `wasm/edits.rs#commit` already maps Recorded under join to an attached entry. Final under join goes the same
  way. The finalize's build is then attached to the player's entry instead of clearing history. Under join, only the
  finalize ever commits Final (readers below), so no other edit changes.
- **Money:** each history entry stores `paid`, the construction charge of its commit (`r.charge`, never trains: cars are
  never refunded, 6.4). Undo gives back the `paid` of every entry it takes back and doesn't make again. Redo charges the
  `paid` of the step and of each attached op it makes again, and is refused for money like trains. R102 already says
  "Undo puts ... money back exactly", so this adds no rule. Recorded edits that charge a built-value rise
  (`EditMode::recorded`, Paid) are refunded by undo too, which matches R102. The worker lists any test whose cash moves.
- **Why nothing simpler works:**
  - Joining with no stored money loses the crossover's price on undo and gives it back free on redo.
  - Keeping the build Final keeps the bug.
  - Leaving the crossovers in blueprint makes the line planned (R56), so it stops running.
  - Building the crossovers inside the stop edit's own commit means changing the answered path
    (`commit_local` "constructs nothing"), which is much bigger.
- **Crossover offer:** a stop edit that leaves an offer pending (a refusal, or a detour with minutes saved) skips the
  finish, as today (T-5055).
  - Accept: the `acceptCrossoverOffer` message carries `finish`, so the accept and its build are one entry. Accept is a
    player action of its own.
  - Decline ("Keep this way"): sends one `finalizeLineCrossovers` op with join. The worker joins only while the sim
    still holds that line's offer. That proves the stop edit is still on top, since any other commit clears the offer.
    The worker then clears the offer. This is the one join after the fact, and the pending offer is what makes it
    safe. It replaces the separate `clearCrossoverOffer` post for this case.

Track rules: adds 0 rows, removes 0. R102's Check cell gets the new test.

## Changes

- `sim/src/track/world.rs` `Back`: add `paid`. The redo stack's attached-op list carries each op's `paid`.
- `sim/src/track/world/history.rs`:
  - `commit_edit`: store `r.charge` as the entry's `paid`, for Recorded and attached entries.
  - `step`: add up what it takes back and doesn't remake (undo), or the step plus the attached ops it remakes (redo).
  - `make_again`: keep each remade op's `paid`.
  - `step_paid`: sets `r.charge` to minus that sum on undo and to the sum on redo. On redo it adds the sum to `need`.
  - `apply` and `commit_local`: push `paid` 0.
- `sim/src/track/wasm/edits.rs#commit`: `EditHistory::Final` with `self.join` maps to `HistoryMode::Off { with_edit: true }`.
  `settle` already handles a negative charge (`cash -= r.charge + trains`).
- `app/src/workers/protocolEdits.ts`: edit message `finish?: number`. `finalizeLineCrossovers` op gets `join?: true`.
- `app/src/workers/clockClient.ts` edit sink: posts `finish`.
- `app/src/workers/clock.worker.ts#handleEdit`: passes `finish` to `apply`.
- `app/src/workers/clockEdits.ts`:
  - `apply`: after an ok op with `finish` and no pending offer, turns join on, runs `finalize_line_crossovers`, and
    folds its `crossovers` summary and charge into the answer. When the finalize can't pay, the op stays ok and the
    answer carries `unpaid` for the notice.
  - `applyInner` case `finalizeLineCrossovers`: with `join`, joins only when the offer is still pending.
- `app/src/game/world.ts#edit`:
  - Works out `finish` before sending (same test as `shouldFinalizeOutside` today, on the context at send time).
  - Deletes the follow-up sends: `finalizeNow`, `finalizeAfter`, the `:240` block.
  - Accept passes `finish: offer.line`. Decline sends the joined finalize.
  - The crossover notice branch keys on `a.crossovers` for any op.
- `app/src/game/crossoverOffer.ts#showCrossoverOffer`: `stay` posts `clearCrossoverOffer` only when there is no `decline`.
- `app/src/map/buildSound.ts#afterEditSound`: the construct sound keys on `a.crossovers.built` for any op.
- Docs:
  - `docs/track-and-service.md` "Removing constructed track" (6.4): crossovers a line edit outside Edit stops builds
    are in that edit's undo step; undo gives their price back and redo charges it again. The money ledger books the
    refund against the whole game's build spending, not split by region.
  - `docs/architecture.md` (the "Crossover finalization waits in queue order" sentence): a panel edit's finalization is
    inside its own edit. Leaving Edit stops and declining an offer still queue it.
  - `docs/track-rules.md`: R102's Check cell.

Unchanged: leaving Edit stops (`map/tools.ts`) and the save flush (`clock.worker.ts#finalizeBeforeSave`) keep their own
finalize, still Final. Leaving the tool is its own action. Changing them is under "Not asked for".

## Fixes from the plan check (T-6832-check.md section 5, checked against the code)
1. Accepted: dirty across joined commits. `edits.rs#done` sets `self.last = Some(r)`, so the finalize's commit would
   replace the drop's dirty edges, lines and demand. Under `self.join`, `done` merges `r.dirty` into `last.dirty`
   (`merge_dirty`) and keeps the charge as `apply` already sums it. This also fixes the same latent overwrite after
   `withKindHeadways`' joined commit.
2. Accepted in part: booking the refund. `clock.worker.ts#handleEdit` books on `charge !== 0`. `bookCharge` already
   adds a negative build to the day, the hour and the whole-game region entries, so this needs no new code there.
   Rejected: splitting the refund by region in `clockShares.ts#onEdited`. That would be a third money path. The refund
   lowers the whole-game build total, and the original charge's region split stays. Said in the docs line.
3. Accepted: the redo entry carries the main step's own `paid` as well as each attached op's, so redo re-charges a
   Recorded edit that paid.
4. Accepted: the crossover notice ("Built N crossovers", "Not enough money") shows whatever the edit's `quiet`, as T-5237
   wants. Rejected as a separate change: the offer guards. `finish` and the decline are already worked out by today's
   `shouldFinalizeOutside` test (a.ok and outside Edit stops), so the plan already says this.
5. Accepted: `step_paid` checks money on what the step really takes, trains minus the refund on undo and trains plus
   `paid` on redo. An undo whose refund covers its trains is never refused.
6. Accepted: the readers table gains lines.rs:1072 (`remove_line` on a built bus line, `free(built)` is Final). It is a
   player's first commit and never runs under join.

There is still no third money mechanism: cash in the sim, `paid` in history, and the existing ledger taking a negative build.

## Deletes
- `world.ts#edit`: `shouldFinalizeOutside` after the answer, `finalizeNow`, `finalizeAfter`, the post-answer
  `finalizeLineCrossovers` send, and the `op.op === "finalizeLineCrossovers"` test on the notice branch.
- `buildSound.ts`: the `case "finalizeLineCrossovers"` label (folded into the `a.crossovers` test).
- The page's `clearCrossoverOffer` post on a decline that finalizes.
- `editTraits.ts` `tidyUp` stays: leaving Edit stops and decline still send the op alone.

## Readers, from a search (one owner each)

| Thing | Readers | Owner |
|---|---|---|
| finalize op sent | world.ts:213, :220, :242; map/tools.ts:331; checks/t5419-tallinn-invariants.mjs:456, :494; checks/t6713-crossover-undo.mjs:10; tools/edit_bench.mjs:272, :829 | clockEdits.ts#apply |
| finalize op traits and answer | editTraits.ts:140; checks/t5495-clock-msg-table.mjs:226; protocolEdits.ts:256; clockEdits.ts:478; clockClient.ts:162; protocolState.ts:779; clock.worker.ts:710; buildSound.ts:65; world.ts:56, :226 | clockEdits.ts |
| finalize called direct | clock.worker.ts:643 (save flush); wasm tests reach_tests.rs:195, :213, :238, :363; stubturn_tests.rs:157 | crossovers.rs |
| join_edit | clockEdits.ts:82, :84, :175, :185, :732; edits.rs:72, :112 | clockEdits.ts#apply |
| Final (`charged`, `priced(_, true)`) | bus.rs:77; lines.rs:1072; ferry.rs:91; joins.rs:95; links.rs:171, :191; move_plan.rs:418; onetrack.rs:143, :164; platpic.rs:207; stations.rs:1280; upgrades.rs:69, :86; crossovers.rs:2237 (none runs under join but the last) | edits.rs#commit |
| Back / redo stack | world.rs:333, :407; history.rs:79, :141, :150, :224, :241, :247, :282, :630 | history.rs |
| clearCrossoverOffer | crossoverOffer.ts:99; clockClient.ts:171; clock.worker.ts:939; clockFollowUpOrder.ts:101; protocolEdits.ts:555 | crossovers.rs (`crossover_offer`) |

## What the player will see

Drop a line's end stop from its panel, and the game builds the crossover the new end needs ("Built 1 crossover for
$X"). One Ctrl+Z puts the stop back, takes the crossover away and gives its price back. Ctrl+Y does it all again and
charges the price again, or says there isn't enough money. Before, Ctrl+Z did nothing, or took away only a tidy-up. The
same goes for accepting a crossover offer, and for "Keep this way". Any other undoable edit that charged construction
now gets its money back on undo too, as R102 says.

## Not asked for
- Leaving Edit stops builds the session's crossovers as a final edit, so undo history is cleared, as on master. Should
  that build also become one undoable step with its price given back? Undo would then leave the line's crossovers in
  blueprint, and it would stop running until you leave Edit stops again.
- The "Longer trains" button (LineInspector.tsx:479 loop, then `setLineCars`) and station renames (bridge.ts:741, :745)
  send one player action as several edit messages, so they leave several undo entries. File as a cousin task? Same
  fix: one message, joined in `apply`.

## Edit time
No whole-world scan in a loop, no skipped cache, no whole-save work per edit or preview. The finalize runs once per
finishing edit, as today, but inside the edit's apply. When it commits, its `pay_owed` works out the drop's owed train
work before the answer instead of after it. One network state replaces two. Stop rule: one `edit_bench --save nyc
--only order` run, end drop "built" against master's figure in the same run, both reported.

## Derived state
None added. `paid` is stored once per entry. The pending offer is the decline's proof, not a copy.

## Production files
- trainworld/sim/src/track/world.rs#Back
- trainworld/sim/src/track/world/history.rs#commit_edit#step#step_paid#make_again#apply#commit_local
- trainworld/sim/src/track/wasm/edits.rs#commit#done
- trainworld/sim/src/track/wasm/stop_edit_tests.rs#t6832_one_undo_takes_back_a_drop_and_its_built_crossover
- trainworld/app/src/workers/protocolEdits.ts#ToClock#EditOp
- trainworld/app/src/workers/clockClient.ts#setEditSink
- trainworld/app/src/workers/clock.worker.ts#handleEdit
- trainworld/app/src/workers/clockEdits.ts#apply#applyInner
- trainworld/app/src/game/world.ts#edit
- trainworld/app/src/game/crossoverOffer.ts#showCrossoverOffer
- trainworld/app/src/map/buildSound.ts#afterEditSound
- trainworld/docs/track-and-service.md, trainworld/docs/architecture.md, trainworld/docs/track-rules.md

## Done command, tests, fixture
- One Rust test (fixture: `terminus_line(true)` in wasm/tests/reach_tests.rs, or the end-drop shapes in
  wasm/stop_edit_tests.rs). On a built line, drop the end stop, join on, finalize; at least one crossover is built.
  It must show:
  - one `undo` brings back the stop count;
  - the crossover piece is gone or back in blueprint as before;
  - cash equals the cash before the drop (no trains bought in the fixture);
  - `redo` builds it again and charges the same price;
  - with cash set below the price, `redo` is refused and nothing changes;
  - after the joined finalize, `dirty_lines` still names the dropped line.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (undo money touches every undo).
  `npm run check --prefix trainworld/app`. `node trainworld/checks/gates.mjs --change fix`.
- One game run on NYC: drop an end stop from the line panel, then one Ctrl+Z. The stop count and cash are back
  (`play.mjs`).
- The `edit_bench` run above (the orchestrator's builder, with the core hold).

## Goals
No new refusal for drawing track or placing a station (Track 4, Track 9). Redo can now be refused for money, which is
no goal's list. No goal is made less true.

## Estimate
About 60 minutes of one Neon worker. This is the sim history money of T-6804/T-6816 (8-18 min) plus the app plumbing
of T-6713 (10-33 min), with a WASM build and a full suite. Builder: Gemini Neon.

VERDICT: simplest
