# T-7881: new quad track runs A B A B, with a setting for A A B B

**Call made mid-build, 12-25 23:42 (orchestrator, answering t7881's question 1):** Use the trusted command as it is, now: the ledger decides what it gets, and that is enough. My two-core line only means no full Rust run before 01:00; the landing agent does that one anyway. Question: "agent_cargo.py filtered test requests 3 cores with minimum 2 and has no cap flag. Brief says two at most until 01:00. Can I use the trusted filtered test as-is before then, or should I defer it and report after check only? I prefer the trusted command if the ledger caps it."

**Call made mid-build, 12-25 23:52 (orchestrator, to t7881):** Go on past the checkpoint; the review runs once you hand back. Left: typecheck, gates, agent_cargo.py test with no names, then one short game run: with the setting off a new quad is ABAB, with it on AABB, the toolbar arrows agree before the first click, a quad from an old save keeps its directions, track drawn on from an AABB quad stays AABB, and putting one track back to automatic gives what the setting would lay. One screenshot of the setting in Settings, Game. No full Rust run: the landing agent does it before the merge. Also say what the check's warnings are, if any are new.

**Call made mid-build, 12-26 00:24 (orchestrator, to t7881):** Review of T-7881: one finding, seen in the code by the landing agent. wasm/draw.rs laid_tracks clears r.partner only in the automatic branch. A quad laid by direction with picked ways on slots 0 and 3 (such as [left, 0, 0, right], or all four [left, right, left, right]) keeps Tracks::new(4)'s nested partners 0-3 and 1-2 on an ABAB quad. Clear the partner on every slot of a fresh quad whenever a way is given, picked or automatic, so repair pairs by the ways that were laid. Check that a picked AABB still gets 0-3 and 1-2. Add a picked case to t5186. Second, answer in the notes, run it if needed: t7227 legs_on_the_other_pair_share_a_drawn_crossovers_nodes got the AABB setup; which assertion fails on ABAB, and is it only the fixture or does a drawn crossover's leg really differ from its twin on an ABAB quad? If it is real, stop and report it. Run the module tests and gates, update notes/T-7881.md, and end with Fate. Leave test --full to the landing.

Checked 12-25 (`notes/T-7881-check.md`: pass with fixes, taken in). The check read the setting the other way round, before Anita turned it over.

Anita 12-25: "some people requested to be able to set the default track directions, especially for quad. i agree i think the AABB quad track is a bit confusing and the odd one out. i think we could juts add this as a toggle
in "game" settings like "quad track default direction ABAB" and then if you enable it it makes it ABAB. maybe default enabled tbh."

Then, 12-25: "lets have the toggle be like AABB if enabled and ABAB if disabled. and i think lets just have it say, as i said, "Quad track default direction AABB"".

This changes her 12-02 call (T-5186: "Bare 4-track defaults to W,W,E,E"). Quads are the odd one out today: every other even count alternates, and so does a double made into a quad with Add a track.

## The rule

**A new quad that copies no directions runs A B A B, or A A B B when the setting is on. The setting is off by default. The setting only changes track laid after it.** Directions copied from the track it carries on from (R68) and ones the player picks in the
track bar both win, as now.

`TrackRec::way` 0 on a 4-track piece keeps meaning A A B B, so no existing quad changes and no save is converted. The new quad stores its four ways, with `set` false, as a double widened to a quad already does. Changing
`default_way` instead would turn every existing quad round, or need a save conversion.

## Changes

1. `sim/src/track/wasm.rs`, `wasm/draw.rs`: `quad_by_direction` (false by default) on the track API with a setter, like `set_auto_crossovers`. `laid_tracks` gives the slots of a 4-track piece with no picked way the alternating ways when it is off. `carried_ways` still writes over them. `laid_tracks` clears those slots' partners, so `repair` pairs 0-1 and 2-3; a fresh quad starts
   paired 0-3 and 1-2, and that would be kept.
   The other two callers (`wasm/end_join.rs`, `wasm/stroke.rs`) take the same argument.
2. `wasm/oneway.rs`: putting a quad's track back to automatic gives the way the setting would lay, so the reset agrees with the drawing. One helper answers both. The track stays unset (`set` false).
3. App: `quadByDirection` in the display settings (`game/ui.ts`), off by default, sent as `autoCrossovers` is (`workers/clockClient.ts` both places, `clock.worker.ts`, `protocolEdits.ts`, `clockFollowUpOrder.ts`). A check under "Auto-build crossovers"
   in the Game section (`ui/SettingsTab.tsx`).
4. `ui/ToolBar.tsx` `WayPicker`: its arrows before the first click follow the setting. `game/blueprintPick.ts` 409 asks whether a track differs from the default: it asks with the setting too (`defaultWay` in `game/oneTrack.ts`). `defaultWayFor` takes the setting as an
   optional argument, A A B B without it: `trackWay` reads saved quads with it and must not follow the setting.
5. `wiki/tracks.md`, then `wiki/read/tracks.md`: "Bare four-track pieces default to by direction (A A B B)" becomes the new rule. `docs/track-and-service.md` doesn't state the default; one line on the setting goes beside the directions of new track.

No track rule row changes. No edit does more work.

## What the player will see

New four-track pieces run left, right, left, right (mirrored where trains keep left). A check in Settings, Game, off by default, makes them A A B B. Quads already on the map stay as they are, and a quad drawn on from one copies its directions.
Real-world network track is not touched: it is laid as doubles.

## Strings (new, her wording)

- Label: "Quad track default direction AABB". No hover.

## Tests

No new test functions: the cases below go inside `t5186`, as no track rule row names a new one.

- `t5186_bare_quad_defaults_wwee_and_double_merges_preserve_directions` keeps passing with the setting on; with it off the bare quad is A B A B and merged doubles are unchanged.
- `t6080_carried_ways_continuations_splits_branches_and_single` part 3 and `t6188_t6189_branch_joins_picked_pair_and_copies_its_ways` lay bare quads as A A B B: they turn the setting on, their expected results unchanged. Any other test that
  fails in the full run for the same reason does the same, and the report lists them.
- A new A B A B quad pairs its tracks 0-1 and 2-3, and a track put back to automatic is not marked as set by the player.
- A quad drawn on from an A A B B quad stays A A B B with the setting off. Picked ways win.
- Flipping the running side mirrors a new quad, and a save opens with every track's way as saved.
- One game run: draw a quad with the check off, then on. One screenshot of the arrows and one of the setting.

## Production files

- trainworld/sim/src/track/wasm.rs
- trainworld/sim/src/track/wasm/draw.rs#laid_tracks#set_quad_by_direction
- trainworld/sim/src/track/wasm/end_join.rs
- trainworld/sim/src/track/wasm/stroke.rs
- trainworld/sim/src/track/wasm/oneway.rs
- trainworld/sim/src/track/tracks.rs#set_slot_way
- trainworld/sim/src/track/wasm/bundle_ways_tests.rs
- trainworld/sim/src/track/wasm/conns_tests.rs
- trainworld/app/src/game/ui.ts
- trainworld/app/src/game/blueprintPick.ts
- trainworld/app/src/game/trackShare.ts#defaultWayFor
- trainworld/app/src/game/oneTrack.ts#defaultWay
- trainworld/app/src/ui/SettingsTab.tsx#GameMode
- trainworld/app/src/ui/ToolBar.tsx#WayPicker
- trainworld/app/src/workers/clockClient.ts
- trainworld/app/src/workers/clock.worker.ts
- trainworld/app/src/workers/clockFollowUpOrder.ts
- trainworld/app/src/workers/protocolEdits.ts
- trainworld/app/src/i18n/messages/en.json
- trainworld/app/src/i18n/context.json
- trainworld/wiki/tracks.md
- trainworld/wiki/read/tracks.md
- trainworld/docs/track-and-service.md

## Estimate

About 60 minutes.

VERDICT: simplest
