# T-7659 plan: the Passing tracks button joins loose outer tracks that are already there

**Don't build yet.** It changes rule R82 and needs Anita's OK. Split off from T-7667 (notes/T-7667-plan.md), which lands first and whose count says what the 7 stations look like. No note names them, so today nobody knows whether they have room to join.
By reading master 02e54d131, 2026-12-24; nothing was run. Rust paths are under `trainworld/sim/src/track/`. Budget row: "Trip figures, sim", plus 1 screenshot.

## First: is it worth building?
T-7667's count lists every station on both player saves with a loose outer track, and which have room to join where the track stands.
- **None of the 7 has room:** drop the task. A player can delete the loose tracks and press the button.
- **Some have:** give Anita the number with the question at the end.

## The rule
**A station has passing tracks when more of its tracks join the line than the line has. Where outer tracks stop loose, the button joins those tracks where they stand, or refuses.** It never lengthens them and never adds a track beside them.

Why no lengthening: carrying loose tracks on, and laying only a missing side, caused most of the old plan's code and three of its gaps. Loose tracks laid by the picture's `+` stop 4 m past the platform and can never bend in there; the player asked for loose ends, and the button refuses.

## What the player sees

| Station | Now | After |
|---|---|---|
| Outer tracks loose, with room | Button lit, can't be pressed | Can be pressed: the tracks bend onto the line, free |
| Outer tracks loose, no room | Same | Grey button, "Passing tracks can't be laid at this station." |
| One loose outer track, none on the other side | Same | Joined the same way; no second track is added |
| Four tracks joined, a fifth loose | Same | Same as now: lit |
| One loose among four (three joined, line of two) | Same | Same as now: lit, since trains can pass one way |
| Crowding panel, Build all | Lit, left out | Same as now |

Nothing changes by itself on load. On constructed track the bend is made at once, at that station only, on the click.

## Steps
1. **Count** (`compile.rs` `fed_by`). Walk on by all laid tracks, as now. Only at the stop, `own` becomes the tracks of the piece there that have a laid partner across (`linked_ends_at`). Changing the walk's own comparison would send it past the loose ends down the line; reading only the first piece would miss ends past a joint.
   - Four with two loose gives 2 against 2: none. A loose end the player joined with a drawn single has a partner, so it still counts.
2. **Which are loose** (`compile.rs`, new `loose_outer(n)`): at each stop of the same walk, the outermost laid track on each side with no partner across, as (piece end, slot). `fed_by` and this read one shared walk.
3. **Join** (`passing.rs`, new branch of `passing_ops`). With `loose_outer` not empty and state 0, no window is cut and no track added: `meet_across` gets those pieces as they stand, with the loose slots as its keys, and joins each end that has no partner to what its neighbour joins. `bend_fits` (T-7667) refuses when any has no room, all or nothing. An end already joined is left. A loose track may have bends of its own, so here the gap is measured at its end, and room stops at a bend already there.
   - No platform is added. The old button and `+` both gave these tracks one.
   - On constructed tracks no Construct follows, so `Op::Outer` goes in the same edit and stopping lines move out as after a normal Construct. Planned tracks wait for Construct, as now.
   - The price is 0. `passing_no_room` is true when the join is refused.
4. **The panel.** The wasm `station_passing_state` answers 3 where `loose_outer` is not empty and the state is 0. Inside Rust it stays 0 to 2, so Construct, loading and the refusal test read what they do now. In the app 3 is "on" everywhere but `StationUpgrades.tsx`, which makes it pressable, so Build all never touches a track left loose on purpose.
5. **Docs.** Row R82; `docs/track-and-service.md` "Passing tracks"; `wiki/station-upgrades.md` (it says more tracks than the line means passing tracks).

## The check's gaps

| Gap | Settled |
|---|---|
| `fed_by` walks past loose ends, or misses them past a joint | Step 1 |
| One side loose only | Joined, nothing added |
| Loose on purpose | Only a click on that station's own button joins them; Build all leaves them out (step 4) |
| Built tracks joined where they stand skip `Op::Outer` | Step 3 |
| Test cap: R82 has 5 of 5, R97 5 of 5 | Cases go into `t7631_a_tail_merge_counts_as_a_track` (R82) and `t7631_passing_tracks_join_before_a_branch_with_room` (R97). No new test function |
| `held-saves.mjs` baseline | Needed here: loading reads state 2 (`wasm/saves.rs`). Master's last result: 11 saves, 0 failures (notes/T-7618.md). Take it again on master the day this starts |

## Readers

| What | Read at |
|---|---|
| `fed_by` | compile.rs `station_passing_state` only |
| `station_passing_state` in Rust | passing.rs:40, wasm/links.rs:289-290, wasm/saves.rs:142, wasm/upgrades.rs:168 |
| the wasm one | app/src/workers/clockQueries.ts:52, 57, into upgradeRules.ts, StationUpgrades.tsx, CrowdingUpgrades.tsx |

## Tests
- R82's test: four tracks with two loose is state 0 inside Rust and 3 outside; a fifth loose track beside four joined ones keeps the state.
- R97's test: a station's piece widened by Add a track on both sides, ending at a branch 50 m out: every outer end joined, price 0, old rails kept, state 1; the same on constructed track is state 2 at once. Branch 15 m out: refused, save unchanged. One side only: joined, three tracks.
- `upgradeEligibility.test.ts`: state 3 is "on" and in no bulk list.
- `t6571_passing_tracks_with_branch_keep_spacing_along_platform` checks state 1 before and after singles join two loose ends. Before becomes 0, after stays 1: a changed expected result, for approval. Any other: stop and report.

## Simplicity, edit time, state
- Track rules: 0 rows added, 0 removed, R82 reworded.
- Edit time ok: the walk is the one already made (4 steps each way), plus partner lookups at two nodes. Derived state: none.
- Goals: Track 1 (placed track moves only on the player's act) holds, since the click is on that station. Track 4: a refusal here takes away nothing the button does today.

## Deletes

Nothing: no old path stays beside a new one.

## Production files

- trainworld/sim/src/track/compile.rs#fed_by#station_passing_state#loose_outer (new)
- trainworld/sim/src/track/passing.rs#passing_ops#passing_quote#passing_no_room
- trainworld/sim/src/track/addtrack.rs#meet_across
- trainworld/sim/src/track/wasm/upgrades.rs#station_passing_state
- trainworld/sim/src/track/wasm/offset_tests.rs#check_passing_obstacle#t7631_a_tail_merge_counts_as_a_track#t7631_passing_tracks_join_before_a_branch_with_room
- trainworld/app/src/game/upgradeRules.ts#PassingInfo
- trainworld/app/src/game/upgradeEligibility.test.ts#*
- trainworld/app/src/ui/inspector/StationUpgrades.tsx#StationUpgrades#UpgradeButton
- trainworld/app/src/i18n/messages/en.json
- trainworld/docs/track-rules.md
- trainworld/docs/track-and-service.md
- trainworld/wiki/station-upgrades.md

## Done
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/game/upgradeEligibility.test.ts`
- `node trainworld/checks/held-saves.mjs`
- `node trainworld/checks/gates.mjs --change fix`

Estimate: 60 to 80 minutes (a guess). Builder: Gemini Neon.

## For Anita
**R82**
- Now: "A station already has passing tracks, and can't add more, when its track continues and every side that does has fewer tracks than the station."
- New: "A station already has passing tracks, and can't add more, when its track continues and every side that does has fewer tracks than the station joins to it." (28 words)

A player sees: at a station whose outer tracks stop loose, the Passing tracks button can be pressed and joins them to the line for free.
New texts: hover, last line, "Click to join the loose tracks to the line"; message after the click, "Passing tracks joined to the line."

VERDICT: simplest
