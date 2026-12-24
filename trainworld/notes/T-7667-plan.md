# T-7667 and T-7659 plan: the Passing tracks button leaves every outer track joined, or lays nothing

One plan, one landing, both tasks. By reading master f256cd26e, 2026-12-24; nothing was run. Paths are under `sim/src/track/` unless full. Start after T-7618 lands. Its tree doesn't touch `addtrack.rs`, `passing.rs` or `compile.rs`; only the two track docs overlap. Budget row: sim, plus 1 screenshot. Line counts below are guesses. Checked once (notes/T-7667-check.md, pass with fixes); its points are settled here.

## The rule

After the Passing tracks button, every outer track at the station is joined to the line at both ends. Where that can't be done, nothing is laid and the button says so. One exception, kept: at a bare track end there is no line to join, and the tracks run to the end as now. A station whose button is already lit can't be pressed, so it stays as it is.

- T-7667 is the "can't" half: a branch leaves too close to the platform.
- T-7659 is the "already there" half: outer tracks exist but stop loose, so the button carries on from where they stop.

## Can the tracks be joined near a branch after all?

No simple way. A new track 4 m out needs 25 m to bend onto its neighbour, one 10 m out (side platforms) needs 39 m, and that is already the tightest curve regular track allows. The ways looked at:

| Way | Verdict |
|---|---|
| Use the branch's own switch | The bend still has to end before the switch. Same room, no gain |
| Join onto the branch, further along it | Trains staying on the main line could never use that track |
| Run past the branch, join the main line beyond | Works on the side away from the branch. On the branch's side the new track cuts across the branch's rails, and trains for the branch can't reach it |
| Lay only the side that fits | One direction could pass, the other not. Leaves the fault she called bad |
| Move the branch | Moves placed track (Track goal 1) |

Running past the branch would be about 120-180 lines (a guess): the walk must pick the main line among two pieces, `joint_layout`/`station_joint` compare three pieces, and `find_crossings` makes no flat crossing within 25 m of a shared node, so capacity would miss the new one. It also adds a rule for what branch trains do. Not worth it: refuse.

**Simplest model:** the new tracks are laid once, read-only, on the pieces as they stand, and both the price and the edit take that result or its refusal. `add_tracks_on` already does this for the price: it takes `&self` and carries the platform strip over joints. A full trial edit would also be one function, but T-3972 measured it at 45 ms a station (200 at worst) and dropped it. Nothing new is stored.

## What the player sees

| Station | Now | After |
|---|---|---|
| Branch too close at an end | Laid, loose there | Nothing laid. Grey button, hover: "Passing tracks can't be laid at this station." |
| Same, but a crossover before the branch has room in front of it | Laid, loose | Laid, joined in front of the crossover |
| A crossover with another platform close behind, no room before it | Laid, loose | Refused, as above |
| Outer tracks already there, loose | Button lit, can't be pressed | Button can be pressed: the tracks are carried on and joined |
| Loose outer track on one side, none on the other | Button lit, can't be pressed | That one is joined, the other side gets a new track |
| Same, but no room to join | Button lit | Refused, as above |
| Everything else | Joined | Same track, same price |

**The message can't be seen today.** Where passing tracks can't be laid the price is NaN, `upgradeCellState` says "ineligible" and `StationUpgrades.tsx` leaves the button out. So the button must be drawn grey with the sentence as its hover (step 5). String reused, none new. A loose track that has room where it stands is only bent in, so its price is $0, in the usual price line.

## Steps

1. **One join test** (`addtrack.rs`): `Network::new_ends_meet(node, c, d, keys)`, taken out of `meet_across`' "existing joint" half. `c` is the piece end facing `node`. It gives, per new track, the track ends across it joins, or "no room", or "nothing across".
   - It works at a planned junction inside a piece too: `ports_at(node)`, `linked_ends_at(node, c, slot)` and `port_s(node, c)` already read one as two ends of the same piece. So leave out the track's own end `c`, not its whole piece, and read places and room at `port_s`, not at the piece's end.
   - Room runs back from there to the nearest platform edge, planned junction or piece end. Keep today's rule: one piece across needs no room, more than one needs `min_ramp_len`.
   - `meet_across` calls it after the cut and turns the answers into end ids. "No room" there returns `PassingHere`, except for old saves (`free`) and the picture's `+` (`loose_new`), which stay as they are.
2. **One laying** (`station_segment`). `station_stretch` gives each side's possible endings, longest first, in place of `last_plain`. For each, `add_tracks_on` lays that side's windows (so the strip is carried) and `new_ends_meet` judges the last piece. The first that joins, or has nothing across, wins; none is `PassingHere`. Usually that is one try.
   - It returns the windows and the laid tracks of both sides together, checked once more. `station_add_quote` prices those, and `passing_ops` cuts by the same windows.
   - A ring: a piece across that is in the walk's own windows counts as joined, as now.
3. **Loose tracks don't count** (`compile.rs` `fed_by`). Walk on by all laid tracks, as now. At the piece where the walk stops, `own` is its laid tracks with a partner across (`linked_ends_at`). Four with two loose is 2 against 2: no passing tracks. A fifth, loose track beside four good ones changes nothing, and neither does one loose among four: 3 against 2, still lit, since trains can pass one way.
4. **Each side on its own** (`addtrack.rs`, `passing.rs`). `fed_by`'s stop also tells which outermost tracks (left, right) are loose at either end of the station. Those sides are "there already".
   - The sides wanted are `passing_sides` of the tracks without those. On pieces as wide as the station, only a missing side is laid; beyond the stop, both. A loose track on a side `passing_sides` doesn't want is left alone.
   - `station_joint` compares the two pieces as they will be after laying, so a wide piece may run on into a narrow one.
   - Where a loose track ends and the walk goes on, the new track starts there and joins the loose track straight across (picked before the neighbour's partner). It eases from the loose track's place (`end_eases`), and that bend counts against the room at its far end when both are on one piece.
   - Where the walk can't go on, `new_ends_meet` joins the loose track where it stands, its key passed as one of `keys`. This bends it at once, constructed or not, for $0. An end already joined is left.
   - `built_planned` becomes "a planned track was added to a built piece". With only joins made, `Op::Outer` then runs in the same edit, since no Construct follows.
   - `passing_platforms` takes the outer keys rather than only the new ones, adds a platform where one is missing, and reads the inside neighbour as "beside".
5. **Grey button** (`StationUpgrades.tsx`). A rail or tram station that isn't one-track and has `passingBarred` draws the passing button disabled, as the lit one is, with the name and `issues.passingHere`. The Crowding panel keeps leaving such cells out.
   **Many stations at once.** The wasm `station_passing_state` answers 3 where the state is 0 and every wanted side is there already but loose (`Network`'s own stays 0-2, so Rust's readers don't change). `upgradeRules.ts` keeps the price for 3 and gives a new cell state `joinsLoose`: shown and clickable like `available`, but `upgradeBulkLists` takes only `available`, so Build all leaves it out. The player clicks those one by one. A station that also gets a new track stays in the bulk list.
6. **Docs.** `docs/track-rules.md` R82 and R97 (no new row), `docs/track-and-service.md` "Passing tracks". `wiki/station-upgrades.md` "Passing tracks": it says they stop at a crossover and that more tracks than the line means passing tracks; both change.

Lines, production: about 150 to come, 40 to go. Tests: about 90 to come, 25 to go.

## Rules, old and new

**R82** (Anita's word needed)
- Old: "A station already has passing tracks and cannot add more when at least one side continues and each continuing side, crossovers aside, feeds fewer tracks than the station has."
- New: "A station already has passing tracks and cannot add more when at least one side continues and each continuing side, crossovers aside, feeds fewer tracks than the station joins there." (30 words)

**R97**
- Old: "Add a track lays along a station's platform to R74's reach, past crossovers, and joins the line at a branch, count, kind or way change, platform, slope or end."
- New: "Passing tracks run past crossovers to R74's reach or a branch, count, kind or way change, platform, slope or end, and join the line at both ends or are refused." (30 words)

## Goals

- **Track 4** (refusals): Anita said yes to the branch case on 12-24 (a-2026-12-24-6). Close stations: 12-17, "i think its fine to refuse when stations are close together". GOALS.md is hers; the line to offer: "passing tracks have no room to join the line, because a branch or another station is too close".
- **Track 1, 2:** no other station's track moves. **Track 8:** no new row. "or are refused" replaces a gap that was never in the rules.

## Changed expected results, for approval

| Test | Old | New |
|---|---|---|
| `wasm/offset_tests.rs` `t6571_passing_tracks_with_branch_keep_spacing_along_platform` (R89), branch at 30 m, side platforms | Laid, loose, state 1 | `assert_passing_refused`: price NaN, `PassingHere`, save unchanged. Its spacing check moves to a branch at 45 m |
| The singles drawn from the loose ends in the same helper | On the button's tracks | On tracks laid by `+` twice, so T-7631's shape stays covered |

Any other test that changes: stop and report. `upgradeEligibility.test.ts` keeps its results and gains one case, state 3: `joinsLoose`, in no bulk list.

## Tests

R82 names five tests already and R97 four, so new cases go into existing ones, and one new test takes R97's fifth place.
- `t6571_...`: the refusal above, and an island station with the branch at 20 m.
- `t7631_passing_tracks_join_before_a_branch_with_room`: an island station with the branch at 30 m is joined (needs 25). Side platforms with a plain joint past the platform and the branch 30 m after it: price and edit agree (the carried strip).
- `t6579_passing_tracks_end_joined_past_crossovers`: a crossover at 60 m with a branch 10 m past its far end is joined before the crossover, with the crossover planned and constructed.
- New `t7659_loose_outer_tracks_are_joined` (R97): `+` on both sides, then the button: state 0, then 1, every outer end joined, 4 tracks, a platform on each, price equal to charge, old rails kept, 2 after Construct. `+` on one side: also 4 tracks, all joined. `+` with a branch at 30 m: refused. Loose tracks that end at a branch with room: joined where they stand, price 0; on constructed track, state 2 at once.

Checks: `agent_cargo.py test --full`; `agent_cargo.py wasm` and `held-saves.mjs` (`station_passing_state` is read on load in `wasm/saves.rs`; master's last recorded result is 10 saves, 382 lines, 0 failures at 2fdff544d on 12-24. If a line fails, run it once on master and list only what master passes); one screenshot of the grey button.
One count, by a temporary test taken out after: on the two saves in `checks/player-saves.json`, stations the button takes on master and refuses now, and stations whose state goes from 2 to 0 (should include the 7), with what the button then does at each. The 7 aren't named in any note I found, so this is also how they are found.

## Risks

- **More refusals than expected.** The count shows it. Report the number, don't tune the rule.
- **One loose track at each end of the station**, on different sides, still counts as passing tracks (3 against 2 at both). Rare, wrong today too, left.
- **Edit time:** the price is asked again after each edit while the panel is open. The added work is one read-only laying per ending tried. No trial edit.

T-7434 (Add a track between two loops stays loose) is the same kind of fault. Step 4's "straight across first" is the piece it would reuse; it stays separate and needs her word.

## Production files

- trainworld/sim/src/track/addtrack.rs
- trainworld/sim/src/track/passing.rs
- trainworld/sim/src/track/compile.rs
- trainworld/sim/src/track/wasm/upgrades.rs
- trainworld/app/src/game/upgradeRules.ts
- trainworld/app/src/ui/inspector/StationUpgrades.tsx
- trainworld/app/src/ui/inspector/CrowdingUpgrades.tsx
- trainworld/docs/track-rules.md
- trainworld/docs/track-and-service.md
- trainworld/wiki/station-upgrades.md

## For Anita: the two rules in everyday words

| | Old | New |
|---|---|---|
| Does a station have passing tracks? (R82) | You open a station. If it has more tracks than the line has past each end, the game says it already has passing tracks and the button can't be pressed, even when the outer tracks stop loose and no train can pass. | Same, but the game doesn't count tracks that stop loose. If the outer tracks are loose, you can press the button and the game joins them to the line. |
| What does the button lay? (R97) | You press Passing tracks. The game lays a track on each outer side, past any crossover, and joins it to the line where it ends. Where a branch is too close to join, it lays the track anyway and leaves it loose. | Same, but the game joins both ends or lays nothing. Where there is no room to join, the button is grey and says "Passing tracks can't be laid at this station." |
