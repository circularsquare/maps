# T-7667 and T-7659 plan: the Passing tracks button leaves every outer track joined, or lays nothing

One plan, one landing, both tasks. By reading master f256cd26e, 2026-12-24; nothing was run. Paths are under `sim/src/track/` unless full. Start after T-7618 lands. Its tree doesn't touch `addtrack.rs`, `passing.rs` or `compile.rs`; only the two track docs overlap. Budget row: sim, plus 1 screenshot. Line counts below are guesses.

## The rule

After the Passing tracks button, every outer track at the station is joined to the line at both ends. Where that can't be done, nothing is laid and the button says so. One exception, kept: at a bare track end there is no line to join, and the tracks run to the end as now.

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

**Simplest model:** each side's walk already decides where the new tracks end. Let it end only where they can join, by the function that makes the join, and let it start where outer tracks already stop. Nothing new is stored.

## What the player sees

| Station | Now | After |
|---|---|---|
| Branch too close at an end | Laid, loose there | Nothing laid. Grey button, hover: "Passing tracks can't be laid at this station." |
| Same, but a crossover before the branch has room in front of it | Laid, loose | Laid, joined in front of the crossover |
| A crossover with another platform close behind, no room before it | Laid, loose | Refused, as above |
| Outer tracks already there, loose | Button lit, can't be pressed | Button can be pressed: the tracks are carried on and joined |
| Same, but no room to join | Button lit | Refused, as above |
| Everything else | Joined | Same track, same price |

**The message can't be seen today.** Where passing tracks can't be laid the price is NaN, `upgradeCellState` says "ineligible" and `StationUpgrades.tsx` leaves the button out. So the button must be drawn grey with the sentence as its hover (step 5). String reused, none new. A loose track that has room where it stands is only bent in, so its price is $0.

## Steps

1. **One join test** (`addtrack.rs`). Take the "existing joint" half of `meet_across` (`outside`, the room, the ramp, the targets) out into `Network::new_ends_meet(e, w, d, keys, parts)`: the ends each new track joins, or "no room", or "nothing across". `meet_across` calls it to lay the join. Keep today's room rule: one piece across needs no room test, more than one needs `min_ramp_len`.
2. **The walk ends only where it can join** (`station_stretch`). Wherever it would return or set `last_plain` at a joint, ask `new_ends_meet` on the uncut piece (`station_layout` already gives `d` and `keys` there).
   - "No room" is not an ending: go on to the last earlier one that has room, else `PassingHere`. `last_plain` past a crossover then means "has room", in place of "however near".
   - The price (`station_add_quote`) and the edit both start from `station_segment`, so both refuse with no test of their own.
   - `meet_across` returns `PassingHere` if a new end still finds no room, except for old saves (`free`) and the platform picture's `+` (`loose_new`), which stay as they are.
3. **Loose tracks don't count** (`compile.rs` `fed_by`). `own` becomes the station's tracks that are joined on at that end (`linked_ends` not empty). Four with two loose is 2 against 2: no passing tracks. A fifth, loose track beside four good ones changes nothing.
4. **Start where the outer tracks stop** (`addtrack.rs`, `passing.rs`). `fed_by` also gives the piece end it stopped at. Where the station is already wider than the line there and its outer tracks are loose, that side's walk starts at that node, with its reach counted from there and its layout read from the narrow piece beyond. An end already joined is skipped.
   - The walk can go on (plain joint, crossover): new track is laid from there. Its near end joins the loose track straight across, picked before the neighbour's partner.
   - It can't (a branch, a change of tracks): step 1 joins the loose track where it stands, passed to `meet_across` as a part whose `keys` are the loose tracks. This bends track at its own station, by the player's press (Track goal 1 allows it).
   - No tracks are added beside ones already there. `passing_platforms` adds a platform only to an outer track without one, and reads the inside neighbour as "beside".
5. **Grey button** (`app/src/ui/inspector/StationUpgrades.tsx`). A rail or tram station that isn't one-track and has `passingBarred` draws the passing button disabled, as the lit one is, with the name and `issues.passingHere`. `upgradeCellState` and the Crowding panel stay as they are.
6. **Docs.** `docs/track-rules.md` R82 and R97 (no new row), `docs/track-and-service.md` "Passing tracks". Grep the wiki for passing tracks and change a page only if it states the rule.

Lines, production: about 110 to come, 25 to go. Tests: about 90 to come, 25 to go.

## Rules, old and new

**R82** (Anita's word needed)
- Old: "A station already has passing tracks and cannot add more when at least one side continues and each continuing side, crossovers aside, feeds fewer tracks than the station has."
- New: "A station already has passing tracks and cannot add more when at least one side continues and each continuing side, crossovers aside, feeds fewer tracks than the station joins there." (29 words)
- Plain, old: a station has passing tracks if fewer tracks carry on past each end than it has itself.
- Plain, new: the same, but a track that stops loose isn't counted. If the outer tracks are loose, the button joins them.

**R97**
- Old: "Add a track lays along a station's platform to R74's reach, past crossovers, and joins the line at a branch, count, kind or way change, platform, slope or end."
- New: "Passing tracks run past crossovers to R74's reach or a branch, count, kind or way change, platform, slope or end, and join the line at both ends or are refused." (30 words)

## Goals

- **Track 4** (refusals): Anita said yes to the branch case on 12-24 (a-2026-12-24-6). Close stations: 12-17, "i think its fine to refuse when stations are close together". GOALS.md is hers; the line to offer: "passing tracks have no room to join the line, because a branch or another station is too close".
- **Track 1, 2:** no other station's track moves. **Track 8:** no new row. "or are refused" replaces a gap that was never in the rules.

## Changed expected results, for approval

| Test | Old | New |
|---|---|---|
| `wasm/offset_tests.rs` `t6571_passing_tracks_with_branch_keep_spacing_along_platform` (branch at 30 m, side platforms) | Laid, loose, state 1 | `assert_passing_refused`: price NaN, `PassingHere`, save unchanged |
| The singles drawn from the loose ends in the same helper | On the button's tracks | On tracks laid by `+` twice, so T-7631's shape stays covered |

Any other test that changes: stop and report. `upgradeEligibility.test.ts` stays as it is.

## Tests (keyed to R97, R82)

1. The refusal above. Also an island station: branch at 30 m is laid and joined (needs 25), at 20 m refused.
2. Crossover at 60 m, branch 10 m past its far end: laid, joined before the crossover.
3. `+` on both sides, then the button: state 0 before, 1 after, every outer end joined, 4 tracks and not 6, a platform on each, price equal to charge, old rails kept. Then Construct: state 2.
4. The same with a branch 30 m out: refused, save unchanged.
5. Loose tracks ending at a branch with room: joined where they stand, price 0.

Checks: `agent_cargo.py test --full`; `agent_cargo.py wasm` and `held-saves.mjs` (`station_passing_state` is read on load in `wasm/saves.rs`; compare with master's last result); one screenshot of the grey button.
One count, by a temporary test taken out after: on the two saves in `checks/player-saves.json`, stations the button takes on master and refuses now, and stations whose state goes from 2 to 0 (should include the 7), with what the button then does at each. The 7 aren't named in any note I found, so this is also how they are found.

## Risks

- **More refusals than expected.** The count shows it. Report the number, don't tune the rule.
- **Two loose tracks at opposite ends** (one each) still count as passing tracks, 3 against 2 at both. Rare, wrong today too, left.
- **A ring:** both walks can end on each other's new track. `new_ends_meet` sees only one side's pieces, so it may refuse where the two would meet. The existing ring tests must stay equal.
- **A constructed loose track joined where it stands** changes at once, not at Construct. If the edit can't do that on constructed track, stop and report.
- **Edit time:** the price is asked again after each edit while the panel is open. The added work is one layout and one room lookup per ending, no trial edit (T-3972 measured those at 45 ms a station and dropped them).

T-7434 (Add a track between two loops stays loose) is the same kind of fault. Step 4's "straight across first" is the piece it would reuse; it stays separate and needs her word.

## Production files

- trainworld/sim/src/track/addtrack.rs
- trainworld/sim/src/track/passing.rs
- trainworld/sim/src/track/compile.rs
- trainworld/app/src/ui/inspector/StationUpgrades.tsx
- trainworld/docs/track-rules.md
- trainworld/docs/track-and-service.md
