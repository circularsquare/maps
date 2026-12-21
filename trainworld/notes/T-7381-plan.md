# T-7381 plan: 0.4 saves saved again in a beta keep their split singles' directions

**Call made mid-build, 12-21 16:41 (orchestrator, to t7381):** Review passed (C:\Users\anita\projects\maps\artifacts\trainworld\review\t7381-T-7381-code-written-20261221163354242854-opus.md). Finish the tests, notes and changelog.

**Call made mid-build, 12-21 17:01 (orchestrator, to t7381):** The watch saw t7350b_singapore_split_lines_run fail three runs in a row. The first two were the test's own key, fine. The third looks different: one single at about (11336454,301934)-(11336520,301921) is 0 in the converted beta save and 1 in the 0.4 one, with one piece on each side, so no key clash explains it. Before any further run, find out by reading what writes that value on each path (the 0.4 load and the beta save's level-41-and-up load) and what 0 means there: both ways allowed, never set, or a two-way single that 0.4 only used one way. Write that in notes/T-7381.md. Then one run that prints every mismatch as a table (place, 0.4 value, beta value, piece count, running lines over it) instead of stopping at the first. If the beta save itself holds 0 there (the information is gone from the file) and no line runs the wrong way or stops, the test should compare only what the file still holds: say so with the count and ask me before changing what it compares. If the load loses it, that is a fault in this task's code: fix it at the load. Ask with question.py if neither fits.

**Call made mid-build, 12-21 18:06 (orchestrator, answering t7381's question 1):** Option 1, approved as a plan change: join_vote_04 reads the joined track's stored direction with slot_ways(q). It gives the same answer as (!left) == right_hand on every 0.4 save, and where a player made a double's track two-way it keeps their choice, as the 0.5.0.5 beta did. Write that one sentence as the rule in notes/T-7381.md, and cover it with the Helsinki day-121 case (L7 runs) as an assertion in a test you already have, not a new test. Say in your report how many of the 40 held saves you ran and their result, and what happened to Sao Paulo day 925 line L16 (13 m off its old way). Question: "Close check flagged join_vote_04 reading slot_ways as outside the approved plan. In held-save trainsworld-helsinki-day-121.save (level 93), double tracks e4, e17, e1052, e332, e344, e342, e433 have a player-set two-way track (ways=[3,1] from T-4038). The 0.5.0.5 beta read slot_ways on the joined track and kept singles e16..e18 and e333..e335 two-way so L7 ran. Hardcoding (!left) == right_hand forces them one-way and stops Helsinki day-121 L7. Options: (1) keep join_vote_04 reading slot_ways(q) (identical to (!left)==right_hand on all 0.4 saves, matches 0.5.0.5 beta on T-4038 two-way doubles, f"

**Call made mid-build, 12-21 18:42 (orchestrator, to t7381):** The landing's checks all passed; only the close check stopped it, over one small thing I had asked for: an assertion that line L7 runs in the Helsinki day-121 save. Your case 5 checks the track directions only. Add it to the ignored save test t7350b_singapore_split_lines_run (load C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6473/fetched/trainsworld-helsinki-day-121.save the way that test loads Singapore, and assert L7 is running), run that one ignored test, then gates. No other change and no other test runs. The tree was rebased onto a newer master meanwhile: check git log first. Report in a few lines with Fate: done.

**For Anita: nothing.** No track rule is added or reworded, no goal is made less true, and nothing visible is unasked for.

Written 12-21 against master 7f5fa346d and T-7360 as its Opus review changes it (`artifacts/trainworld/review/t7360-opus-review-1335.md`,
all three plan changes accepted). The Neon check and the three points from the Helium reads are folded in below. Paths are under `trainworld/sim/src/track/` unless noted. "Measured" means my read-only scripts in
`artifacts/trainworld/scratch/t7381/`, run on the archived 0.5.0.5 WASM and master's WASM. T-7360's reworked code was not there to run.

## What a re-saved save still holds

**The old side joins are still in it, byte for byte.** Until T-7286 (71bc34da9) every build wrote a single's left or right join into the
piece's join bits (`save/encode.rs`, codes 1 and 2). Master already reads them back at every level into `old_side_joins`
(`save/decode.rs#read_body`). Only T-7360's level limit (19 to 41) keeps them from being used.

Measured on the Singapore save: 71 side-joined ends in the 0.4 file, 71 in the file the beta wrote at level 105.

| Signal in a save at level 42 to 105 | How sure | Singapore lines it covers |
|---|---|---|
| Side join on a single with no direction set, put through the rule its build ran | Exact: it is the input that build worked the direction out from | 11 of 11 |
| `way = 0` on the single | Says only "not set by the player". A player's own two-way is stored as 3 and is never touched | none alone |
| The line's stored path | Supports it, can't replace it: no saved path in Singapore runs against a restored direction. It says nothing about track no line uses | not used |
| Stops a run skips | A guess: a player's one-way stop looks the same | not used |
| Stored pairs at the split | No use: 51 of 57 such ends are paired with both tracks of the double | none |
| Conversion marks | None exists for a split. Game-laid crossovers are marked, and that mark is used below | none |

**No track a player wants two-way is narrowed.** The beta ran and drew these singles one way. A single laid two-way has the value 3, or no
side join, or a rule result of two-way, and all three are left alone.

**Measured proof.** I wrote the directions the rule gives (190 pieces) into the beta's bytes and opened them on master:

- As the beta wrote them: L87, L102, L103, L154, L169, L193 and L201 stop; L89, L92, L194 and L195 lose stops.
- With the directions stored: all 203 lines run with the beta's length and stop counts, the 11 included.
- **The run must be today's run, which carries on past a marked branch.** Counting only 0.4's shorter runs (157 pieces) brings back 7 of the 11;
  L193 stays stopped and L89, L194 and L195 still lose stops, because their stations stand on the middle part of a leg with a bypass.

**A second harm on master, not in the task:** with those singles two-way, `lay_old_loops` widens 41 pieces and adds 61 in this save, free
and permanent once saved. With the directions stored it changes none.

**Earlier betas have the same shape.** T-7286 is the first commit without the codes, and it is in no release. 0.5.0.2 (level 93), 0.5.0.4 (level 100)
and 0.5.0.5 (level 105) also have the same direction rule (`group_ways`, removed 12-21 by T-7219). Held saves from levels 44 to 93 carry
the codes: Helsinki 8 to 19 singles, Sao Paulo 30, Shanghai 19, boblovespi 21.

**What can't be repaired:** a save written by a master build since 12-21 01:05. Its codes are gone. Only our own machines have those.

## The model

**Invariant: a single that still carries an old side join opens with the direction the build that saved it ran it in, stored once on the track,
whatever level the save or blueprint clip is.**

One function serves 0.4 saves, beta saves and old clips. It is `ways.rs#store_04_split_ways` (T-7360), called right after the first derive: for a save in
`world/load.rs#reload_with`, before the line repairs and `lay_old_loops`, and for a pasted clip in `wasm/copy.rs#paste`. T-7381 removes its upper level
limit and moves the lower one inside it. It adds no second rule.

Nothing simpler works: raising the limit is the whole change, except for one thing the beta adds, below. Repairing the lines instead would
need a guess at the stops, and would leave the free loops.

### Same directions as the same save opened straight from 0.4

The function sees the same side joins, so spurs, sidings, bypasses and merged legs (T-3956) get T-7360's answers. By position, the 157 pieces
on side-joined runs match the 0.4 file's 162 exactly; the count differs because the beta merged 8 pieces into 3. Two things could differ:

- **Crossovers the game laid after 0.4.** T-7360 leaves a leg automatic when a two-way crossover meets it. The 0.4 file has no such crossover, but
  the beta may have laid one between two split legs (T-7112's Berlin shape). So the test looks past pieces in `auto_turnbacks`, which the decoder fills
  from the save's automatic mark and which is still full at this step. Singapore has 397 of these and none changes a result, so this needs its own test.
- **The known gap: automatic crossovers built before 12-13.** 0.5.0 and 0.5.0.1 saved the mark only while the crossover was blueprint (T-6340 fixed it, in
  0.5.0.2), and no later save gets it back. The file holds nothing exact that tells these from a crossover the player drew, so they count as drawn: the
  leg stays automatic, opens two-way as on master now, and a line that needs it one way stays stopped. That is also how every beta up to 0.5.0.4 ran such a leg.
  Measured: no direction hangs on an unmarked crossover in any of the 25 held saves and fixtures I checked.
- **Passing loops laid by the beta.** They go only on two-way track, so a leg that ends at one was already two-way in the 0.4 file.

### T-7350's part stays separate

T-7350 lays station loops with straight track. It shares no input with this, and it leaves converted saves alone on purpose. So there are two
conversions, not three: directions (T-7360 and T-7381, one function) and station loops (T-7350).

## What changes

1. **`net.rs`, `net/store.rs`, `save/decode.rs#decode_read_at`:** one new bool beside the other `_old` ones, true when the level is `OLD_STATION_WAYS` (18) or
   lower (suggested name `station_ways_old`), false for a new network. A bool, not a stored level: a level of 0 outside a load would read as "41 or lower".
2. **`ways.rs#store_04_split_ways`:** does nothing when that bool is set, so every caller gets the lower limit. At 18 and below `pin_station_runs` sets those
   runs two-way, as they ran then. It looks past `auto_turnbacks` in the two-way crossover test. Its name and comment stop saying 0.4 only
   (suggested name `store_old_side_ways`).
3. **`world/load.rs#reload_with`:** the call no longer asks for `legacy_04`. The bool needs no clearing: `old_side_joins` is emptied at the end of the load
   repairs, and without it the function returns at once.
   **`wasm/copy.rs#paste`:** the same call after the clip's first derive, before its joins are settled, and a derive of what it touched if it stored anything.
   Clips copied in 0.4 or a beta hold the same codes. The direction then goes in with the piece.
4. **`docs/track-and-service.md`**, "Single track meeting double track": T-7360's "0.4 saves at levels 19 to 41" becomes "saves whose singles still
   carry a left or right join".

**T-7360's stored pairs (Part B) and their links:** unchanged. They act only where a node has no stored pairs, below level 73. With directions now
stored at 42 to 72 they can reach Helsinki's end loop (node 315). If L10 changes in Helsinki day-5 or day-77, limit Part B to `legacy_04`, as T-7360's plan
already allows, and then clear `legacy_04` after `settle_net`, which runs Part B, not before it. Don't pin it.

**`legacy_04` stays as T-7360 lands it** (levels 19 to 41, false outside a load). T-7350 is its next reader and its plan needs no change.

## Readers, from a search

| Thing | Owner | Readers |
|---|---|---|
| `old_side_joins` | `net.rs:1497` | written `save/decode.rs:298, 499, 558`; read `net/conns.rs:352`, and T-7360's `old_side_away`; cleared `wasm/saves.rs:345`, `wasm/copy.rs:183` |
| `legacy_04` (T-7360's tree) | `net.rs` | set `save/decode.rs`; read and cleared `world/load.rs#reload_with`; the read goes here, T-7350 adds its own |
| `store_04_split_ways` (T-7360's tree) | `ways.rs` | `world/load.rs#reload_with`; this task adds `wasm/copy.rs#paste` |
| `auto_turnbacks` on the network | `net.rs:1214` | written `save/decode.rs:627`, `wasm/mend.rs:261`; read `save/encode.rs:42, 53`; taken `wasm/saves.rs:372` |
| `OLD_STATION_WAYS` | `save.rs:511` | `wasm/saves.rs:275`, T-7360's flag, and the new bool |

## Deletes

- The upper level limit.
- Nothing else is replaced. New saves never hold the codes, so the conversion can't run twice.

## What the player will see

A 0.4 save that was opened and saved in any 0.5 beta opens with its split singles one way, as the beta showed them, and its lines run with the same
stops. No station gets a surprise second track. A blueprint clip copied in 0.4 or a beta pastes its split singles one way too.

A line the beta already showed as stopped can stay stopped: on master Shanghai L19 and L20 run only because the singles became two-way, and they go
back to stopped, as in the beta and in the held-save reference. New York day-1 (1) L1, stopped in the beta, runs.

Converted saves keep their pinched drawing at a split, as T-7350 decided. The arrows then count as set. "Use automatic way" on such a single gives
two-way arrows, since its end stays paired with both tracks; a save opened straight from 0.4 doesn't have that after T-7360.

## Not asked for

None.

## Edit time, derived state, rules, goals

- Edit time: load, the same single pass T-7360 adds, and a paste of an old clip, over the clip's pieces only. A clip with no old joins returns at once.
- Derived state: none. The direction is stored on the track.
- Track rules: 0 rows added, 0 removed. Serves R55 and R68. Goals: none less true; helps Track 1 (no free loops).

## Production files

- `trainworld/sim/src/track/ways.rs#store_04_split_ways`
- `trainworld/sim/src/track/world/load.rs#reload_with`
- `trainworld/sim/src/track/save/decode.rs#decode_read_at`
- `trainworld/sim/src/track/net.rs#Network`
- `trainworld/sim/src/track/net/store.rs#new`
- `trainworld/sim/src/track/wasm/copy.rs#paste`
- `trainworld/sim/src/track/wasm/conns_tests.rs#t7360_04_split_singles_keep_direction_and_spacing#t7286_old_side_joins_convert_to_link_on_load` (and the new tests)
- `trainworld/sim/src/track/wasm/mend_tests.rs#t7350b_singapore_split_lines_run`
- `trainworld/docs/track-and-service.md`

No changelog item: the fault is only on master (fixes unreleased T-7286).

## Tests

- **Singapore** (ignored, real save), second half: load `artifacts/trainworld/scratch/t7381/sg-beta105.net` at level 105 (raw network bytes the 0.5.0.5
  WASM wrote). All 203 lines run; the 11 have the stops and lengths of the 0.4 load; every single's direction matches the 0.4 load by position; no piece is widened.
- **Synthetic**, T-7360's shapes (plain split, spur, siding with a bare end, bypass) with their side codes loaded at level 105: same directions as at level 41.
  A leg with a game-laid crossover comes out one way; the same crossover without the automatic mark leaves it automatic. A single set two-way (3) stays 3.
  At level 18 nothing is stored.
- **Clip** (new, in `conns_tests.rs`), the plain split with its side codes, pasted at level 105: both singles go in one way and opposite.
- **T-7360's level 42 control load** asserts nothing is stored one level above 41. That was the old limit: it now expects the same directions as level 41.
- **`t7286_old_side_joins_convert_to_link_on_load`, part 1** loads side codes at the current level and expects two-way singles. It now expects them one way along the
  joined track; its pairs and its line stay as asserted. **These two are the only expected results this plan allows changing.**
- `t7253_sao_paulo_line2_reaches_its_middle_stop` passes unedited: measured, all 44 pieces stored there match the beta, and E1741 and E1744 stay two-way.

## Done command

    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7350b_singapore_split_lines_run -- --ignored --nocapture
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
    node trainworld/checks/held-saves.mjs --new trainworld/app/src/wasm/track
    node trainworld/checks/gates.mjs --change fix

- Stop rule: a held line that runs in the reference and changes or stops, where T-7360's own full run doesn't show it, is reported and not pinned.
- After landing, the orchestrator adds the beta-saved Singapore file to the held saves, and T-7363's repeat of the 25 public saves should run after this, not after T-7360.

## Order, estimate and builder

After T-7360, which owns the function. Before or after T-7350: they share only the test file
`mend_tests.rs`. Before 0.5.1. Until then, nobody should save a
beta save over itself on a master build.

About 70 minutes, 15 of them the full held-saves run. Gemini Neon, or the T-7360 worker resumed.

VERDICT: simplest
