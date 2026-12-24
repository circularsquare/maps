# T-7460 plan: drawn lines get the crossover they need at a bare track end

**Mid-build calls, 12-24 (orchestrator 15, to t7460); where the text below says otherwise, these hold:**
1. On load, only a line's last try may lay a new crossover at a track end partway, as on master before (`lay_input`: `load_repair` and not `LastTry`). This replaces "The first repair can now use track ends too" and "loading" in the rule. Reason: with it, the player save w995skpk-r3 loaded with 13 lines clearly slower.
2. A shift-click's search offers no new crossovers where a train reverses partway off its stops (`Candidates::not_partway`, set in `price_slots`), so shift-clicks behave as on master.

**Settled by the orchestrator (12-23):**
- Built as planned: one deletion. Starts once T-7503's second part and T-7487 are on master.
- Survey: `node trainworld/tools/old-save-survey.mjs` (how: notes/T-7491.md) on the eight saves T-7503 used (S13, S16, S17, S23, S35, C15, C19, C20) plus S10 and C16, after against today's master. Report each line whose route or crossovers change; a line that stops is a reason to stop. No .py scripts of another tree.
- Held saves on master today: 10 saves, 382 running lines, 0 failures, New York e21ba9813480f0b1. An accepted route change is pinned with its reason.
- The S1, N, S2 clicks are shown by the t7496 test alone; no game run for it. One game run on New York: draw a double past the last stop, turn partway at its end, one picture.

By reading only: nothing was built or run. "Expected" means from the code, and minutes are estimates. Paths are under `trainworld/sim/src/track/` unless given in full. Line numbers are master's.

## Context

Anita, 12-23: "if we need to add an auto crossover for the line to run, yeah of course we should add an auto crossover. if we don't need it / it doesnt save much time then we shouldn't."

- A train may already reverse at a bare track end partway along its route (R27). The search allows the turn, but one filter withholds the crossover unless an old save is on its last try at loading.
- So a drawn line stays stopped where a converted one runs.
- Past the *last* stop, a track end already gets its crossover (t6390). Only partway reversals are affected.

## The rule

**A crossover may be laid wherever a train may turn, under D1: the line has no round trip without it, or it saves more than 20 s.** A track end is one of those places, whether drawing, editing or loading.

| Exception | What a player loses without it |
|---|---|
| Lane changes partway (no reversal) still stop once the line has a round trip | Lines would gain crossovers that the detour offer asks about today |
| A load's last try keeps a crossover only if it saves 5% (T-7526, in tree t7503) | Not needed here; it stays as T-7526 decided |

No new switch, state, pass or text.

## What changes

1. **`net/cycle.rs` `search`**
   - :1217: delete `with_turn`, and pass `with` to `next` at :1223. `turn_at` just above already decides whether a train may turn there, and `next` offers crossovers only where it may.
   - :1234: match `MidPieces::Anywhere` only.
2. **`net/propose.rs`**: delete `MidPieces::AndBareEnds` and `Candidates::and_bare_ends`. `MidPieces` then only says where lane changes may go.
3. **`wasm/turns.rs` `propose_cands`**: delete the `LastTry => and_bare_ends()` arm, so it falls to the default. Drop "at bare track ends too (T-7460…)" from the comment.
4. **`MidRun::LastTry`: the brief hoped to delete it, but it has to stay.** Tree t7503 now also uses it for the 5% bar and the extra lane changes (`lay_input`, `must_save` and `more`). Only its bare-end meaning goes. If t7503 lands without those, delete `LastTry` and use `UntilClosed` in `mend.rs`:82.
5. **`wasm/mend.rs`**: the comment at :65-66 loses "bare track ends too".

**Rejected:** keeping the filter but opening it until the line closes. That leaves the special case, and denies D1's 20 s at track ends.

The detour offer, price preview, planner and platform edits use the same search, so they follow without edits.

**Nearest place first.** The search ranks by round trip time as today. A far track end costs its extra running time, so it wins only when nothing nearer closes the line or it is over 20 s quicker.

## What the player sees: t7496's scene (S1, N, S2)

Two double-track branches, right-hand running. The figures are from `notes/T-7503.md`, measured with track ends allowed until the line closes. This plan also allows them afterwards, so measure again.

| Click | Today | After |
|---|---|---|
| S1 | One-way, nothing laid, 6,458 m out | Same |
| N | Refused while S2 is served both ways | Taken. Two blueprint crossovers appear, near x = 3,654 and x = 5,980 (the east track end, about 1.2 km past E). The one at x = 3,065 goes |
| S2 | One-way, but N needs clicking again | Clean split, 4,539 m. Both new crossovers go |

- **At the end:** nothing should be left. `sketch_cleanup_turnbacks` drops unused automatic blueprint crossovers in the same edit.
- **One undo:** each click is one edit, so undoing N removes both crossovers and restores the one at 3,065 (R102). The tests below check both.
- **Leaving Edit stops after click 2** builds and charges for the two crossovers, like any automatic crossover in use. Built ones don't go at click 3.
- **S1, S2, N** laid nothing new. The other four orders and left-hand running are unmeasured.
- **Automatic crossovers off:** a line that would have been stopped now shows the existing "needs crossovers" offer. If the stub is too short, the existing "No room for crossovers" message can name it.

## Do running lines change?

**Not from an edit elsewhere.** R32 is the rule: an untouched line keeps its stored route. Relaying only covers lines that no longer join or that rest on unbuilt track.

A running line can gain a track-end crossover in two cases:
- **The player edits that line,** and the crossover saves over 20 s. This is D1, as at stops today.
- **A 0.4 save converts,** when a repair reroutes the line. Only its last try may use track ends, as before (mid-build call 1). Saves from the current version run no repair.

How many converted lines this moves is **not known**. The survey below must list them.

**Trams:** the same search and rule, with their own curve limits.

**One-way track:**
- Single track gets nothing, since a crossover needs two tracks.
- A double with opposite directions is the normal case.
- A double with both tracks the same way gets nothing, as no track leads back.
- No track's direction changes.

**Circle lines:** still no turn on the stretches touching the first stop.

**On the edge:** where built track ends and blueprint track continues, the crossover search may look onto the blueprint part. Run ends already do this, so I would leave it.

## Tests

| Test | Old result | New result |
|---|---|---|
| `turns_tests.rs` `t7460_a_bare_track_end_partway_gets_its_crossover` | Drawn: stopped, 0 crossovers. Loaded: runs, 1 | Drawn: runs, 1. Loaded: unchanged |
| `plats_tests.rs` `t5199_…`, one-way cases (both `exact` values) | Line stopped, C on the clicked side | Line runs, C on the clicked side, one crossover past C. Undo removes it. The rest is unchanged |
| `gap_tests.rs` `t7199_other_track_of_a_double_names_the_hop` | Stopped, reason 6, W to E | **Same result, new setup:** end the track about 40 m past each platform, too short for a crossover. Otherwise the line now runs and the message goes untested |
| `perdir_tests.rs` `t7496_shift_clicks_split_two_double_branches` | Clean after three clicks only when S2 comes before N; otherwise N is clicked again | S1, N, S2 is clean after three. Click N again only in orders still not clean, and list those |

The notes say only "t7199"; I took it to be the one above. Confirm by running it first.

**Add to existing tests:**
- **t7460:** remove the drawn crossover; it isn't laid there again (R63), and undo restores it. Also drop "A drawn line stays stopped" from its comment.
- **t7496:** S1, N, S2 ends with the same crossovers as S1, S2, N. Undoing the middle click once restores the earlier crossovers and route.

An earlier wide build failed only three of about 1,338 tests, but it didn't offer track ends to lines that already close.

## Rules and docs

- **D1** (`docs/track-rules.md`) already says this. Shorten it to: "The game lays new crossovers only where the line has no round trip without them, or one saves more than 20 s." R27, R63 and R80 are unchanged.
- **`docs/track-and-service.md`:459:** delete "or at a bare track end where it reverses partway".
- **`DECISIONS.md`:48:** delete "bare track ends included" and "Drawing searches as before."
- **T-7460 in `TASKS.md`:** its goal says the test cases keep their results. The brief replaces that.
- **Changelog** (track, `--fix`): "Lines that reverse at a track end partway get the crossover they need."
- **In-game text:** none added or changed.

## Checks

1. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
2. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
3. `node trainworld/checks/held-saves.mjs --landing`, on master first.
4. The old-save survey, with T-7503's scripts, on S10, C15, C16, C19, C20, S13, S23, S29 and S35. List every running line that gains a crossover or changes length. S10 L11 L12, C16 L27 and T-7530's five lines must still run.
5. `node trainworld/checks/edit-work.mjs <tree>`: one count against master. Searches that fail may cover more ground.
6. One game run of S1, N, S2 with a screenshot after each click, then one undo.
7. `node trainworld/checks/gates.mjs --change fix`

**Stop and report if:**
- a test outside the table changes its expected result;
- a line that ran now stops;
- a running line changes route without a track-end crossover that saves over 20 s (5% on a last try);
- anything is left behind after S1, N, S2 or after the undo;
- the edit count is clearly above master's.

If the survey shows many running lines moving, don't add an exception. Bring the list back.

## Landings and minutes

**One landing, about 60 to 120 minutes of one agent,** mostly the suite and survey. Similar tasks took 47 to 136 minutes.

- **After T-7503's tree,** which carries T-7530 and part of T-7526 and edits `propose_cands`.
- **After T-7487.** It shares `wasm/turns.rs` but none of these functions.
- **After T-7447,** which edits `net/cycle.rs` and is ahead in the landing queue. This change only removes lines from that file, which is near its 2,000-line limit.

**Goals:** helps S1 (0.4 lines still run after converting). None gets further away. No question for Anita.

## Production files
- trainworld/sim/src/track/net/cycle.rs#search
- trainworld/sim/src/track/net/propose.rs#MidPieces#Candidates
- trainworld/sim/src/track/wasm/turns.rs#MidRun#propose_cands
- trainworld/sim/src/track/wasm/mend.rs#mend_old_cycles (comment only, unless `LastTry` goes)

Tests: `trainworld/sim/src/track/wasm/turns_tests.rs`, `trainworld/sim/src/track/wasm/gap_tests.rs`, `trainworld/sim/src/track/wasm/plats_tests.rs` and `trainworld/sim/src/track/wasm/perdir_tests.rs`.
Docs: `trainworld/docs/track-rules.md`, `trainworld/docs/track-and-service.md`, `trainworld/DECISIONS.md`.

VERDICT: PASS - simplest: delete the filter that withholds crossovers at track ends, so D1 applies wherever a train may turn
