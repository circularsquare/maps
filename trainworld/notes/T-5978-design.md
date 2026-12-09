# T-5978 design round after two failed runs (2026-12-09, revised for her answers)

Read: the T-5978 plan, check, both reviews, spin diagnosis, run-2 brief, the tree's notes (reruns 1-19) and diff
(uncommitted, base 8d0fefa00, 20 behind master); Fable's review (artifacts/trainworld/review/t5978-design-fable-2026-12-09.md);
master 2945fe360 `Pass::new`/`Pass::stops` (cycle.rs:430-445, :580-594), `stand_at`, `autofill_in`, `settle_auto`
(runs.rs:46-64, :366-406, :592-632), `set_line_exact` (lines.rs:147-172), `served_both_ways` (lines.rs:1366-1376).

Her 12-09 answers: "in exact mode always stay fixed... if that's not possible, the line just breaks"; "in nonexact
mode whatever"; "they should unambiguously follow from our track model".

## 1. What the player sees as broken

Her 12-09 call: a station on a joint where the track count changes stays there with its platforms on one piece (its
home piece). That switch is T-5861; T-5978 is its groundwork on master: a platform dragged to another track at a
track-end station does nothing (`platpic.rs:276` reads the move as a removal); one function picks a home (`home_at`);
lines through homed stations route as through slot stations. T-5978 itself changes nothing a player sees. The fault
below is live on master at stations placed mid-track: a line can lose a turn offer or gain an extra reversal there.

## 2. Why two routes failed

- **Shared premise:** the six tests' routes are right for homed stations, so the router must change; the plan's slot
  tie-break never ran. Homing makes a station `by_track`, so `settle_auto` stores a platform on its Auto stops, and
  B5's hold (12-04: an Auto stop with a platform routes as if Pinned first) reaches stations it never covered.
- **Run 1** deleted the hold for every line, then scoped it to "the edited line" inside routines that can't tell whose
  edit it was. **Run 2** fixed only edits that lay crossovers and loosened `lay_input` for every caller. Both broke t5009.
- **The root (traced for `both_ends_turn` and `branch_stops_go_in_route_order`):** a pick is stored per stop as
  (arrival side, platform). On a new stop list `autofill` copies the first old stop at the same station; the hold
  enforces it, side included (`stand_at`, runs.rs:57-60), and a held cycle wins if it closes at all (cycle.rs:852).
  Where the station is now passed the other way, the side is stale. t4860 has another cause (section 5).

## 3. One rule, from the model

**The rule.** Precedence tier 1 is the player's act and tier 3 the cheapest automatic choice. A line's stops are one or
the other, by the line's mode:
- **Exact line: every stop is Pinned (R22), station, side and platform.** What the player set, or what the stop first
  ran at, is kept at any cost. A route that can't keep it leaves the line broken, never a silent move.
- **Non-exact line: every stop is Auto (tier 3).** Nothing is held. The cheapest cycle decides side and platform; the
  existing 0.05 s lean (`AUTO_MOVE_TIE_S`) keeps a tie where it was, so nothing flaps.

**Her three cases follow:** a reroute that passes a station the other way, a reversing or dead-end station, and an
open line turned into a loop are each "fixed, or broken" on an exact line and "cheapest" on a non-exact one. No case
needs its own rule, and the per-side key, the sets and the smaller/larger versions of the earlier draft all go.

**What it means for B5's hold: it disappears.** It was a third kind of stop, Auto but held as if Pinned, which the two
modes leave no room for. On non-exact lines only the lean remains, and the lean is already in the free pass. The stale
side stops mattering: a wrong copied side now costs 0.05 s, not a reversal.

**What exact mode lacks today:**
- **Direction is already pinned with the platform:** `set_line_exact` settles then pins every stop (lines.rs:155-167),
  and `stand_at` refuses another side. A pin that can't be honoured makes `route_cycle` fail, so `check_line` errs and
  `line_broken` is set (derive.rs:304): the line shows broken. That is her rule already.
- **Gap 1, blank pins.** Stops added to an exact line by a station click are Pinned with no side or platform
  (`served_both_ways`, lines.rs:1374; `stop_passed`, :284), and `settle_auto` never writes a Pinned stop (runs.rs:591).
  They float on every reroute. Fix: `settle_auto` fills a Pinned stop's blank side and platform once, from the route
  that first serves it, and never overwrites a set one. Check T-5416's one-way stops (Pinned, side set, platform
  blank: A4/RC4) still pass; on an exact line their platform also gets fixed, which her rule asks for.
- **Gap 2, the loop turn.** Turning an open line into a loop refills it from run 0's old stops only (runs.rs:399-406),
  so a return visit gets a fresh unpinned stop (runs.rs:395) even on an exact line. Fix: in that branch a visit with no
  unused run-0 stop takes the first unused run-1 stop at that station. On an exact line the turn then keeps the return
  platforms or isn't offered; on a non-exact line the copied pick only steers the lean.

**Conflicts with what is written:**
- **DECISIONS.md:71 (12-04, B5)** "existing Auto platform picks route hard-first with soft fallback rather than a 0.05 s
  tie-break": reversed for non-exact lines. A non-exact line rerouted after someone else's track edit can now move a
  stop to another platform for a gain over 0.05 s, which B5 was written to stop. Her "whatever" covers it, but her
  three questions were about the edited line's own reroutes, so the orchestrator should tell her this case in one line.
- **notes/T-5416.md section 1.5 "Auto stops stay put"** and `wasm/platforms.rs:450`'s comment: rewritten.
- **Precedence rule 2 "other lines' routes"**: still holds where it is enforced, in which lines `world/impact.rs`
  reroutes after an edit (and Bridged's 1 s bar). Rule 2 then means "not rerouted", not "rerouted with old platforms".
- **R23** ("an Auto stop may move ... when the track there changes") is too narrow: it moves whenever its line is
  rerouted. **R22** gains the blank-fill. No row says B5, so none is deleted.

**Touches:** `net/cycle.rs` (the `held`/`hard` arms of `route_cycle`, `route_one`, `search_one`, `Pass::new` go;
prefs stay), `runs.rs` `settle_auto` (fill blanks) and `autofill_in`'s loop branch (run-1 fallback). **Not:**
`Stand`, `stand_at`, `world/impact.rs`, `crossovers.rs:2160`, `lay_input` (its `mark_closed` guard now compares free with
free, which was run 2's mismatch), `without_plats`.

**Risk:** t5009 encodes "no crossover laid only to move platforms" (tier 3, fewest crossovers). Run 1 broke it by
clearing places (losing the lean too), not by dropping the hold. It is the hold task's first check.

## 4. The tests

- **Right as written, by intent:** `a_click_never_turns...`, `branch_stops...`, `one_way_passaround_via...`, `t4860...`,
  `t5009...`. Delete none. `both_ends_turn`'s `(7, 7)` pins tier numbers (internal); rewrite only if just the tier moves.
  `t5356_relaxing_bundle_track...` gets its premise (l's return on `ba_slot`) as its own assert first.
- Five of the six are non-exact lines, so with the hold gone homed and unhomed should differ by the lean only: they are
  the hold task's proof. t4860 is an exact line and stays with its own task. T-5875 rewrote `branch_stops...` and
  `turn_tests` on master, so every result is re-taken there.
- **Guard tests (hold task):** an exact line with a station-click stop keeps that stop's side and platform after a
  track edit makes another cheaper, and shows broken when an edit removes that platform's way in; an exact line turned
  into a loop keeps its return platforms. Each asserts first that a non-exact copy of the line does move.

## 5. Tree, split and tasks

- **T-5978 restart from master** (tree 20 behind, test edits on T-5875's old code). Carry a patch of: `platpic.rs` End
  move; `HomePick`/`home_pick`/`home_at` and the `net.rs` re-export; `home_stations` with its assert; the three platpic
  home shapes; `side_arriving_tracks` as a pure fold of `side_places`/`platform_ways`/`side_stops`, `stub` flag
  removed; the `loops.rs` End arm. Drop `turns.rs` and the stub arrivals in `paths.rs`/`exact_plat_exists`.
  Sonnet builder: apply, run the six homed with slot and with home stations, record slot, home and first failing
  assert per test in notes/T-5978.md, run `agent_cargo.py test --full` and `gates.mjs --change fix` (both on record),
  and stop. No fixes; homing calls land only in tests green homed. Also lands the DECISIONS entry and R47 row from the
  plan. About 50 min.
- **Hold task (new, P1, after T-5970 and T-5971, before T-5861):**
  - Title: Exact stops stay fixed and other stops follow the cheapest route
  - Context: From notes/T-5978-design.md, her 12-09 answers. B5's hold goes: non-exact stops route free with the 0.05 s
    lean. Exact stops added by a station click get their side and platform at first route, and a loop turn keeps an
    exact line's return pins. Rewrites DECISIONS 12-04 B5 and R23, extends R22. Neon, Opus review, about 70 min.
  - Goal: An exact line never changes a stop's platform or direction by itself, and breaks instead; a non-exact line
    always takes its cheapest route, and turns ends and adds stops without stale reversals
- **t4860 task (new, P1, before T-5861):**
  - Title: Exact stops accept a platform a train reaches by a stub turn
  - Context: From notes/T-5978-design.md. R27 stub turns let a train arrive on a passing loop's outward track;
    `settle_auto` stores that platform but `exact_plat_exists` (platgoal.rs) rejects it, so `set_line_exact` refuses
    (t4860 homed). The checker gets its own named question ("platforms reachable arriving from this side"), not a bool
    on the R17 helper. Changes exact picks at mid-track stations on master. Neon, about 45 min.
  - Goal: Exact mode accepts every platform the router itself stops a train at
- **Drafts for the hold task.** DECISIONS (Track): "2026-12-09 (Anita, T-5978 design): an exact line's stops keep the
  side and platform the player set or they first ran at, at any cost, and the line breaks if they can't; a non-exact
  line's stops go where its cheapest cycle stops, leaning 0.05 s to where they were. Supersedes 12-04's B5 hold."
  Rows: R22 becomes "A pinned stop keeps the station, track and side the player clicked, or that it first ran at, and
  is never redirected; ..." (rest as now); R23 becomes "An Auto stop goes where its line's cheapest cycle stops,
  leaning to the platform it has."
- **Cost:** restart 50 + hold 70 + t4860 45 = about 165 min over three landings. The hold task and t4860 each get the
  full suite and their own NYC figure diff (the hold one will move platforms on many lines).

## 6. For Anita

A line remembers which platform it uses at each station. Today that memory sits on each stop with the direction the
train came through, and when you turn a line into a loop or add a stop, the game copies it onto the new stop list by
guessing and then obeys the guess, even where the train now comes through the other way: an extra reversal, or a turn
not offered. This already happens at stations placed mid-track. Following your answers, it becomes one rule. On an
exact line every stop keeps the platform and direction you set, or that it first ran at; if a change makes that
impossible, the line shows as broken instead of quietly moving. On a non-exact line nothing is held: the line takes
its quickest route, and only stays put when there is no difference. One visible change: a non-exact line rerouted
after a track edit elsewhere may now move to a quicker platform at a station, which an older rule prevented. Three
landings, about 165 minutes together, all before the joint-station switch, which waits for two stop-click fixes
already in progress.

## 7. Order

T-5978 restart (no `platforms.rs`, `route_search.rs` or `lines.rs`; whichever of it and T-5970 lands second reruns
stop_edit_tests), T-5970, T-5971, the hold task (it changes where exact and non-exact stops go, which both decide; its
NYC diff should measure against their settled clicks), the t4860 task (any time before T-5861), T-5861.
