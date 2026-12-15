# T-6666 plan: a removal or direction change is never refused (R64 and E35 go)

Candidate 5 of artifacts/trainworld/scratch/orchestrator/track-rules-trim/proposals.md, her 12-15 "i think i've asked
for this before". Written against master fb25b7ccb. Paths are under `trainworld/sim/src/track/` unless they start with
`trainworld/`. Nothing here was run. This is a removal: no rule is added; the player can now do two things that were
refused, which is what the candidate says.

## Simplest model and invariant
- **Invariant (R33, as it already reads):** an edit applies first; a line it touched is routed again, or marked broken
  and not running when no cycle remains. No edit is refused because a line would stop running.
- Two places still break that invariant:
  1. **Crossover drop (R64).** `wasm/turns.rs` `drop_auto_crossover` commits, then if the line ran before and not
     after, takes the edit back and refuses with `Issue::TurnbackNeeded`.
  2. **Direction change (E35).** The sim already applies it and reports the line Broken (T-5417; see
     `wasm/oneway_tests.rs` `a_line_with_no_other_way_refuses_it_naming_the_line`, which in fact asserts success). The
     refusal lives only in the app: `app/src/game/oneWay.ts` `confirmWays` finds a kind-0 row ("no other way") and
     says `noWay` instead of asking.
- The fix deletes both checks. The direction change's question then lists the line that will stop running, in the
  removal question's own words, and goes through on "Run one way" like any other edit.
- Found on the way: `Issue::OneWayNoWay` is never built anywhere in the sim (search: only its definition, two match
  arms and the formatter). Its app readers are dead. It goes too, with its string.
- Nothing simpler: these are deletions; no other place refuses for "a line would stop".

## Track rules (her 12-15 picks)
- **Removed: R64** ("Removing a proposed crossover is refused when the line ran before and would no longer run after.").
- **Removed: E35** ("A direction change that would leave a line with no way to run is refused, naming the line; lines
  that would take another way are listed first, before you confirm.").
- Added 0, changed 0. Rows minus 2. R33 and R35 now cover both cases with no exception.
- Goal T8 still untrue after this plan; held by the other T8 tasks.

## Places that change
- **wasm/turns.rs `drop_auto_crossover`:** drop the `ran` read and the take-back-and-refuse branch; doc comment says
  only `NoSuchEdge` refuses. `droppable_crossovers` unchanged.
- **net.rs `Issue`:** delete `TurnbackNeeded` and `OneWayNoWay` (with their doc comments).
- **wasm/copy.rs `named`** (the match at :97-98), **world/history.rs `recheck_issues`** (:423), **wasm/rebuild.rs `culprits`**
  (the arm at :914), **wasm.rs `issue_kind`** (:610): drop the two variants.
- **wasm/oneway.rs:** doc comments of `set_edge_oneway`, `set_tracks_way`, `delete_tracks` stop saying "refused
  (`OneWayNoWay`)"; they say the line shows broken. No code change there.
- **app/src/workers/protocolEdits.ts** (comments only): `oneWay`'s doc drops `refused with "OneWayNoWay:<line>"` and
  says a line with no other way shows broken; `trackWays` and `deleteTracks` ("refused as "oneWay" is") say their lines
  are moved, or shown broken, as `oneWay`'s are.
- **Test comments naming `OneWayNoWay`** (comments only, the variant is gone): exact_tests.rs (the doc and step
  comments of the test at :2210-2252) and trackflip_tests.rs:1168 say the line shows broken (or `Broken`, as their
  assertions already expect since T-5417).
- **app/src/game/oneWay.ts `confirmWays`:** no `stuck` refusal. A kind-0 row gets the text
  `t("remove.lineEffect", { effect: "stop", line, count: 0, stations: "" })`, passed as `game/remove.ts` `lineEffects`
  passes it. The file's header comment and the `confirmWays` doc say a line with no other way is listed as stopping.
  The `noWay` import goes.
- **app/src/game/issues.ts:** delete `noWay`, the `OneWayNoWay:` branch, and the `TurnbackNeeded` entry.
- **app/src/game/rebuild.ts:** drop `"OneWayNoWay:"` from `REFUSALS`.
- **i18n:** `node trainworld/checks/l10n.mjs drop issues.oneWayNoWay issues.turnbackNeeded` (docs/localization.md).
- **Docs:** track-rules.md deletes R64 and E35. docs/track-and-service.md (One-way paragraph, "The edit is refused
  (`OneWayNoWay`)...") says the line is listed as stopping and shows broken. docs/ui-building.md: the one-track removal
  sentence (":985", "or it is refused naming the line", already untrue since T-5417) and "Removing proposed
  crossovers" (":1363", "refused, with a notice, ...") say the line shows broken. wiki/tracks.md, the one-track
  removal sentence (:13, "or the removal is refused naming the line"): "A line that needs the removed track takes
  another way, or stops running until you fix it." wiki/tracks.md "Setting a way":
  "Lines that ran the other way take another way through their stops. A line with no other way stops running until you
  fix it."
- `app/src/wasm/track/sim.d.ts` is regenerated by the WASM build, not edited.

## Readers, from a search
| Thing | Reader (file:line) | Owner |
|---|---|---|
| `drop_auto_crossover` | def wasm/turns.rs:832; app/src/workers/clockEdits.ts:488; turns_tests.rs:621, :639, :664, :689, :707, :713, :745 | turns.rs |
| `TurnbackNeeded` | net.rs:971; wasm/turns.rs:861; wasm/copy.rs:98; world/history.rs:423; app/src/game/issues.ts:88; i18n `issues.turnbackNeeded` (16 messages, 15 sources, context.json:1257); turns_tests.rs:725, :750 | net.rs |
| `OneWayNoWay` | net.rs:975 (never constructed); wasm/copy.rs:97; wasm/rebuild.rs:914; wasm.rs:610; app game/issues.ts:127-128, :192; game/rebuild.ts:66; game/oneWay.ts:8, :64; i18n `issues.oneWayNoWay`; comments: wasm/oneway.rs:55, :109; app/src/workers/protocolEdits.ts:137 (and :141, :146 by reference); exact_tests.rs:2210, :2216, :2252; trackflip_tests.rs:1168; addtrack_tests.rs:283 (says "not OneWayNoWay": may stay or lose the parenthesis) | net.rs |
| kind 0 "no other way" rows | wasm/oneway.rs:250 `effect_rows`; read only by app/src/game/oneWay.ts:63 | oneway.rs |
| `remove.lineEffect` (reused) | app/src/game/remove.ts:158; new reader oneWay.ts | i18n |
| docs | track-rules.md:184 (R64), :198 (E35); track-and-service.md:417; ui-building.md:985, :1363; wiki/tracks.md:13, :21 | docs |

No standing check under checks/ or tools/ names either refusal (searched).

## Deletes
- R64 and E35 rows.
- The take-back-and-refuse branch in `drop_auto_crossover`.
- The `stuck` refusal in `confirmWays`.
- `Issue::TurnbackNeeded`, `Issue::OneWayNoWay`, `noWay`, and strings `issues.turnbackNeeded`, `issues.oneWayNoWay`.
- Test `t6127_dropping_the_last_way_to_turn_back_is_refused` (replaced, below).

## What the player will see
1. Turn a track one way that a line needs. The question lists the line: "Line 4 will stop running until you fix its
   route." (the removal question's line, reused), beside any lines that take another way.
2. Choose Run one way. The change goes through and the line shows broken until you fix it. Undo puts it back.
3. In Edit stops, removing a proposed crossover the line needs to turn back now goes through at once; the line shows
   broken (no turn back) until you fix it. Today both are refused with a notice.

Strings: no new text. Reused: "{line} will stop running until you fix its route." Gone: "{line} has no other way
between its stations." and "The line needs this crossover to turn back." Changelog: one item (area track): "Setting a
track one way, or removing a proposed crossover, is no longer refused when a line needs it; the line shows broken
until you fix it." Wiki text is not reviewed.

## Not asked for
- **A question before a crossover drop that breaks the line?** The candidate's steps say the crossover drop "behaves
  the same way" as the one-way change, which asks first. Today a crossover drop never asks (it is on the line being
  edited, and one undo brings it back). This plan adds no question. Should the drop ask first when the line would stop
  running? I'd leave it without: the line turns broken right under the pointer.
- **R34 is already untrue in one word.** It says an edit lists the lines it affects "without asking for confirmation",
  but removals with affected lines and direction changes do ask (game/remove.ts `confirmRemove`, oneWay.ts). A fix
  would be: "An edit lists the lines it affects; a removal or direction change that changes a line asks first." That
  is a wording change, so it waits for her; this plan leaves R34 as it is.

## Edit time and derived state
- Edit time ok: a crossover drop loses two `line_running` reads and a possible take-back; the direction change's dry
  run is unchanged.
- Derived state: none.

## Production files
- trainworld/sim/src/track/wasm/turns.rs#drop_auto_crossover
- trainworld/sim/src/track/net.rs#Issue
- trainworld/sim/src/track/wasm/copy.rs#named
- trainworld/sim/src/track/world/history.rs#recheck_issues
- trainworld/sim/src/track/wasm/rebuild.rs#culprits
- trainworld/sim/src/track/wasm.rs#issue_kind
- trainworld/sim/src/track/wasm/oneway.rs#set_edge_oneway#set_tracks_way#delete_tracks
- trainworld/sim/src/track/wasm/turns_tests.rs#t6127_dropping_the_last_way_to_turn_back_is_refused
- trainworld/sim/src/track/wasm/oneway_tests.rs#a_line_with_no_other_way_refuses_it_naming_the_line
- trainworld/sim/src/track/wasm/trackflip_tests.rs#t4038_no_other_way_is_refused_naming_the_line
- trainworld/app/src/game/oneWay.ts#confirmWays
- trainworld/app/src/game/issues.ts#TEXT#noWay#describeIssue
- trainworld/app/src/game/rebuild.ts#REFUSALS
- trainworld/app/src/workers/protocolEdits.ts (comments only)
- trainworld/sim/src/track/wasm/exact_tests.rs, trainworld/sim/src/track/wasm/trackflip_tests.rs (comments only)
- trainworld/app/src/i18n/ (through `l10n.mjs drop`)
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/docs/ui-building.md, trainworld/wiki/tracks.md

## Tests
- **turns_tests.rs:** `t6127_dropping_the_last_way_to_turn_back_is_refused` becomes
  `t6666_dropping_the_last_way_to_turn_back_breaks_the_line`, same `straight(2, 1600, W 300, E 1300)` scene: drop the
  eastmost droppable crossover each round until a drop leaves the line not running; that drop returns 0, the line is
  broken, its spot is in `line_xo_drops`, and one undo leaves it running with the crossover back. It must break within
  the same 30 rounds. It picks and drops by the `[edge, x, y]` triples of `droppable_crossovers(l)` (eastmost by x),
  as the app does, not by calling `crossover_spot`: T-6667 makes the spot a point a tenth along the crossover and
  `crossover_spot` test-only, and reading the spot from `droppable_crossovers` keeps this test right whichever lands
  first ("its spot" is that triple's x, y in both orders).
- **oneway_tests.rs / trackflip_tests.rs:** rename the two misnamed tests to say "breaks" instead of "refuses"; their
  assertions already expect success.
- No app unit test exists for `confirmWays`; budget row "App logic": typecheck plus one game run.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`
- `node trainworld/checks/i18n.mjs --no-scan`
- One game run with `node trainworld/checks/play.mjs` on the worker's own Vite: a fresh game, two stations joined by
  one single track, a line between them, then set that track one way against the line. Show the question's row and
  the broken line after confirming. If it doesn't reproduce in 2 runs, stop and report the shape needed.
- `node trainworld/checks/gates.mjs --change delete`
- All allowed for Gemini and Claude (`tools/worker_allowlist.py`).

## Builder and estimate
- Gemini Neon. About **45 min**: two small deletions, a dead enum variant with six readers, one app branch, a string
  drop, one test rewritten, four doc paragraphs, a WASM build and one game run. Similar: T-6474 (one-way confirm rows,
  +53/-65, launch to landing about 3 h with review) and T-6127 (which added R64, +288/-79).
- Overlap: t6570 edits turns_tests.rs (other tests), t6544 edits turns.rs (`runs_join`, `line_turns`): rebase only.
  T-6667 edits `drop_auto_crossover` too (`let spot = ...` becomes `drop_spot`, and its doc's "plane midpoint"); this
  plan owns only the `ran` read, the take-back branch and the doc's `TurnbackNeeded` clause. Land one, rebase the other.
- Also done here: `OneWayNoWay`, one of the three refusals in T-6614; the orchestrator narrows T-6614 to
  CrossoverInUse and ExactStopInUse at landing.
  Several trees edit docs/track-rules.md: row deletions, rebase.

VERDICT: simplest
edit time ok
derived state: none
visible: as asked, except the open question whether a crossover drop that breaks the line should ask first (not built)
limits: R64 and E35 removed; they held up "a running line never stops because of a crossover drop or a way change".
R33 and R35 replace it: the line shows broken, named in the question (direction change) or on the map (drop). The
held-up layout was a line's only turnback crossover, or the only track it can run against
