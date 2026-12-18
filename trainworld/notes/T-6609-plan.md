# T-6609 plan: track rules about 30% shorter, and checked complete at every landing

**Call made mid-build, 12-18 11:13 (orchestrator, to t6609):** From the orchestrator: the plan is 3 days old, and docs/track-rules.md has changed since (today: E19, R10, D1, D2, E25 rows edited by T-6955, T-6945, T-6934). Re-check the plan's row list against master's file before you cut, keep every rule's meaning, and list in your report any row whose meaning you think changes (that goes to Anita before landing).

**Call made mid-build, 12-18 11:51 (orchestrator, to t6609):** The landing's rebase onto master stopped on a conflict in trainworld/docs/track-rules.md (your tree is mid-rebase). Today's landings edited rows you shortened: T-6945 (R10's Check: two t6945 tests, validate/check_anchor in Code), T-6934 (D1 Code gains turn_room, E25 Check gains t6934_unrouted_new_line_no_turnback_room_refuses_no_room, E25 wording), T-6955 (E19), T-6978 (R102's test). Resolve by keeping your shortened prose and folds while carrying over every Code and Check entry and wording change master added; change no rule's meaning. Then node trainworld/checks/agent-tree.mjs continue t6609, run node trainworld/checks/track-rules.mjs and gates.mjs --change docs, and report the new word and row counts with Fate: done.

Read-only plan, 12-15, on master 493d60a24, with T-6519's tree (rewords R3, adds R91) read by `git diff`. Paths are under
`trainworld/` unless they start with `sim/src/track/` (written as bare names, as the rules page does). Nothing was run
except word counts.

## Simplest model and invariant
- **Invariant: each track behaviour a player can see or reason about is stated once on docs/track-rules.md, and the
  page's text changes only in a landing whose close check found nothing the old text or the changed code states missing.**
- **Store once.** Each rule sits in one row; the prose keeps only what no row says (the precedence list, which
  CLAUDE.md:231 quotes, and what "set" means); a row names the 1-3 functions that decide it and at most 2 tests that show it.
- **Checked where every landing already passes.** `agent-tree.mjs finish` runs `tools/close_check.py` per `--task`, by a
  model other than the builder in every routine case (Neon on Opus and Astra builds, Opus on Neon builds after their
  "Code written" review), and it already refuses on `further away: <goal>`. GOALS.md T8 is in its goal list today, but
  nothing tells the reviewer how to judge it. One extra question, asked only when the diff touches the page or rule
  code, makes it concrete.
- **Completeness by induction:** one full walk of the code against the shortened page now; after that each landing
  checks only its own diff, which is cheap (the reviewer already reads the diff; the page adds about 5k tokens).
- **Why nothing simpler works:**
  - A written rule ("review the rules after a change") fails silently when skipped (CLAUDE.md "A new rule pays its way").
  - A review stamp (a hash of the page) is a second copy of the page's state that every edit must repair, and can be faked.
  - A mechanical coverage check (every `net.rs` `Issue` variant named by a row) adds about 90 names, roughly 300 words,
    against T8, and covers only refusals.
  - Waiting for the rework to do it all: about 75% of the words sit in rows the rework never touches.
- **The measure** is whitespace-separated tokens of the whole file, as `wc -w` gave the 5,412 of 12-15 (table pipes
  count, 672 of them). The table stays a table, so the figure stays comparable; moving words to another file or
  dropping the pipes would change the figure without simplifying anything, which T8 exists to prevent.

## Three landings
1. **New task G, "The close check asks whether the track rules still say everything"** {L:checks} {goal:T8}. Astra
   (tooling, docs/orchestrator.md settings). About 25 min. Touches only checks/ and tools/; lands any time, first.
2. **T-6609, "Track rules 30% shorter: the rows no open work is changing"** {after:G}. Claude Opus. About 85 min
   launch to land. Lands before, between or after T-6519 and the rework, because it leaves their rows alone (below).
3. **T-6334, rewritten as "Track rules: the rows the rework changed, folded"** {goal:T8} {after:T-6580}. Folds the
   placement section once A-E have made it one rule (E16 and E29 go, R8/R59/R85/R86 merge, as T-6334 already says).
   About 40 min, Opus. The orchestrator rewrites T-6334 (title, Context, Goal with the 3,800 target, `{goal:T8}`)
   before T-6609's finish, so `--rest T-6334` holds the rest of T8; T-6609 then lands with `--rest T-6334`.

**Held rows (T-6609 leaves these lines byte for byte, plus the line directly above and below each, since git
conflicts on touching lines):** the whole "Track placement, offsets and spread" section (T-6519 R3/R91; rework A R4,
R59; B R3, R8, R86; C R8; E E16; T-6334 R85; T-6573 R87, R90; T-6583 R90; T-6557 R8; open trees t6522, t6534, t6570 on
R89/R90; t6476 R6, R66), R13 and R57 (t6476), E29 (A, T-6583, T-6476), R37 (t6201), E35 (t6474). With neighbours that is
35 lines, 1,353 words; 4,059 words are free. The orchestrator refreshes this list in the launch brief from open trees'
`git diff <merge-base> -- trainworld/docs/track-rules.md`.

## Changes, task G
- **checks/track-rules.mjs:** new `wordCount(text)` (whitespace tokens, the 12-15 measure) and `codeFiles(rows, root)`
  (the files the Code column resolves to, through `resolveFile`); `rowIssues` refuses a duplicate id (the trap at
  docs/orchestrator/traps.md:20); the CLI gains `--words` and `--files`, both honouring `--file`.
  - With `--file`, the root is the `trainworld` folder holding that page (its `docs/` parent), never the script's own
    `TW`, so a tree's page resolves against the tree, new files included.
  - `--files` prints `trainworld/<path>` with forward slashes, the form `git diff --name-only` gives, so close_check
    compares strings; a missing page prints nothing and exits 0.
- **checks/gates.mjs `trackRulesGate`:** its summary reads "track rules ok (N words)".
- **tools/close_check.py:** new `rules_question(tree, master_root, touched)`. When the landing's diff (plus untracked
  files) touches `trainworld/docs/track-rules.md`, a non-test file under `sim/src/track/`, or a file `--files` lists,
  `write_brief` adds: the page's word count on master and in the tree; "List each behaviour the diff's code adds or
  changes, and each statement a removed or reworded line made, that the tree's page no longer states (what gets built,
  refused, moved, routed or drawn). For each, write `further away: <the track rules goal's id> <behaviour, file#fn>`."
  The node script is called by its path beside close_check (`HERE/../checks`) with `--file <tree>/trainworld/docs/
  track-rules.md`, so the tests' fake tree works. A page missing in the tree or on master (the fixture has none) means
  no counts and no Code-file trigger; a diff touching the page itself still asks the question.
- **DECISIONS.md:** one 12-15 Track line: completeness is the close check's question; the 12-05 line's "10% hysteresis
  review trigger" was never built and its clause goes.
- **Tests** (fixtures: `row` and the tmp root in track-rules.test.mjs; `CloseCheck.setUp` and `answering` in
  tools/test_close_check.py):
  - `wordCount` counts table pipes as words, as `wc -w` does; the real page's count equals its whitespace tokens.
  - Two rows with one id fail `rowIssues`.
  - `codeFiles` lists each resolved file once, `app/` names under `app/src`, as `trainworld/...` with forward slashes,
    resolved against the root of the `--file` page (a tmp root with its own `docs/track-rules.md`).
  - A diff touching a `docs/track-rules.md` the test writes into the fake tree puts the rules question and both counts
    in the brief; the fixture's `trainworld/a.py` diff does not, and a tree with no page doesn't fail.
  - gates.test.mjs still passes with the new summary text.

## Changes, T-6609 (docs only)
- **docs/track-rules.md, free lines only:**
  - Prose: keep the 4-line precedence list word for word. "What the player set stays" keeps the set/Auto definition
    and the three prices no row holds (changing ends, the 1.5 s lean, the 0.05 s tie); its D1, R73, R77 and D4
    restatements go. Part A's "Quickest slot" paragraph repeats D4 and R77 and goes. Glossary: only terms rows use.
    Part B's intro and Part C shrink; Part C states the close check's question and the Folded line.
  - Rows: plainer wording; a fold only where the merged row still passes the checker (one sentence, at most 30 words,
    one condition) and means the same. Candidates to judge against the code: R62+R76, R78+R79+R81, R12+R31,
    R14+R15, R10+R84, E7+E27 (R33 and R34 are held as E35's neighbours).
  - A row that names a folded id is changed to the surviving id (E26 names R76), and so are the two outside lines
    citing R62/R76 (docs/track-and-service.md:407, :1913); other outside citations stay findable through the Folded line.
  - Code cells: the deciding functions only; Check cells: at most 2 tests, the rule's own task's test first.
  - A fold or drop that would change meaning (a rule the code no longer does, or one it contradicts) is not applied: it goes in the report as `Ask Anita:`, as T-6334's Context requires.
- **Ids:** a surviving row keeps its id; ids are never reused. Part C gets one line, `Folded: R76>R62, ...`, which also
  places the six ids code cites with no row today (R20, R23, R30, E1, E3, E12: balloon_tests.rs:503, runs_tests.rs:848,
  invariants.rs:364, crossover_tests.rs:2094, mend_tests.rs:427, oneleg_tests.rs:214) where notes or `git log -S` show
  they went. No code comment is edited.
- **notes/T-6609.md:** every master id -> kept / folded into X / dropped (file#fn showing why); every prose paragraph -> where
  its rule now sits; word counts master -> tree; the walk's findings and answers.
- **The walk (orchestrator, at the worker's "Doc written" stop; Neon, `gemini_audit.py`, three runs in parallel):**
  each gets master's page, the tree's page, notes/T-6609.md and a section group with the files its Code column names:
  (1) placement plus branches; (2) stations plus line routing; (3) turnbacks, edits under lines and drawing. Brief: walk
  each player act these files implement (lay, add, delete, reshape, place, lengthen, set direction, add or remove a stop
  or waypoint, Construct, load) to what it builds, refuses, moves, routes or draws; list each behaviour the new page
  doesn't state, with file#fn, and each wrong map line; skip internals no player sees or reasons about. Out:
  `artifacts/trainworld/review/T-6609-walk-<n>.md`. Findings in held rows go to T-6334 in notes/T-6609.md; the rest
  the worker answers with a row change or the row that already states it.

## Readers, from a search
- **Page format** (owner `checks/track-rules.mjs` `parseDoc`): gates.mjs:13, :118-128; track-rules.test.mjs:7, :10-14;
  track-rules.mjs:73-76, :82.
- **Close check brief and refusal** (owner `close_check.py` `write_brief`): check :253; `answer_of` :196-209 refuses
  `further away:`; goals listed :149-170 (`goals.read_goals`, GOALS.md:12 is T8); test_close_check.py:79-110.
- **Rule ids** (owner: the page; surviving ids unchanged, folded ones in the Folded line). Fold candidates' readers:
  R12 oneway.rs:293, :506, lines.rs:1270, snapshot.rs:648, conns_tests.rs:1105, offset_tests.rs:2561; R14 reroute.rs:152,
  drag_tests.rs:304; R15 reroute.rs:152; R32 reroute.rs:152, remap.rs:2, crossover_tests.rs:2094, oneleg_tests.rs:1025;
  R33 crossover_tests.rs:2094, impact_tests.rs:872; E7 capacity.rs:690, :694, capacity/tests.rs:288,
  docs/track-and-service.md:1319; R28 docs/track-and-service.md:1842; R76 docs/track-and-service.md:407 and row E26
  (track-rules.md:199); R62 docs/track-and-service.md:1913. R31, R78, R79, R81, R10, R84 and E27 have no citation
  outside the page.
- **The precedence list:** CLAUDE.md:231, world/impact.rs:83. **Other docs citing ids:** docs/track-and-service.md:76,
  :92, :432, :457, :1727, :1812, :1842; docs/ui-map.md:137, :219; docs/ui-building.md:822; DECISIONS.md:40, :84.
- **Rows open work edits:** listed under "Held rows".

## Deletes
No code symbol or file goes, so there is nothing for `gates.mjs --deletes` to check; run gates without it (T-6608).
- docs/orchestrator/traps.md:20 (run the rules check by hand; it misses duplicate ids): gates.mjs runs it, and G checks duplicates.
- The 12-05 DECISIONS.md clause "non-blocking 10% hysteresis review trigger" (never built).
- On the page: Part A's "Quickest slot" paragraph, the restated prices, unused glossary terms, folded rows.

## What the player will see
Nothing. The rules page is for agents; no game code changes, no player text, no changelog item.

## Not asked for
- Decided (orchestrator, 12-15): past about 3,800 words it stays the close check's judgement, no hard cap; the
  150-250 words cut by naming fewer functions and tests count toward the 30%, and the report shows the split
  (rule and prose words cut, Code and Check words cut).
- Idea: count only the rule sentences and prose as T8's measure (3,563 of today's 5,412), since only those move when
  the track system gets simpler or more complex; the Code and Check columns move with refactors.
- Idea: a check that refuses a code comment citing an id that is neither a row nor folded (six exist today). It would
  scan sim/src/track only, since "R2" means Cloudflare R2 elsewhere.

## Edit time and derived state
- **Edit time ok.** No game code. The close check adds two `node` runs of a few ms and about 5k tokens of reading.
- **Derived state: none.** The count is worked out on read; folded ids are stored only in the Folded line; the held
  list lives only in the launch brief.
- **Gaps, named:** an orchestrator's own commit to the page and `--no-close-check` skip the question; a Neon-built
  change with no "Code written" review would be close-checked by Neon too (`reviewers_for` knows the builder only after one).

## Production files
- **G:** `checks/track-rules.mjs#wordCount#codeFiles#rowIssues`, `checks/track-rules.test.mjs`,
  `checks/gates.mjs#trackRulesGate`, `tools/close_check.py#rules_question#write_brief#check`,
  `tools/test_close_check.py`, `docs/orchestrator/traps.md`, `DECISIONS.md`.
- **T-6609:** `docs/track-rules.md#*`, `docs/track-and-service.md` (only lines citing a folded id), `notes/T-6609.md`.

## Done command and stop rules
- **G:** `node --test trainworld/checks/track-rules.test.mjs trainworld/checks/gates.test.mjs`;
  `venv/Scripts/python.exe -m unittest trainworld/tools/test_close_check.py`; `node trainworld/checks/track-rules.mjs
  --words` prints 5,412 while the page is unchanged since 12-15 (the `wc -w` figure; `wc` is Git Bash's, not
  PowerShell's, so the test's whitespace count stands in for it); `node trainworld/checks/gates.mjs --change tooling`.
- **T-6609:** `node trainworld/checks/track-rules.mjs` ok, its `--words` below master's figure from the same run;
  `node --test trainworld/checks/track-rules.test.mjs` (the real page has 0 problems); `git diff master --
  trainworld/docs/track-rules.md` touches no held line; every master id is in notes/T-6609.md; every walk finding
  answered; `node trainworld/checks/gates.mjs --change docs`; the close check, now asking the rules question, says done.
  It lands at what it reaches (expected about 4,300) with `--rest T-6334`; T-6334 takes it to about 3,800.
- **Budget:** no game runs, no benchmarks, no Rust tests (no code).

## Estimate
- **Similar work** (launches.jsonl to landings.jsonl): T-6087 tooling +97 lines, 11 min; T-5851 close_check.py +206
  lines, 20 min; T-5521 wrote the rules table, 18 min.
- **G:** about 60 lines plus tests: **about 25 min**.
- **T-6609:** about 50 min writing and mapping 112 ids, 20 min for the walk (orchestrator, parallel), 15 min answering
  findings: **about 85 min**.
- **T-6334 rewritten:** **about 40 min**, after T-6580.
- **Builders:** G Astra (tooling). T-6609 Claude Opus: the page is a spec, and an Opus writer gets Neon as walker and
  close checker with no tool change; Neon also suits reading tens of thousands of lines of code.

VERDICT: simplest
