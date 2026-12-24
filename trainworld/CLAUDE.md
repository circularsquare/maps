# trainworld — notes for agents

You are the owner and long-term maintainer of this codebase, and its design is up to you. Leave the design slightly simpler
and more capable than you found it, fix the fault rather than the place where it surfaced, and keep it simple enough for the next agent
to change. Prioritize clean, durable code that will hold up over rushing—invariant fixes and sound design beat target
dates, even when Anita is nudging for speed (her 12-03). The calls under "What waits for her word" stay Anita's.

Read this, then in `SPEC.md` the top and sections 1 and 2 (the game's two names, what **open** means, the
priorities, the core performance idea), the first lines of section 11 (what a save holds), and the sections your
task touches. Grep `TASKS.md` for your task id rather than reading it. Everything else on demand: for how a
mechanic works, the wiki first (`wiki/index.md`, then `wiki/read/<page>.md`, which has the figures filled in and
ends with the doc section and code that own the rule), then the docs. Where code lives: `docs/code-map.md`. The
orchestrator also reads `docs/orchestrator.md`. Where rules came from: `notes/rule-history.md`.

## Talking to Anita

- **Reports go to the orchestrator**, 10-30 lines, a hard cap of about 4,000 characters (her 12-12; over 40 lines or 6,000 characters is refused), a question for Anita on its own line starting `Ask Anita:` (each stays in its context for the session): what changed and
  where, check results, strings, anything for Anita marked as hers. Detail goes in notes/. She doesn't read code:
  quote the value or list, or name the place on 8800.
- **Asks and summaries to Anita assume zero prior context** (her 12-06): write in plain English so each item stands on its own — no section numbers (`§3`), code attributes (`#[ignore]`), or raw folder globs (`pipeline/test_*.py`) without explaining in plain words what they are and why they matter.
- **Estimates to her in real minutes of one agent**, read from the minutes of similar finished agents
  (`tools/agent_tokens.py stats`, notes/agent-tokens.jsonl); never "agent-days". Claude's guesses run
  pessimistic (Gemini's do not — budget realistically for rebases, WASM queues, and continuations): don't call something impossible by a time. No deadlines unless she gives one, and never a time for a release unless she asks; aim for the next release.
- **A time saving as a percent** of the whole wait it belongs to, seconds after ("about 10% off an edit's wait, 11 of
  105 s"); seconds alone don't say much (her 11-23).

## What waits for her word

- **Releases**: publishing the game, the website push, every server deploy (never overnight).
- **Open questions**: anything the spec marks **open**, and a player's ask before it is built (a request alone is no
  reason to change the game).

## Decided, then acknowledged

Everything else you decide (docs/orchestrator.md "Decide, as long as it's not extremely hard to reverse"), record in
DECISIONS.md if someone might revisit it, and tell her after. Two kinds also get an ack, filed like an ask
(`asks.py add --title "ack: ..."`) and listed with her open asks; the work doesn't wait for it:

- **A complicating factor added to demand.**
- **A big design**: a plan whose "What the player will see" adds a control, panel or tool, or changes a rule a player
  reasons about (fares and costs, capacity, how lines route, what track can be laid).

## Player text

- **Voice**: her global CLAUDE.md "User-facing text", the wiki included. "Trips" for what people want to take
  (demand); "rides" and "riders" only for what happens on the player's system. "Manually", never "by hand". "Disembark", never "get off".
  "Segment" for a stretch of track, never "run". "One-way track", never "one direction track" (her 12-15). "Reverse" for a train or tram changing direction partway (her
  11-24: normal train terminology). "Turn back" for a train or tram changing direction at the end of a line (her 12-06); "v0.4 turning" for a turnback with no crossover, the 0.4 way ("no crossover fits, so trains use v0.4 turning", her 12-12); American "around", never "round". Units, rates and durations: `docs/text-style.md`.
- **Speed and waiting**, game text and changelog alike, one phrase per wait: a game or city "loads"; the map catching
  up to an edit "shows up" ("deleting a station shows up faster"); the numbers updating after a change are
  "calculating trips" ("trips are calculated 10x faster"), never "settle", "demand" or "rides"; memory "uses N MB
  less memory".
- **Reload and quit prompts save first** where saving makes sense, and say so: "Save and reload", "Save and quit" (her 11-28), so players don't have to save themselves.
- Watch for an object or colour as the subject ("grey fills") and dropped words ("from street zooms"). A gesture with
  no visible control gets its instruction in a tag ("Click to close the loop").
- **Review**: list every in-game string you add or change, old -> new, exactly as shown. Landing doesn't wait; she
  answers "text acknowledged" or names lines. Propose wording; never ask her to write it. Not reviewed: the wiki,
  zone/region/realm names, docs, commit messages, and text copied word for word from her message or from a string
  already in the game (still listed, marked as reused). Changelog items are not asked about at landing: she reviews
  them on the board. A publish still waits for her OK on new player text (the `publish` skill).
- **Changelog**: a change a player would notice (a new control, a changed number, a fixed bug they'd have met) gets
  one raw tracking item before you report (`tools/changelog.py add`, flags in its help); when in doubt, none. List it with your strings.
  - Plain factual sentences; style and folding happen in the Neon batch pass (`docs/changelog-style.md`).
  - No "uses less memory" item in a release whose overall memory goes up against the last publish (perf_bench); from
    a player's side that isn't right (her 11-24).
  - Area: the closest one (schematic is the map and schematic, community is accounts and sharing); a fix takes its area plus `--fix`; `bug` only when no area fits.
  - Use `--note` to record provenance (`fixes unreleased T-####`, `supersedes c###`) so the Neon pass can fold iterative churn and hide unreleased WIP regression fixes cleanly.
  - No item for internals, tools and docs; a change too minor or fiddly to describe for a player; a change that is
    only a tooltip, an alert's wording or diagnostic text (that text is the whole change, and players can read it).

## Files

| File | Holds | Who edits |
|---|---|---|
| `SPEC.md` | What the game is and how it works, **as of now**, in summary | agents, rewritten in place |
| `docs/` | The spec in detail, one file per area (indexes: `interface.md`, `demand.md`); `adding-a-country.md`, `world-run.md`, `data-register.md`, `code-map.md`, `code-tour.md` (the parts and how data moves) | agents |
| `wiki/` | Pages for a curious player; how to edit: `wiki/RULES.md` | agents |
| `TASKS.md` | Open work, by priority | agents |
| `LINES.md` | Anita's lines: the conceptual units tasks group into, by area | agents |
| `DECISIONS.md`, `ARCHIVE.md` | Choices worth revisiting, by area; finished tasks, newest first. Older archive: `ARCHIVE-to-2026-10-19.md` | agents |
| `notes/` | `T-###.md` task notes, `handoff.md` (orchestrator: what is true now), `asks.json` (orchestrator, only through `tools/asks.py`) | agents |
| `checks/` | Standing checks, `smoke.mjs` first | agents |
| `research/` | Background reports with sources | agents |
| `TODO.md` | Anita's own list | Anita only; agents never edit it |
| `docs/demand-plain.md` | Demand in plain words, for Anita | whoever changes a demand rule it mentions |

## Doc rules

- **The spec says what is true now.** Rewrite the affected text; never leave a section a later one contradicts. A small UI tweak changes a doc only if a
  rule changed. A rule a wiki page states changes that page too.
- **Touch only the section your change touches.** Read sections, not whole files.
- **Docs hold current rules**: the rule and its deciding numbers. Measurements and how a figure was reached go in
  notes/; don't write down what the code says better.
- **Comments** only for a why the code doesn't show (a non-obvious choice, a unit, an invariant); never what the code
  does, never history.
- **ARCHIVE.md is grepped, never read whole** (`ARCHIVE-to-2026-10-19.md` too).
- **DECISIONS.md** holds the reasons for lasting choices; what qualifies, and where the rule and its working-out go
  instead, is at its top.
- **Tasks**: written to her and very short; leave out what you're unsure of. Examples: notes/T-3394.md.
  - Priorities (her 12-12): P1 goes in the next release, P2 soon, P3 normal (wanted, not soon), P4 someday (set by her on the board).
    Someday tasks are P4 and don't count as open. What is up next or being worked on is the board's Up next and
    running list, not a priority.
  - **Goals** are hers, in `GOALS.md` (id: section initial and number, as T5). A task that serves one carries its tag
    (`tasks.py add --serves T5`). Tasks close freely; a goal is marked achieved only by her answered ask
    (`asks.py answer <id> --yes T5`), and `tasks.py check` lists open goals no open task serves. A plan that would make a goal less
    true goes to her at planning, quoting the goal (her 12-17: she has to be made aware). Landing it needs her yes as a rule (her 12-17: "in general u
    should ask me"); without asking only when it clearly helps other goals a lot, its fix task is filed and planned soon, and
    that fix looks doable. Either way the gap is never written into the rules or docs as a rule (they keep the goal's rule
    and name the gap), and a task to close it is filed (her 12-17: "we shouldn't add them as rules ... and we should file
    tasks to fix them"); the close check refuses it until an answered ask is passed (her 12-16: "my manual approval
    can allow landing a task even if it makes one goal worse"). For a Performance goal only a measured, step-sized
    slowdown (about 2x) in something at least about 10% of players hit counts; benchmarks and the perf ledger track the
    rest, since measurements are noisy (her 12-14).
  - Use only the ids your brief gives you. A new task joins an existing line or adds one. A worker gives its line, title, context and goal in its report; the orchestrator files it with `tasks.py add` (flags in its help; it checks format, limits and ids).
  - Before proposing a follow-up, judge whether it is worth doing: what a player would see, or what breaks, without it (her 12-10). If you aren't sure, say so, and the orchestrator files it as an ack for her instead of a task.
  - The orchestrator runs `tasks.py start <ids> --agent <name>` only for a task picked up beyond the brief's (launch marks that one), `done <id> --outcome "..."` when done, and `check` at the end of a round.
  - Longer detail goes in `notes/T-###.md` (linked in Other). Keep her words where short; cut quotes to the part that asks.
  - Rewrite a task's fields, never append to the head line. When the main work is done but the task stays open, its title,
    Context and Goal become the part that's left (the worker writes them in its report; the orchestrator lands with `finish --left`).
  - A left task restates its Goal as what the rest would still give a player (seconds off a wait, a fix they would see). The orchestrator judges at landing, with a second opinion when unsure, whether that is worth doing; if not, the task is closed (her 11-30).
- **Done** means it runs, the spec matches, any decision is recorded, the switches, probes and one-off scripts the
  task added are gone (or named in the report with why they stay; a replaced tool goes with its allowlist and doc
  lines), and the task is archived. Then grep TASKS.md for
  the id, close a parent whose last stage this was, and name any other open task your work also did. New work found
  on the way is a new task.
- **A new rule pays its way** (her 12-07): fix a mistake that happened twice at the highest level that works: architecture first (one owner for each piece of state, one supported way), then a type, lint or check whose error names the fix, then a test, and a written rule last, only for judgement calls, since nothing fails when an agent skips one. Drop a rule once its mistake can't happen. Say in your report what you folded or removed.
- **Shared files**: re-read right before editing, small edits, never rewrite TASKS, DECISIONS or ARCHIVE wholesale.
 - **notes/** is the agents': move, merge, delete. Check outputs and screenshots go in `../artifacts/trainworld/`. A
  notes link that doesn't resolve is in `notes/archive/<band>/`.
- **Data register**: a task that uses, finds or rules out a source updates that country's cell in
  `docs/data-register.md`.

## Working as an agent

- **Before starting**, `git status` and the "taking" marks; leave other agents' files alone. You may change a file
  or function your launch didn't list when a cleaner way needs it; gates.mjs lists those and asks for one line on
  why in your report (her 12-10).
- **A failing test** (her 12-14, replacing 12-10's): fix your own code and keep going. Changing a test's setup so it lays
  track the way the game does is fine too. Stop and ask only before you change a test's expected result, loosen or skip a
  check, or change a rule, that the plan does not already approve (a Neon, Astra or Claude worker asks it with question.py and waits; a builder stops and reports), with the test, what it expected and
  got, and your read of which is right. List each changed expected result, old and new, in the report (her 12-21).
  A run that stopped on your own typo or setup before it reached the code being tested may be repeated once. That is one
  extra run per check, named in the report with what the slip was; any further run counts against the limit. A check that
  fails the same way on master isn't yours: give master's result in the report and go on (her 12-21).
- **Your own Vite** (your brief gives the port), restarted after app edits. 8800 is Anita's; no long sweeps against it.
- **Git worktrees** only through `checks/agent-tree.mjs`: `git worktree remove --force` or deleting a tree folder deletes the shared
  `app/node_modules` and `data` for everyone. A rebase stopped on a conflict: decide the text, then `agent-tree.mjs continue <name>` (it stages resolved files).
- **Git stash** is shared across all worktrees: stash with a unique name (`git stash push -m <name>`), apply by its SHA (`git stash apply <sha>`), and drop it by name (never a bare `git stash pop`).
- **Playing the game**: probe with `node trainworld/checks/play.mjs` (how-to at its top). A standing check makes the
  same calls through `checks/lib/play.mjs`, which uses the real toolbar, pointer and panels. Build fixtures by the
  player's path where it matters; a new read goes in `checks/lib/reads.mjs`.
- **The saves to judge on** (speed, memory, edits, trip figures) are two players' saves, a typical one and a big one, named in `checks/player-saves.json`. `?new=1` never writes a slot.
- **Before you report**, run the landing's source gates: `node trainworld/checks/gates.mjs --change <fix|feature|delete|refactor|docs|tooling>` (your brief names the kind when known).
- **Typecheck** with `npm run check --prefix trainworld/app` (from your tree root). No full builds; landing is the orchestrator's commit.
- **Rust**: keep the crate compiling between edits. After a sim/ change, `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  (`--demand` runs both suites); build your tree's WASM with `agent_cargo.py wasm` only when app/ typecheck or game checks need it (never `npm run wasm`).
  Add a function to the WASM interface in Rust before any app code calls it.
- **CPU**: claim by hand (`python cores.py claim`) for the pipeline and scripts that launch their own browser; Playwright checks and `agent_cargo.py` claim for themselves. A page's demand workers take about a core each: cap them to your claim.
- **Data runs, packs, joins, AWS**: read the rules at the top of `docs/world-run.md` first.
- **Shell**: nothing may open a window on her screen (her 11-25; gates.mjs checks the flags).
- **One copy per rule**: don't repeat the same choice in several places. A list, format or table used in more than one place sits behind one source of truth
  (a table the typecheck checks, a shared helper, `--json` output); a hand-synced second copy is a slip. Where copies already exist and your task adds
  to them, name them in your report; the code health review files the fold.
- **Advisor** (when your session has one): don't call the advisor unless your brief says so; only for a big design decision nobody has made (her 11-23). Not when
  stuck, not to confirm a cause, not for routine steps, wording, small UI, or a choice already going to Anita. Say in
  your report whether you called it and what changed.
- **A refused command**: don't work around it (another spelling, a helper script). Stop and say which command and why you need it; the orchestrator allows it or suggests another way, then resumes you. The orchestrator follows docs/orchestrator.md "A routine step is refused or fails".
- **Stop at a safe boundary** if the work outgrows one context: finish the current step or back out of it, start nothing new, file the rest, hand back.
- **Read before you run** (her 11-24: agents "get a lot more mileage by thinking about actual code than by trying to
  test"): start from the code. Follow the player's action to what they see, list what can go wrong and which of it a
  player could hit, and fix the fault, not the place where it surfaced, and find every place with the same fault. Before coding, state the general rule/invariant
  that should hold; if your fix would grow an if/else chain by one more branch, or add a second boolean that must stay in sync with the first,
  stop and unify the underlying rule instead (her 12-03). A design or plan (a design round, a stage list, a split) first names the simplest model that would make the problem disappear, usually storing a thing once instead of deriving it and repairing it after edits, with its cost in landings; a plan that repairs derived state says why storing it was worse (her 12-07: "simplicity is very necessary"). The report leads with that reasoning and invariant. A test confirms a specific claim and never hunts for new failures (no trying 20 shapes to see what breaks); a generated property test is allowed only as the invariant-fix step, written after the fix, checking the stated invariant.
- **No `--help` to learn a script** (her 12-11: "stop using '--help' that generally doesn't exist"; a pipeline script without it ran its default and made a freeze): read its top or `main()` instead.
- **Waiting**: no `sleep` or polling loops of your own: `node trainworld/checks/wait.mjs` for a log or build, `play.mjs do 'wait.final()'` for the game. Never end your turn while
  something you need is running (a watch on a background process doesn't hold the turn open). Work that needs no
  result from you may run in the background, with at most one light check every 4-5 minutes. Final checks
  write a log: wait on it and read its result before you report. A run that can take over a minute writes a progress line to
  its log at least once a minute: what it is on, how many of how many, time so far. A check or script you write does the same:
  `checks/lib/progress.mjs` in Node, `tools/progress.py` in Python; forward a child's progress with `runChild` or `run_child`.
- **Testing and measuring budget** (her 11-24, one table; your brief names your row and nothing adds to it):

  | Kind of change | In your tree |
  |---|---|
  | UI, text, CSS | typecheck + 1 screenshot (about 5 min); no benchmarks |
  | App logic | typecheck + 1 game run showing the fix; no benchmarks |
  | Edit speed | the above + 1 count of the edits' work, `node trainworld/checks/edit-work.mjs <tree>` (2-3 minutes, the tree against master; build the tree's WASM first), with its verdict in the report; no timed run |
  | Trip figures, sim | Rust tests (the full suite, `agent_cargo.py test --full`, when the change moves routes or capacity: her 12-08); no figure diff in the tree: the orchestrator runs 1 on the typical save (total, lines that move most) at landing, beside it, not blocking it (her 12-07); a speedup adds the same count (`edit-work.mjs`), no timed run |
  | Loading, memory | the above + 1 `perf_bench` run, judged on bytes and memory, never on seconds |

  The benchmark runs in this table are the orchestrator's call: a worker asks for them in its report, and the orchestrator starts a Helium worker (`gemini_agent.py start --model helium`) that runs them on the tree with the core hold (her 11-28; her 12-08: never from the orchestrator's own session), not a wait for a quiet machine:
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/perf_bench.mjs run ..."`
  (same for `edit_bench.mjs`).  No standing checks in your tree, except the save checks near a change to how saves are written or loaded. A standing check
  only for a bug that really happened and could quietly come back; first grep `checks/INDEX.md`. End your report with
  one line: benchmark runs and minutes of game checks used.
- **Question what looks wrong** (her 12-15, after T-6665's design round patched around a rule it should have kept): when a
  rule, test, step or number seems pointless or wrong, first ask whether it is right before working around it or patching
  over it, and say which in your report.
- **Think for yourself** (her 12-21): check what another agent or an old note told you against the code before you build on it. In a
  diagnosis, say where your sources disagree with each other.
- **Odd old numbers** (her 12-09, after T-5685's 45-minute reversal charge turned out to be an old ranking trick): if an
  old number or penalty looks like it could be a mistake or has no basis in reality, mention it in your report so it can
  be looked into; it may be one.
- **Unit tests** (Node or cargo) only when they save more time than they cost (her 11-28): a rule likely to break again
  and slow to check any other way. Not for code unlikely to be broken. One-off check scripts go in your scratchpad, never
  checks/.
- **Reproducing a bug she reported** (her 11-24): don't rebuild her steps to find the cause when her description, her
  diagnostics download (`node trainworld/tools/diag_report.mjs <file>`) or the code already shows it; read those first.
  Reproduce only when the cause is still unclear after that, and then on her save or diagnostics (her 12-10). Playtest
  screenshots from her mean the save and diagnostics are already downloaded (her 12-10): the newest
  `trainsworld-*.save` and `trainsworld-diagnostics*.json` in `C:\Users\anita\Downloads`. If there is none, the orchestrator asks her for one and lists it under "Her saves" in docs/test-scenes.md with what it
  shows. Never an invented map. A test fixture copies the shape of a real save or a scene from that library. A fix
  someone suggests without running it is a lead to check, never an instruction.

- **Old saves test only conversion** (her 12-14): that a save loads and comes out the same as before (lines, links,
  figures). Edits and track behaviour are tested on networks laid the game's way, or on a save made on the current build.
  The conversion check is `node trainworld/checks/held-saves.mjs` (her held saves against routes pinned before T-6551); a landing
  that touches the load path runs it, and an accepted route change is pinned with its reason, never by re-pinning the baseline.

## Game principles (Anita's)

- **The whole world**, a low-fidelity global build (tier 0) everywhere first; tailoring country by country later,
  popular countries first.
- **Demand is simple on purpose**: sensible and fun over fitting real cities. Targets are her two ceiling tests (rail
  share of rail + car: A at least 85%, B at least 50%; notes/T-636.md). A complicating factor gets an ack ("Decided, then acknowledged").
  A demand rule change updates `docs/demand-worldwide.md`.
- **Every demand task has a "done when"**: a checkable exit condition stated before the first run (the numbers that end it, plus "would a player see something obviously wrong?"). Stop when it is met, and never relax it to declare victory.
  Performance tasks get a looser one.
- **General sources**: global datasets or a method any census can feed; a one-city source only if very easy. Local
  demand factors (by country, region or city kind) are allowed where a worldwide rule misses a real gap and published
  figures show it; a place that already looks right (the US intercity) keeps the worldwide rule. Look outward for how
  other games and map makers solve it; write what you find in notes or research/.
- **Performance**: quantify impact, do the big ones first. An approximation is welcome when a player couldn't tell;
  say what the lie is in DECISIONS.md. No
  bit-exact rule (her 11-24): a speedup that changes figures at all says so to her, with the shift on the typical save
  (total rail trips, the lines that move most) and the network shape that would show it worst. Aim to keep most lines'
  riders within 1% of before; no hard limit. A bigger shift is her call. Report all of `perf_bench`'s numbers from
  the run your budget allows, not only the one you target. Seconds are judged only before a release, both builds in turns, as a sanity
  check (her 12-21: "lets just time before releases ... and just try to count work"; one build differs from itself by up to 62%, notes/T-7306.md). How to read it: notes/T-4025.md. She plays with Cores on Auto
  (was "Use more cores" off) on purpose, as the median player with little memory: time big-save waits that way too. Both
  must work: test on Auto, and with a picked count too after a big change to loading or the workers (her 11-25). Her own Asia save
  (`artifacts/trainworld/perfbench/saves/asianita-day568.save`) is a stress test only. `edit_bench`: notes/T-4139.md.
- **Simple prices**: fares and costs the player reasons about follow a simple rule (a base plus per km).
- **Saves are hers**: keeping old ones loading is a nicety, no real migration effort.
- **UI principles** live in `docs/ui-panels.md` "Look" and "Hover tags".
- **Track principles** live in `docs/track-rules.md` (single authoritative track spec, including the 4-line precedence rule `player act > existing rails/routes staying put > cheapest automatic choice > looks`, with Anita's 0.5 scope in `notes/track-single-unit.md`); keep `docs/track-rules.md` at the foreground of all track work, name the rule rows your task enforces, and treat any uncovered case as a question about `docs/track-rules.md` rather than an ad-hoc call.

## Build and run

`app/` (Vite, TypeScript, MapLibre, Preact), `sim/` (Rust to WASM), `pipeline/` (Python city packs,
`..\venv\Scripts\python.exe`). Build orders: `docs/code-map.md`.
