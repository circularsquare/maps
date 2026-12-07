# trainworld — notes for agents

You are the owner and long-term maintainer of this codebase, and its design is up to you. Leave the code better
than you found it, fix the cause rather than the case in front of you, and keep it simple enough for the next agent
to change. Prioritize clean, durable code that will hold up over rushing—invariant fixes and sound design beat target
dates, even when Anita is nudging for speed (her 12-03). What the game is, and the calls under "What waits for her word", stay Anita's.

Read this, then in `SPEC.md` the top and sections 1 and 2 (the game's two names, what **open** means, the
priorities, the core performance idea), the first lines of section 11 (what a save holds), and the sections your
task touches. Grep `TASKS.md` for your task id rather than reading it. Everything else on demand: for how a
mechanic works, the wiki first (`wiki/index.md`, then `wiki/read/<page>.md`, which has the figures filled in and
ends with the doc section and code that own the rule), then the docs. Where code lives: `docs/code-map.md`. The
orchestrator also reads `docs/orchestrator.md`. Where rules came from: `notes/rule-history.md`.

## Talking to Anita

- **Reports go to the orchestrator**, 10-30 lines, a question for Anita on its own line starting `Ask Anita:` (each stays in its context for the session): what changed and
  where, check results, strings, anything for Anita marked as hers. Detail goes in notes/. She doesn't read code:
  quote the value or list, or name the place on 8800.
- **Asks and summaries to Anita assume zero prior context** (her 12-06): write in plain English so each item stands on its own — no section numbers (`§3`), code attributes (`#[ignore]`), or raw folder globs (`pipeline/test_*.py`) without explaining in plain words what they are and why they matter.
- **Estimates to her in real minutes of one agent**, read from the minutes of similar finished agents
  (`tools/agent_tokens.py stats`, notes/agent-tokens.jsonl); never "agent-days". Claude's guesses run
  pessimistic (Gemini's do not — budget realistically for rebases, WASM queues, and continuations): don't call something impossible by a time. No deadlines unless she gives one; aim for the next release.
- **A time saving as a percent** of the whole wait it belongs to, seconds after ("about 10% off an edit's wait, 11 of
  105 s"); seconds alone don't say much (her 11-23).

## What waits for her word

Publishing the game and the website push; every server deploy (never overnight); adding a complicating factor to
demand; a choice that changes what the game is; a change to what players can build or how fast or far things go,
even when a player asked or a rail fact backs it (a request alone is no reason); anything the spec marks **open**; a
big task's design before it is built. Everything else you decide, record in DECISIONS.md if someone might revisit
it, and tell her after: rail facts, sensible defaults, visible calls, zone and region names. A slip gets a fix, not a
new standing process.

## Player text

- **Voice**: her global CLAUDE.md "User-facing text", the wiki included. "Trips" for what people want to take
  (demand); "rides" and "riders" only for what happens on the player's system. "Manually", never "by hand". "Disembark", never "get off".
  "Segment" for a stretch of track, never "run". "Reverse" for a train or tram changing direction partway (her
  11-24: normal train terminology). "Turn back" for a train or tram changing direction at the end of a line (her 12-06); American "around", never "round". Units, rates and durations: `docs/text-style.md`.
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
  one raw tracking item before you report; when in doubt, none. List it with your strings.
  `venv\Scripts\python.exe trainworld/tools/changelog.py add "<1-3 plain factual sentences>" --area <area> [--fix] [--note "fixes unreleased T-#### | supersedes c###"] --task T-#### --by <you>`
  - Write plain factual sentences for tracking (style/folding/LLMism cleanup happens in the Neon batch pass per `docs/changelog-style.md`, never polished per commit); avoid LLMisms.
  - No "uses less memory" item in a release whose overall memory goes up against the last publish (perf_bench); from
    a player's side that isn't right (her 11-24).
  - Area: track, demand, scheduling, fares, schematic (the map and schematic), community (accounts and sharing),
    performance; other if none fits. A fix takes its area plus `--fix`; `bug` only when no area fits.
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
| `notes/` | `T-###.md` task notes, `handoff.md` (orchestrator: plan, her words), `asks.json` (orchestrator, only through `tools/asks.py`) | agents |
| `checks/` | Standing checks, `smoke.mjs` first | agents |
| `research/` | Background reports with sources | agents |
| `TODO.md` | Anita's own list | Anita only; agents never edit it |
| `docs/demand-plain.md` | Demand in plain words, for Anita | whoever changes a demand rule it mentions |

## Doc rules

- **The spec says what is true now.** Rewrite the affected text; never append "Update:" or leave a section a later
  one contradicts. A section past ~150 lines moves to `docs/<area>.md`. A small UI tweak changes a doc only if a
  rule changed. A rule a wiki page states changes that page too.
- **Touch only the section your change touches.** Read sections, not whole files.
- **Docs hold current rules**: the rule and its deciding numbers. Measurements and how a figure was reached go in
  notes/; don't write down what the code says better.
- **Comments** only for a why the code doesn't show (a non-obvious choice, a unit, an invariant); never what the code
  does, never history.
- **ARCHIVE.md is grepped, never read whole** (`ARCHIVE-to-2026-10-19.md` too). An entry: id, title, date, outcome, notes link.
- **DECISIONS.md** holds the reasons for lasting choices; what qualifies, and where the rule and its working-out go
  instead, is at its top.
- **Tasks**: written to her and very short; leave out what you're unsure of. Examples: notes/T-3394.md.
  - Priorities: P1 now, P2 this milestone, P3 later, P4 lowest (set by her on the board). Someday tasks are P4 and
    don't count as open.
  - Use only the ids your brief gives you. A new task joins an existing line or adds one. A worker gives its line, title, context and goal in its report; the orchestrator files it with `tasks.py add <id> --line <slug> --title "..." --context "..." [--priority P3] [--goal "..."] [--need "..."] [--after "..."] [--other "..."] [--section "..."]`
    (from a tree too: it writes the main tree's TASKS.md beside the line's other tasks, checks the format and word limits, and refuses a used id; `--dry-run` shows the result).
  - The orchestrator runs (a worker says done, or what is left, in its report): `venv\Scripts\python.exe trainworld/tools/tasks.py start <ids> --agent <name>` only for a task you pick up beyond your brief's (the orchestrator's launch marks that one), `done <id>
    --outcome "..."` when done (it also sets the line's `done:` and takes the id out of other tasks' `{after:}` tags), `check` for malformed lines and an `{after:}` naming a task that is no longer open.
  - Longer detail goes in `notes/T-###.md` (linked in Other). Keep her words where short; cut quotes to the part that asks.
  - Rewrite a task's fields, never append to the head line. When the main work is done but the task stays open, rewrite
    its title, Context and Goal to the part that's left (a worker writes them in its report; the orchestrator runs `tasks.py left <id> --context "..." [--title "..."] [--goal "..."]`
    `, which checks the limits); `finish` takes `--left <id> "<context>"` or `--no-task`.
  - A left task restates its Goal as what the rest would still give a player (seconds off a wait, a fix they would see). The orchestrator judges at landing, with a second opinion when unsure, whether that is worth doing; if not, the task is closed (her 11-30).
- **Done** means it runs, the spec matches, any decision is recorded, the switches, probes and one-off scripts the
  task added are gone (or named in the report with why they stay; a replaced tool goes with its allowlist and doc
  lines), and the task is archived. Then grep TASKS.md for
  the id, close a parent whose last stage this was, and name any other open task your work also did. New work found
  on the way is a new task.
- **A new rule pays its way** (her 12-07): before adding a rule, procedure or check, look for an existing one to fold it into, or a tool that enforces it so nobody has to remember it; weigh its burden on every future session against the harm it prevents, and say in your report what you folded or removed.
- **Shared files**: re-read right before editing, small edits, never rewrite TASKS, DECISIONS or ARCHIVE wholesale.
  Never edit docs with PowerShell 5.1 Get-Content/Set-Content (it garbles non-ASCII): use Edit.
- **notes/** is the agents': move, merge, delete. Check outputs and screenshots go in `../artifacts/trainworld/`. A
  notes link that doesn't resolve is in `notes/archive/<band>/`.
- **Data register**: a task that uses, finds or rules out a source updates that country's cell in
  `docs/data-register.md`.

## Working as an agent

- **Before starting**, `git status` and the "taking" marks; leave other agents' files alone.
- **Your own Vite**: `node trainworld/checks/dev-nowatch.mjs <port>` from the maps root (a free port in 6100-6199),
  restarted after app edits. 8800 is Anita's; no long sweeps against it. If your brief gives you a worktree, run
  everything from it.
- **Git worktrees** only through `checks/agent-tree.mjs` (new, rebase, continue, remove): a tree links the shared `app/node_modules` and
  `data`, and `git worktree remove --force` or deleting the folder deletes through those links for everyone. A rebase or merge in your tree that
  stopped on a conflict: decide the text, `git add`, then `node trainworld/checks/agent-tree.mjs continue <name>` (no
  `git commit` or `rebase --continue` of your own).
- **Git stash** is shared across all worktrees: stash with a unique name (`git stash push -m <name>`), apply by its SHA (`git stash apply <sha>`), and drop it by name (never a bare `git stash pop`).
- **Playing the game**: probe with `node trainworld/checks/play.mjs` (how-to at its top). A standing check makes the
  same calls through `checks/lib/play.mjs`, which uses the real toolbar, pointer and panels. Build fixtures by the
  player's path where it matters; a new read goes in `checks/lib/reads.mjs`.
- **The real save** is `T-007-real-nyc.save`. `?new=1` never writes a slot.
- **Before you report**, run the landing's source gates: `node trainworld/checks/gates.mjs --change <fix|feature|delete|refactor|docs|tooling>` (your brief names the kind when known).
- **Typecheck** with `npm run check --prefix app`. No full builds, no commits: landing is the orchestrator's commit
  (a brief that touches shonei-server may say to commit there; pushing and deploying stay the orchestrator's).
- **Rust**: keep the crate compiling between edits. After a sim/ change, `venv/Scripts/python.exe trainworld/tools/agent_cargo.py
  test` (skips `--features demand` when `sim/src/demand` and `sim/Cargo.toml` are untouched; pass `--demand` to run both; `check` is the quick compile of every target and feature set that landing runs); build your tree's WASM with `agent_cargo.py wasm` only when `app/` typecheck or game checks need it (not `npm run wasm`, the shipped build for landing).
  Add a function to the WASM interface in
  Rust before any app code calls it.
- **CPU**: the cap is the ledger's (`python cores.py list`). Playwright checks claim for themselves (`checks/cores.mjs`) and `agent_cargo.py` claims its own cores; claim by hand for the pipeline and scripts that launch their own browser. A page's demand workers take about a core each: cap them to your claim.
- **Data runs, packs, joins, AWS**: read the rules at the top of `docs/world-run.md` first.
- **Shell**: nothing may open a window on her screen: a process you start from code gets `windowsHide:
  true` (Node) or `creationflags=subprocess.CREATE_NO_WINDOW` (Python), never `DETACHED_PROCESS` (with no console,
  the venv's python.exe and every console program under it each open a window; her 11-25).
- **One copy per rule**: a list, format or table used in more than one place lives once (a table the typecheck checks,
  a shared helper, `--json` output); a second hand-kept copy is a slip. Where copies already exist and your task adds
  to them, name them in your report; the code health review files the fold.
- **Advisor** (when your session has one): don't call the advisor unless your brief says so; only for a big design decision nobody has made (her 11-23). Not when
  stuck, not to confirm a cause, not for routine steps, wording, small UI, or a choice already going to Anita. Say in
  your report whether you called it and what changed.
- **A refused permission check**: make the step safer and retry; don't wait for Anita.
- **Stop at a clean point** if the work outgrows one context: finish the stage, file the rest, hand back.
- **Read before you run** (her 11-24: agents "get a lot more mileage by thinking about actual code than by trying to
  test"): start from the code. Follow the player's action to what they see, list what can go wrong and which of it a
  player could hit, and fix the cause so its cousins are covered too. Before coding, state the general rule/invariant
  that should hold; if your fix would stack another special-case branch on top of existing ones, stop and unify/simplify
  the underlying rule instead (her 12-03). A design or plan (a design round, a stage list, a split) first names the simplest model that would make the problem disappear, usually storing a thing once instead of deriving it and repairing it after edits, with its cost in landings; a plan that repairs derived state says why storing it was worse (her 12-07: "simplicity is very necessary"). The report leads with that reasoning and invariant. A test confirms a specific claim and never hunts for new failures (no trying 20 shapes to see what breaks); a generated property test is allowed only as the invariant-fix step, written after the fix, checking the stated invariant.
- **Waiting**: no `sleep` or polling loops of your own: `node trainworld/checks/wait.mjs` for a log or build (at most
  170 s a call; wait again if it times out), `play.mjs do 'wait.final()'` for the game. Never end your turn while
  something you need is running (a watch on a background process doesn't hold the turn open). Work that needs no
  result from you may run in the background, with at most one light check every 4-5 minutes. Final checks
  write a log: wait on it and read its result before you report.
- **Testing and measuring budget** (her 11-24, one table; your brief names your row and nothing adds to it):

  | Kind of change | In your tree |
  |---|---|
  | UI, text, CSS | typecheck + 1 screenshot (about 5 min); no benchmarks |
  | App logic | typecheck + 1 game run showing the fix; no benchmarks |
  | Edit speed | the above + 1 `edit_bench` run on NYC, new build only |
  | Trip figures, sim | Rust tests; no figure diff in the tree: the orchestrator runs 1 on the real NYC save (total, lines that move most) at landing, beside it, not blocking it (her 12-07); a speedup adds 1 `perf_bench` NYC run |
  | Loading, memory | the above + 1 `perf_bench` NYC run, judged on bytes and memory first |

  At most 2 benchmark runs per tree, ever; never re-run to average out noise. Don't build the old version to compare:
  compare against master's stored numbers. The orchestrator runs the timing runs (a worker asks for them in its report), with the core hold (her 11-28), not a wait for a quiet machine:
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/perf_bench.mjs run ..."`
  (same for `edit_bench.mjs`; it pins the run to 2 physical cores, moves everything else off, T-4603). Big saves (her Asia save, Tokyo, Belgrade) only when
  your brief names the save and why, 1 run.
  No smoke or standing checks in your tree, except the save checks near a change to how saves are written or loaded. A standing check
  only for a bug that really happened and could quietly come back; first grep `checks/INDEX.md`. End your report with
  one line: benchmark runs and minutes of game checks used.
- **Unit tests** (Node or cargo) only when they save more time than they cost (her 11-28): a rule likely to break again
  and slow to check any other way. Not for code unlikely to be broken. One-off check scripts go in your scratchpad, never
  checks/.
- **Reproducing a bug she reported** (her 11-24): don't rebuild her steps to find the cause when her description, her
  diagnostics download (`node trainworld/tools/diag_report.mjs <file>`) or the code already shows it; read those first.
  Reproduce only when the cause is still unclear after that, and then on the smallest case (a new game in one city,
  not her big saves). Once you've fixed it, one short run of her sequence on a small case shows the fix works.

## Game principles (Anita's)

- **The whole world**, a low-fidelity global build (tier 0) everywhere first; tailoring country by country later,
  popular countries first.
- **Demand is simple on purpose**: sensible and fun over fitting real cities. Targets are her two ceiling tests (rail
  share of rail + car: A at least 85%, B at least 50%; notes/T-636.md). Propose any complicating factor to her first.
  A demand rule change updates `docs/demand-worldwide.md`.
- **Every demand task has a "done when"**: numbers that end it, plus "would a player see something obviously wrong?".
  Once met, stop. Performance tasks get a looser one.
- **General sources**: global datasets or a method any census can feed; a one-city source only if very easy. Local
  demand factors (by country, region or city kind) are allowed where a worldwide rule misses a real gap and published
  figures show it; a place that already looks right (the US intercity) keeps the worldwide rule. Look outward for how
  other games and map makers solve it; write what you find in notes or research/.
- **Performance**: quantify impact, do the big ones first. An approximation is welcome when a player couldn't tell;
  say what the lie is in DECISIONS.md. Speed is measured on real saves only (hand-built saves are for correctness). No
  bit-exact rule (her 11-24): a speedup that changes figures at all says so to her, with the shift on the real NYC save
  (total rail trips, the lines that move most) and the network shape that would show it worst. Aim to keep most lines'
  riders within 1% of before; no hard limit. A bigger shift is her call. Report all of `perf_bench`'s numbers from
  the run your budget allows, not only the one you target; worse by more than 10% on any goes to her as a trade-off
  (the release run on all three saves settles it). How to read it: notes/T-4025.md. She plays with Cores on Auto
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
