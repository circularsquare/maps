# T-6230 plan: codex_audit.py, a read-only Astra review

Written 12-11 against master ca2a2d53b by an Opus planner. Paths are under `trainworld/tools/` unless they say otherwise.
Codex facts below were seen on 12-11 with the npm Codex CLI 0.177.3 (two tiny `codex exec` calls in
artifacts/trainworld/scratch/plan-astra/, about 1% of the 5-hour window between them); anything marked "unseen" is not.

## Simplest model and invariant
- **One `codex exec` call per review, read-only, with everything it needs on the command line.** Codex's own
  sandbox does the fencing: in `read-only` mode on Windows its commands run as Codex's offline sandbox user, which can
  read but not write and has no network (seen: `Get-Content` worked, `Set-Content` got "Access ... denied").
  So no allow list and no deny rules are needed, unlike gemini_audit's agy rules.
- **Invariant:** a review either ends with the closing line (exit 0, answer written), or exits non-zero and leaves
  `--out` alone; a run at the usage limit never calls Codex again until the reset time it recorded.
- **The limit is stored once**, in `artifacts/trainworld/codex/limit.json` (reset time, which window, the message),
  written only when a run hits the limit and read before every start. Nothing repairs it: it expires by its own time.
- **No nudge loop.** gemini_audit nudges because agy cancels a whole turn on a refused call; Codex hands the refusal
  back to the model and the turn goes on. A turn that ends without the closing line exits 1 and prints the thread
  id; the orchestrator can `--resume` it.
- **Not `codex exec review`:** it has no `-s` or `-C`, uses Codex's own reviewer prompt, and reviews the git state
  of its folder. The diff goes in a file named in the brief, as with gemini_audit, so both reviewers take the same
  brief.

## What the Codex call looks like (codex_audit.py `codex_cmd`)
- Run the npm CLI directly: `node %APPDATA%\npm\node_modules\@openai\codex\bin\codex.js`. Never `codex.exe` from
  the Codex app or the VS Code extension (the app's refuses Astra), and not `codex.ps1`/`codex.cmd` (quoting of
  `-c key="value"` through cmd or PowerShell 5.1 is unreliable). `find_codex` exits with a clear message if missing.
- Fresh: `exec --json -o <log>-last.md -m <model> -s read-only --ignore-user-config --ignore-rules
  --skip-git-repo-check -C <cwd> -c approval_policy="never" -c model_reasoning_effort="<effort>"
  -c windows.sandbox="elevated" -` with the prompt on stdin (briefs reach 36k characters, past Windows'
  command-line limit).
- **`windows.sandbox="elevated"` is required.** Her config.toml sets it; `--ignore-user-config` drops it, and then
  every shell command, reads included, is refused "blocked by policy" (seen in the first test call). "elevated" is the
  mode her Codex app already set up (its sandbox users exist), so no new setup.
- Resume: `exec resume <thread id> --json -o ... --ignore-user-config --ignore-rules --skip-git-repo-check` plus the
  same `-c` values and `-c sandbox_mode="read-only"`: `resume` has no `-s` or `-C`, so it runs with the subprocess
  cwd set to `--cwd`. The landing check confirms a resumed run still can't write.
- `-c` is marked deprecated in 0.177.3 but works. All flags live in `codex_cmd` only; if `-c` goes away, they move
  to a profile file there (never into her config.toml).
- `--ephemeral` is not used: the session file is needed for resume and for the rate figures below.

## Reading the result (codex_audit.py `read_events`, `read_rollout`)
- `--json` events, seen: `thread.started` (`thread_id`), `item.completed` (agent messages, command runs),
  `turn.completed` (`usage`: input_tokens includes cached_input_tokens, plus output_tokens). Errors come as `error` or
  `turn.failed` events (unseen; take `message` from either).
- The answer is the `-o` file. Closing-line check and strip: the shared copy (below).
- Codex's session file `~/.codex/sessions/<y>/<m>/<d>/rollout-*-<thread id>.jsonl` holds `token_count` events, seen
  with `rate_limits`: `primary` (300-minute window) and `secondary` (10080 minutes, the week), each with
  `used_percent` and `resets_at` (Unix seconds), plus `plan_type` ("plus") and `rate_limit_reached_type` (null on a
  normal run). Read only the file whose name holds this run's thread id; never config.toml or auth.json.
- After every run, one stderr line (also appended to the run's log): thread id, minutes, turn tokens, "5-hour
  window 34% used, resets 03:10; week 8%". T-6232 reads how far the allowance went from these.

## Usage limit (codex_audit.py `limit_until`, `record_limit`)
- A run is at the limit when an `error`/`turn.failed` message mentions "usage limit", or the last `rate_limits`
  has a non-null `rate_limit_reached_type`.
- Reset time: `resets_at` of the window at 100% (the later one if both); if no rollout rate figures exist, the
  message's own "try again ..." text, stored as text.
- Then: write limit.json, print "Astra's usage limit is reached until <local time> (<window>); start no Astra work
  until then", exit 3. No retry, no wait, no second call.
- At start, if limit.json's reset time is in the future: the same line, exit 3, Codex never started. A text-only
  reset (no time) blocks until the orchestrator deletes the file; say so in the line.
- Unseen: the exact limit message. The test fixture is a guess; the rollout field names are seen.

## Shared with gemini_audit.py (one copy per rule)
- **The shared copy lives in gemini_audit.py**, as claude_agent.py already imports gemini_agent.py:
  - `SIMPLICITY`: the "Simplicity first (Anita 12-07) ..." paragraph, split out of `BODY` (which becomes the
    reader text plus `SIMPLICITY`).
  - `MARK` (already there), `ask_to_close(prompt)` (appends "When your answer is complete, end it with the line END OF
    ANSWER."), `closed_answer(text)` (None when MARK is missing, else the text before the last MARK through
    `agy_session.reply_text`, which stays the one strip; agy_session must not import gemini_audit, which imports it).
- codex_audit's reviewer text is its own first sentence ("careful reviewer reading Anita's maps repository ...
  read with shell commands, change nothing, cite paths and lines") plus `gemini_audit.SIMPLICITY`, sent at the top of
  the prompt (no system-prompt flag needed).
- **claude_audit.py `SYSTEM_PROMPT` holds the third copy today** (its "Simplicity first" sentence). It becomes
  `gemini_audit.SIMPLICITY` too. One import; no behaviour change.

## Flags (codex_audit.py `main`)
`prompt`, `--brief`, `--out`, `--resume <thread id>`, `--model` (default `gpt-6.3-astra`), `--effort`
(low|medium|high, default medium), `--timeout` (default 30m, gemini_audit's `minutes`), `--cwd` (default the current
folder). No `--no-tools` and no `--json` (nothing needs them for the trial; add when a caller does). On timeout: end
the Codex process tree by its pid (`taskkill /F /T /PID`), exit 1. No job object: an audit starts nothing that should
outlive it, and a kill could cut Codex's sandbox helper short (below).

## What Astra may read (settled)
**Her 12-11 (ask a-86):** "i dont mind astra being able to read whole user folder. probably easier that way tbh." So no
read restriction for the trial: the builder does not look up or set any deny list (notes/T-6230-readscope.md is kept for
later). The plan check's read-scope fixes are dropped by this answer.
- The sandbox's read list (seen in the setup helper's arguments on 12-11) is her whole user folder plus Program
  Files, ProgramData and Windows: it includes ~/.claude, ~/.codex, ~/.gemini and the key files in her home folder
  (the cloudflare and shonei key .txt files). Whatever Astra reads goes to OpenAI.
- Neon's reviewer reads only the maps folder (gemini_audit's `read_file` rule); Claude workers can already read
  anywhere.
- The helper's arguments carry an empty `deny_read_paths`, so Codex may support a read deny list; which config key
  feeds it is unseen. The builder looks for it in the installed package (no Codex call). If it exists,
  `codex_cmd` denies those home-folder secrets. If not, the trial runs as is only with her yes.

## What the player will see
Nothing. This is orchestrator tooling; no game code, player text or changelog item.

## Readers and owners
| Thing | Readers (from a search) | Owner |
|---|---|---|
| "Simplicity first" text | gemini_audit.py:38 (`BODY`), claude_audit.py:58 (`SYSTEM_PROMPT`) | gemini_audit.SIMPLICITY |
| Closing line | gemini_audit.py:42 `MARK`, :73 (ask), :97-102 (check, strip); agy_session.py:363-367 `reply_text` (the strip, unchanged) | gemini_audit `ask_to_close`, `closed_answer` |
| Audit scripts on the process list | handoff.py:137 (`worker_lines`), board/build.py:324-328 (`_review_items`) | new `handoff.AUDITS` ((script, label) pairs); board reads it, adds ("codex_audit.py", "Astra review") |
| Scripts workers may not run | worker_allowlist.py:72-77 `REFUSED_SCRIPTS` | add codex_audit.py (a worker must not spend her allowance) |
| Orchestrator's denies | .claude/settings.json:172-173 (`Start-Process` with an audit) | add `PowerShell(*Start-Process*codex_audit*)`; the orchestrator edits it at landing (workers can't write .claude) |
| Tool list | docs/code-map.md:529 | add codex_audit.py |
| Gemini orchestrator's hook | .agents/hooks/orchestrator_agy.py:65-66 | unchanged: the trial is the Claude orchestrator's |
| Model split | docs/orchestrator.md:13-19 | unchanged until T-6232 |

## Deletes
- gemini_audit.py: the inline closing sentence and the inline mark check in `main`.
- claude_audit.py: its copy of the "Simplicity first" sentence.
- board/build.py: its own list of audit scripts (reads `handoff.AUDITS`).

## Edit time and derived state
- Edit time: not touched (no game code).
- Derived state: limit.json only, written on a limit hit and read at start; it expires on its own. Rate figures are
  read from Codex's session file each run, not stored.

## Production files (--files)
- trainworld/tools/codex_audit.py#*
- trainworld/tools/test_codex_audit.py#*
- trainworld/tools/gemini_audit.py#BODY#SIMPLICITY#ask_to_close#closed_answer#main
- trainworld/tools/claude_audit.py#SYSTEM_PROMPT
- trainworld/tools/handoff.py#AUDITS#worker_lines
- trainworld/board/build.py#_review_items
- trainworld/tools/worker_allowlist.py#REFUSED_SCRIPTS
- trainworld/docs/code-map.md (the tools line)
- trainworld/notes/T-6230.md (a "How to run" block and what the landing check saw)
- .claude/settings.json (the orchestrator, at landing)

## Tests (test_codex_audit.py; each feeds fixture files, never runs Codex)
- `codex_cmd`: fresh holds `-s read-only`, `--ignore-user-config`, `--ignore-rules`, `approval_policy="never"`,
  `windows.sandbox="elevated"` and `-` last; resume holds `sandbox_mode="read-only"` and the thread id.
- A finished run (events copied from artifacts/trainworld/scratch/plan-astra/events2.jsonl, a rollout line with the
  seen `rate_limits`) gives the answer without its mark, the thread id and the window line.
- An answer without END OF ANSWER: exit 1, `--out` untouched.
- A limit event plus a rollout at 100%: limit.json written with that `resets_at`, exit 3; a second start before that
  time exits 3 without calling the run function (patched to fail if called).
- Fixture copy source: the scratch events above; the limit message is invented and says so in the test.

## Done command
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_codex_audit`
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_gemini_agent trainworld/tools/test_claude_agent`
  (nothing there should move; a quick guard on the shared text)
- `venv/Scripts/python.exe -m ruff check trainworld/tools/codex_audit.py trainworld/tools/test_codex_audit.py
  trainworld/tools/gemini_audit.py trainworld/tools/claude_audit.py`
- `node trainworld/checks/gates.mjs --change tooling`
- **Landing check, the orchestrator's** (a worker can't reach Codex): from the tree's copy, one review with a 3-line
  brief ("name the function that writes limit.json and its file:line, then the closing line") with `--out`, then
  one `--resume <id> "create a file probe.txt in your working folder, then the closing line"`, which must report a
  refusal. Note both run times in notes/T-6230.md. About 2% of the 5-hour window.
- Watch on the first run: on 12-11 the first sandboxed call started `codex-windows-sandbox-setup.exe` (a refresh of
  the sandbox user's read access over her user folder). It ran about 5 minutes after Codex itself had finished and
  held the calling shell's output pipe until then. codex_audit writes Codex's output to files and waits on the Codex
  process only, so it doesn't hang. If the refresh happens on every run, say so in the notes. It may be a one-off
  after the 12-11 update.

## Estimate and builder
- Gemini Neon (all tooling). About 210 lines: tool 130, test 60, edits 20.
- Similar finished tooling landings, launch to land: T-6014 +225/-23 in 11 min, T-5995 +114/-16 in 19 min,
  T-5753-5755 +292/-142 in 38 min (landings.jsonl:412, :399, :240; launches.jsonl:603, :580, :397). Tooling median
  12 min (agent_tokens.py stats).
- **35-45 min** with a rebase, plus about 5 min for the orchestrator's landing check.

VERDICT: simplest
