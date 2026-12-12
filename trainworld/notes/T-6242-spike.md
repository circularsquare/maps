# T-6242 stage 1 spike: five facts (12-11)

Opus helper. Six `codex exec -m gpt-6.3-astra` calls (effort low), each built by `codex_agent.build_codex_cmd` (so
`--ignore-user-config`, elevated Windows sandbox, the `astra` permissions profile, `--add-dir` scratch and run folder,
rules from `worker_allowlist.codex_rules` written to `<tree>/.codex/rules/astra.rules`), run through
`claude_agent.run_until` with `gemini_agent.worker_env`, on the throwaway tree `.tw-trees/t6242spike` (removed after).
Call A hosted nyc with `gemini_agent.open_game` as `--game` does; B and C resumed A's thread; D, E, F were fresh. Two
spike-only changes: `TW_PLAY_COUNT_FILE` pointed at `<tree>/.codex/play-count.txt` (the sandbox can never write
`.codex`, so a count there proves a call ran outside), and C/D/E appended probe rules. Harness, prompts, logs:
`artifacts/trainworld/scratch/t6242spike/` (spike.py, prompt?.txt, run?/last.md, run?/cmd.json, rollout-fs.txt).

**1. play.mjs do with `;` and quotes matches its allow rule: yes.** Codex ran
`powershell.exe -Command "node trainworld/checks/play.mjs do \"const n = 2; return 'semi;colon ' + n\""`, got
`{"ok":true,"result":"semi;colon 2"}`, and play-count.txt appeared in `.codex`: it ran outside the sandbox.

**2. TW_WORKER_RUN and TW_WORKER_TREE reach both kinds: yes.** An allowed `venv/Scripts/python.exe -m unittest
discover ...` (user anita) and a sandboxed `node <scratch>/probe.mjs` (user CodexSandboxOffline) both printed
`TW_WORKER_RUN=runA`, the tree path and `TW_PLAY_COUNT_FILE`. Codex's default env policy passes them unchanged.

**3. Sandboxed TEMP is her temp folder, writable, and tw-play state is readable.** The sandboxed command saw
TEMP=TMP=`C:\Users\anita\AppData\Local\Temp` (USERPROFILE and USERNAME unchanged too), wrote a folder there, and listed
and read `tw-play/6157.json`. The session's profile (rollout world_state) shows why: `:workspace` carries write
entries for `:tmpdir` and `:slash_tmp`. So `node --test` needs no G4, but the sandbox can write every Claude scratchpad
in that folder today, which the plan listed as "not granted".

**4. Absolute keys work; resume keeps the roots.** With `filesystem={"<tree>/trainworld/TASKS.md"="read",
"<tree>/trainworld/LINES.md"="read", "<fresh folder>"="write"}` Codex's world_state listed exactly those two read
entries and one extra write root, and made no stub folders. The `":workspace_roots"` form made stubs (`.git/`,
`.claude/`, `trainworld/TASKS.md/` ...) in the scratch and run folders on every call, fresh or resumed, as T-6240 saw.
`codex exec resume` has no `--add-dir` option at all (its help); the roots of the first exec are stored with the thread
and kept: B, today's resume command, wrote into both the scratch and the run folder, and refused TASKS.md. The absolute
TASKS.md entry was not exercised by a write (the model declined that step in a thread full of permission checks); the
world_state entry and the DENY ACE mechanism from T-6231 point 5 are the evidence.

**5. `npm run test:ts` writes only `.vite-temp` (plus npm's own log); a granted junction target is writable.** Traced
outside any sandbox with an fs preload: vite-node makes `app/node_modules/.vite-temp`, writes one
`vite.config.ts.timestamp-*.mjs` and deletes it; nothing in `.vite`. npm itself writes and prunes
`%LOCALAPPDATA%\npm-cache\_logs`; sandboxed, it skips that silently (no log appeared for the sandboxed runs) and does
not fail. Call F wrote through a junction in the tree whose target was a writable root, so G1 (the real `.vite-temp`
as a root) reaches the junction path workers use. The live run with G1 granted was not done: it would add a session
ACE to the main tree's shared folder, outside this spike's brief. Unseen, but nothing else in the trace needs a grant.

**Found on the way: a bare `--` stops every allow match.** `npm run test:ts --prefix trainworld/app -- src/...` alone
ran sandboxed (EPERM on `.vite-temp`) in A, B and D, even with an extra rule `["npm","run","test:ts"]` (D); a probe
rule containing `--` did not match `node <scratch>/envinfo.mjs -- y` (ran as CodexSandboxOffline) while the same rule
shape with `--flag x` or `test:ts z` did (ran as anita). `npm run check --prefix trainworld/app` and `npm.cmd run
check ...` did run outside (npm wrote its logs as anita at those moments), so `npm`, `npm.ps1` resolution and `--prefix`
are fine. Offline `codex execpolicy check` matches the `--` rule, so the break is in exec's PowerShell parse. Without
the `--`, `npm run test:ts --prefix trainworld/app src/game/buses.test.ts` passes the file to vite-node (ran: ok).
Other worker forms with a bare `--` (agent_cargo.py `test <name> -- --nocapture`, `cargo test --no-run -- ...`,
`cargo clippy -- -D ...`) will run sandboxed and hit the ledger.

Also seen: the maps root carries explicit Modify ACEs for CodexSandboxUsers and two SIDs (S-1-5-21-2470483707-...,
S-1-5-21-306218376-...) that everything under maps inherits; origin unknown, older than this spike. Sandboxed writes
outside the session's roots still failed throughout, so they are not what grants writes.

Usage: 5-hour window at 10% after call A, 13% after call F (resets 01:03 12-12), week 2%.

Plan changes:
- **Drop G4.** Temp is writable in the sandbox already (`:workspace` includes `:tmpdir`), so sandboxed `node --test` works.
- **New call for the orchestrator (and her, if it's a grant she cares about): the temp folder is granted today.** The
  "Not granted: the temp folder (Claude scratchpads)" line is false for Codex. Either accept it and say so, or add
  `":tmpdir"="read"` (and `":slash_tmp"`) to the profile, untested, which would bring G4 back.
- **Fact 4 picks the profile.** `codex_cmd` keys read-only entries by the tree's absolute paths (no stubs), and the
  write roots go in the same profile as absolute `"write"` keys on every call, fresh and resume; `--add-dir` can go
  (resume has no such option, and the stored roots carry over anyway). Delete the `":workspace_roots"` form as planned.
- **New: no bare `--` in any entry point.** `worker_allowlist.codex_rules` writes the test:ts rule as
  `["npm","run","test:ts","--prefix",<app>]` (no `"--"`); `prompt_lines` and codex_agent's PROMPT write
  `npm run test:ts --prefix trainworld/app src/<path>.test.ts` and say a `--` sends the command into the sandbox. The
  agent_cargo forms that need `--` either get a flag of their own in agent_cargo.py or are documented as sandboxed;
  cores.Locked's message should name `--` beside chaining. The landing probe's test:ts step uses the no-`--` form.
- **G1 stands, as planned.** The trace shows it is all a chained test:ts needs; a granted junction target is
  writable. Still her second look, and the first live check is the landing probe.
- Survey row "typecheck: ok either way" holds, now seen taking the allow path alone.
