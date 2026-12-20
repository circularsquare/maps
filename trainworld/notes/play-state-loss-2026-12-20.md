### Cause

Neither the runners, `dev-nowatch.mjs`, nor `disk.py` touched `:6199` or `:6142`. **`play.mjs status` itself deleted both live state files** while running inside Codex's Windows sandbox.

In [t7264-20261220-122048/codex.jsonl](file:///C:/Users/anita/projects/maps/artifacts/trainworld/codex/agents/t7264-20261220-122048/codex.jsonl#L14-L16):
1. `item_7` started `node trainworld/checks/play.mjs do "await wait.final(); ..." --port 6142 --timeout 170` standalone (outside the sandbox, as `anita`), connecting to `:6142`.
2. While `item_7` was still waiting, `item_8` ran a multi-line PowerShell block ending with `node trainworld/checks/play.mjs status`. Because it was chained, Codex ran it **inside the sandbox** (`CodexSandboxOffline`).
3. `play.mjs status` ([play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L237-L242)) called `games()` ([play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L103-L107)), which scans **every** `<port>.json` in `%TEMP%\tw-play` and unlinks any file for which `ours(s.pid)` returns `false`:
   - `ours(pid)` ([play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L96-L101)) runs `powershell ... (Get-CimInstance Win32_Process -Filter "ProcessId=...").CommandLine` and tests `/play\.mjs"?\s+serve\b/.test(r.stdout ?? '')` without checking `r.status` or `r.error`.
   - Under `CodexSandboxOffline`, `Get-CimInstance Win32_Process` cannot read `CommandLine` for `anita`'s `play.mjs serve` processes (or fails WMI access), so `r.stdout` is empty and `ours(s.pid)` returns **`false`** for every live game.
   - Because `%TEMP%` (`:tmpdir`) is writable from the Codex sandbox ([T-6242-spike.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6242-spike.md#L20-L23)), `rmSync(statePath(s.port), { force: true })` at [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L105) succeeded and deleted **both `6199.json` and `6142.json`** in one call (`item_8` printed `no games open`).
4. Seconds later, `item_11` ([codex.jsonl](file:///C:/Users/anita/projects/maps/artifacts/trainworld/codex/agents/t7264-20261220-122048/codex.jsonl#L20-L21)) ran `play.mjs status` standalone (outside the sandbox) and saw only `:6140` (`t7283`, which had just been written at 12:38:25). Meanwhile, `item_7` finished with `{"ok":true,"ms":97124,...}` ([codex.jsonl](file:///C:/Users/anita/projects/maps/artifacts/trainworld/codex/agents/t7264-20261220-122048/codex.jsonl#L28)) — proving `:6142`'s `play.mjs serve` and Chrome were still alive; only the state files were gone.

*(Note: `t7283` did get a default `nyc` game on `:6140` via `GAME_DEFAULT_KINDS` in [gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L1175-L1181) and [t7283-20261220-123815/runner.txt](file:///C:/Users/anita/projects/maps/artifacts/trainworld/codex/agents/t7283-20261220-123815/runner.txt#L3-L4), and closed its own `:6140` cleanly at 12:42:51.)*

---

### Audit of Checked Paths

- **`play.mjs` ([trainworld/checks/play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs)):**
  - `games()` ([L103-L107](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L103-L107)) + `ours(pid)` ([L96-L101](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L96-L101)): **breaks isolation** — sweeps all `<port>.json` in `DIR` and deletes any whose `ours(pid)` is falsy. Reached by `status` ([L238](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L238)) and by `pick(opt)` whenever `--port` is omitted ([L131](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L131)).
  - `start()` ([L171-L232](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L171-L232)): only unlinks `statePath(port)` ([L196](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L196)) after checking `old && ours(old.pid)` on that port.
  - `stop` ([L245-L256](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L245-L256)): with `--port` only touches that port (`pick(opt)` at [L126-L130](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L126-L130), `rmSync(statePath(s.port))` at [L252](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L252)); without `--port` calls `games()`.
  - `serve()` shutdown / idle stop ([L311](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L311), [L321-L328](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L321-L328), [L474-L475](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L474-L475)): only stops its own browser and removes `statePath(conf.port)`.
- **Runners ([gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py), [codex_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/codex_agent.py), [claude_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/claude_agent.py)):**
  - Start (`open_game`, [gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L336-L378)): picks an unused port in `6100-6199` (`free_port`, [L283-L300](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L283-L300)), starts `dev-nowatch.mjs`, runs `play.mjs start ... --port P --idle <timeout_min>`.
  - Finish (`close_game`, [gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L381-L399), called in `finally` at [gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L932) and [codex_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/codex_agent.py#L445)): passes `--port <game["port"]>` to `play.mjs stop` and ends only its own `vite_pid` after `same_process` check. Does not touch other runs' games.
- **`dev-nowatch.mjs` ([trainworld/checks/dev-nowatch.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/dev-nowatch.mjs#L1-L22)):** only creates a Vite server with `strictPort: true` and a hashed cache under `%TEMP%\tw-vite-cache`. Does not touch `tw-play` or Chrome.
- **`disk.py` ([trainworld/tools/ops/disk.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/disk.py#L244-L287)):** `transcripts()` only prunes `%TEMP%\claude` (items older than 7 days), `~/.gemini/antigravity-cli`, and `~/.claude*`; `rust()` only prunes `target/.../incremental` (older than 3 days). Never touches `%TEMP%\tw-play` or Chrome profiles.

---

### Rule, Violation, and Simplest Fix

- **Rule that should hold:** One run's game is touched only by that run (and its own `serve` process), and only its own `<port>.json` state file. Read-only lookups (`status`, `pick`) never delete state files.
- **Code breaking it:**
  1. [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L103-L107) (`games()`): deletes any other port's state file in `DIR` when `ours(s.pid)` is false, even during `status` or `do` without `--port`.
  2. [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L96-L101) (`ours()`): treats any PowerShell/CIM failure or empty `CommandLine` (sandboxed user or transient WMI error) as "process is dead/reused", even when `alive(pid)` is `true`.
- **Simplest fix:**
  1. **Make `games()` read-only:** remove `if (s) rmSync(statePath(s.port), { force: true });` from [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L105). Only a port's own `serve` (`shutdown`), `start --port P`, and `stop --port P` should ever remove `statePath(P)`.
  2. **Fix `ours(pid)` ([play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L96-L101)):** if `r.error || r.status !== 0 || !(r.stdout ?? '').trim()` when `alive(pid)` is already `true`, do not treat it as dead/reused (either treat unreadable `CommandLine` conservatively as alive, or check whether `s.ctl` answers on localhost instead of shelling out to WMI).

---

### Could the 30-Minute Idle Stop or Memory Explain It Instead?

- **30-minute idle stop: No.**
  - `open_game` passes `--idle <timeout_min>` ([gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L360-L361)), which was `120` min for `t7264` ([state.json](file:///C:/Users/anita/projects/maps/artifacts/trainworld/codex/agents/t7264-20261220-122048/state.json#L11)), not 30 min.
  - `:6142` started at 12:36:54 ([runner.txt](file:///C:/Users/anita/projects/maps/artifacts/trainworld/codex/agents/t7264-20261220-122048/runner.txt#L15-L16)) and lost its state file ~2 minutes later while `wait.final()` was in flight.
  - An idle stop logs `unused for <N> min` and `stopping` to `%TEMP%\tw-play\<port>.log` ([play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L474), [L324](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L324)).
- **Memory / OOM crash: No.**
  - A Chrome page crash triggers `g.page.on('crash')` ([play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L311)), logging `page crashed` and `stopping` to `<port>.log`.
  - A hard OOM kill of `play.mjs serve` would leave `<port>.json` behind and fail the in-flight `wait.final()` call; instead `wait.final()` succeeded (`ok: true`) after `6142.json` was already deleted.
- **What to read to tell (for `:6199` or any future case):**
  1. `%TEMP%\tw-play\<port>.log` — check for `unused for ... min`, `page crashed`, `stopping`, or `failed:` (for `:6142`, quoted in [codex.jsonl](file:///C:/Users/anita/projects/maps/artifacts/trainworld/codex/agents/t7264-20261220-122048/codex.jsonl#L25), none were present).
  2. Live process list for the `play.mjs serve` PID recorded in `runner.txt` (`play.mjs start: ... pid <PID>`) — if still running after `<port>.json` disappeared, the file was deleted externally (not an exit/crash).
  3. Workers' `codex.jsonl` / `agy.log` around `DIR`'s mtime for any `play.mjs status` or portless `play.mjs` call, especially chained inside a sandboxed PowerShell block.

VERDICT: cause found - trainworld/checks/play.mjs#games
