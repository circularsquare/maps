# T-8134 plan: the landing reads Windows' program list whatever its text

**Call made mid-build, 12-28 08:05 (orchestrator, to t8134):** Proved well, thank you. Finish the family in this same tree, since it's one fault: the other readers that parse a process list as JSON get the same UTF-8 (no BOM) output. In checks/agent-tree.mjs, stopTreeProcesses and windowsProcesses share one place for it (a constant or one small function that runs a PowerShell query and parses it), no second copy; in Python, tools/ops/restart_serve.py serve_pids and run_report.py kill_tree (decode as utf-8 there too). What each of these stops must not change: same matching, by process id. Don't run restart_serve.py or kill_tree for real; read the list only. The plain-text readers (handoff.py, play-state.mjs) stay as they are. Run remove.test.mjs, chain.test.mjs once, the Python files' own tests if any, gates. Fate: done.

`windowsProcesses` (checks/agent-tree.mjs) reads PowerShell's output as UTF-8, but Windows PowerShell writes it in the console's old
character set. On 12-28 a landing was refused on broken JSON and the next read was fine, so some program's command line broke it.
Probable cause, not proven: a curly quote in a command line comes out as a plain one and ends the JSON string early.

- Set `[Console]::OutputEncoding=[Text.Encoding]::UTF8;` before the query. Nothing else changes: no retry, no fallback.
- Prove it: start one harmless process of your own (node with a timer) whose command line holds curly double quotes and an accented
  letter, call `windowsProcesses` before and after the change, then stop that process by its id. If the old code reads it fine, the
  cause is another one: stop and report what the broken text would have to be.
- If another file in checks/ or tools/ reads a process list the same way, name it in the report; fix it only if it is the same line.

VERDICT: simplest

## Production files
- `trainworld/checks/agent-tree.mjs#windowsProcesses`
