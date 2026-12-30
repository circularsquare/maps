**Faults**
1. **No test fails if a run stops releasing its cores.** `release_cores` is now called in one place for all three runners (`gemini_agent.py:917`). Every full-run test replaces it with a mock and never checks the call: `test_claude_agent.py:442, 564, 606`, `test_codex_agent.py:255, 290, 338, 406, 467, 517, 625`, `test_gemini_agent.py:905, 1076`. If that line were lost, all tests would pass, and an orchestrator would see finished workers' claims still held in `cores.py list`.
   - Fix: in the three new tests, assert one `release_cores` call with the tree name. Also check that `pid` equals `os.getpid()`, and check the saved `account` and `effort` values. Today only the key names are checked (`test_claude_agent.py:456`, `test_codex_agent.py:294`, `test_gemini_agent.py:1106`).

**Notes, no change needed**
- **(1) Order:** nothing is lost or done twice. These moved:
  - Codex closes extra games after releasing cores and listing changed files (`codex_agent.py:442-443`), as planned. `before_end_job` has normally closed them already.
  - Gemini writes `steps.txt` before `report.md`.
  - Claude and Codex now run `migrate_count` on resume, which does nothing unless the state has the old field.
- **(1) Endings:** the time limit, a dead worker and Codex's exit 3 are unchanged. A question still unanswered at the end is counted in the footer as before, and a resume sets its files aside. No new test covers that ending.
- **(2) Resume:** `hook` is set after the resume branch. `trial`, `account` and `effort` are set only on fresh runs, so a resume keeps the old values. Old state files load, and inbox `kind`, `session` and `agent_id` are the same (Gemini's session already defaulted to "gemini").
- **(3) Landing:** running workers keep the code they loaded, and an old runner file works with the new `gemini_agent.py`. The bad mix is a new `claude_agent.py` or `codex_agent.py` with the old `gemini_agent.py`: it stops with AttributeError at `open_run`, before state or log is written.
  - An orchestrator would see "started", then no inbox report. A new run is missing from `list`; a resumed one keeps its old status. The error is only in `runner-console.txt`.
  - The window is brief and any change across these files has it, so don't start or resume a runner during this landing.
- **(4) Other tests:** the new ones do check behavior: failed status, same session, one inbox record, an answered question, migrated messages, kept `changed` and `trial`.
- **(5) Simpler:** yes. There is one open, one close and no old path left beside them. One leftover: `import win_pin as win_pin` (`claude_agent.py:54`) is there only for test patches; patch `gemini_agent.win_pin` and drop it.

From reading only; I ran nothing.
VERDICT: FIX 1
