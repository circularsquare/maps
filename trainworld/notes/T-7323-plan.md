# T-7323 plan: the close check runs one reviewer

Anita, 12-28: "yes extra reviews" (yes to drop both extra reads). Judged on 39 plans: 28% of first reviews still changed the plan (kept only
under 20%), and the reads after a build found no bug the main review missed in the last nine.

1. `close_check.py`: `helium_read` goes, with the pool that starts it, the status line "Helium reads", the lines about them in the builder's
   message and the worker prompt, and any argument only they used. The main review runs as today.
2. `test_close_check.py`: the cases about the reads go; no other expected result changes.
3. The prompt files under artifacts/trainworld/gemini/ stay (not in git); the tally notes/T-7323.md stays as the record.

VERDICT: simplest

## Production files

- `trainworld/tools/close_check.py`
- `trainworld/tools/test_close_check.py`
