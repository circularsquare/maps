# T-8197 plan

**Call made mid-build, 12-28 16:38 (orchestrator, to t8197):** Anita, 12-28: 'if we can hold things on uprpose then we shouldnt use that as a metric to drop the target.' So make sure of it, with a test: a finished task whose row has an open {waits:} or {after:} never counts, nor one whose newest report says work is left; only finished, reviewed work that could land right now does. Today's case as the test: 9 shown as waiting, 4 held for world data, 1 waiting for its next part, 4 ready: the target stays 6.

