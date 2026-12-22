# T-7328 plan

**Call made mid-build, 12-21 03:54 (orchestrator, to t7328):** Review findings: artifacts/trainworld/review/t7328-opus-review.md. Check each against the code, then fix finding 1 (a ported change lost silently on rebase --skip; it must land with its own test) and small fixes 2, 3 and 4. Also do the three test-speed points in its section 'Tests: correct, but the file is too slow' without checking less. Have the plain-continue stop message say it brings back a file master deleted. Keep the --take-deleted flag. Then report with the closing steps.

