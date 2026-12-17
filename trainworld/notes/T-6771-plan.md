# T-6771 plan

**Call made mid-build, 12-17 01:35 (orchestrator, to t6771):** Neon review: artifacts/trainworld/gemini/t6771-review.md, FIX - 2 findings: the G shortcut (addAllPassedSelected) bypasses queueStopEdit, so G mixed with clicks can drop stops and a double G pushes two undo steps; and turned lines still make N undo steps for one click and capture a stale 'turned'. Route both through the same queued edit, so one click or one G is one undo step. Then typecheck, one game run showing both, gates, and report.

