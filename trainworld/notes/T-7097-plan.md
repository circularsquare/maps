# T-7097 plan

**Call made mid-build, 12-19 04:57 (orchestrator, to t7097):** Review findings: artifacts/trainworld/claude-reviews/t7097-code.md (FAIL, two remaining readers of l.stops: the station and complex hover tags in map/networkTips.ts, and the complex waiting counts in game/complexLive.ts complexNow). Move both onto the same station-lines index (linesAtMap / runsOf) so way-back-only lines show there too; also look at its two nits. Then typecheck, gates (--change fix), one game run showing the hover tag lists the way-back-only line, and report.

