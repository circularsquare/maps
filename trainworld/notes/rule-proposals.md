# Rule proposals

Rule changes proposed by agents, reviews and orchestrators (not ones Anita asked for outright, which are made at once). One heading per day; Anita accepts or strikes the day's list in one go, and the orchestrator applies what she accepts and deletes the day. docs/orchestrator.md "Her standing calls".

## 2026-12-08
- (Fable task-sizing review, artifacts/trainworld/review/task-sizing-fable-2026-12-08.md) Mark each task "mechanical" or "rule change" when it is filed; a rule change is priced as two runs (build, then fix), and two runs count as on budget. One word in the task, no tooling.
- (same) No design calls mid-run: a worker that meets what its plan didn't cover (more than about 10 failing tests, or a need for a fallback) stops and writes down the causes, which go to a short design round, not to the orchestrator's own judgement. Applies to every rule-change stage.
- (same) Before each rule-change stage, a short test-only stage moves the tests it will trip onto the shared test layouts, or lists which tests are expected to change and why.
- (same) Rule-change stages go to Opus, mechanical stages to Neon. Conflicts with her 12-08 17:35 setting (Neon builds all track rework); put to her plainly by maps-96.
