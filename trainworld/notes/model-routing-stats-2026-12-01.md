# Opus vs Gemini Neon — Web & Local Trainworld Data (2026-12-01)

## 1. Web Consensus (Claude Opus vs Gemini 3.1 Pro / 4 Neon)
- **Architecture, deep debugging & multi-file invariant refactors:** Opus leads SWE-bench & Terminal-Bench autonomy, holding cross-file invariants/types and tracing subtle state bugs; Gemini's huge context sees whole repos at once but can drift on deep refactors without tight specs.
- **Adversarial code review:** Opus catches more subtle micro-logic, race, and state-sync bugs; Gemini excels at broad macro scans.
- **UI/CSS & well-scoped tooling/implementation:** Gemini Neon matches/rivals Opus on crisply scoped coding, runs faster and 50–75% cheaper, and excels at visual/UI iteration; Opus edges ahead on tricky frontend state and first-pass polish.

## 2. Local Trainworld Empirical Stats
Sources: `notes/agent-tokens.jsonl` (n=1,644 Claude runs), `artifacts/trainworld/gemini/agents` (n=375 runs / 233 finished tasks), `artifacts/trainworld/claude-reviews/` (n=40 Gemini trees).

### Gemini Neon Medium (214 tasks, 347 runs, median 18 min)
- Overall: **68% 1-shot**, **29% fix/retry**, **9% timeout/fail** (5 timeouts).
- By kind (1-shot / fix-retry / median min):
  - `tooling` (n=39): **82%** / 15% / 6 min
  - `ui` (n=49): **78%** / 18% / 14 min
  - `sim` (n=96): **65%** / 34% / 30 min (5 timeouts)
  - `logic` (n=14): **50%** / 50% / 10 min
  - `design/audit` (n=12): **50%** / 50% / 8 min
  - `saves` (n=4): **0%** / 50% / 34 min

### Gemini Neon High (10 done + 5 running, 20 runs, median 40 min)
- Overall: **60% 1-shot**, **30% fix/retry**, **20% timeout** (`sim` 33% 1-shot n=6, `ui` 50% n=2).

### Claude Sonnet & Opus (local historical baseline)
- **Sonnet** (887 agents, 440 tasks; median 125k tok, 12.4 min, 3% compacted): **88% 1-agent** (`logic` 101k/7m, `tooling` 123k/14m, `saves` 124k/16m, `ui` 130k/10m, `sim` 144k/20m).
- **Opus** (748 agents, 413 tasks; median 402k tok, 46.8 min, 61% compacted; routed hardest/multi-stage tasks): **58% 1-agent** (`design/audit` 370k/19m, `sim` 411k/52m, `logic` 423k/51m, `saves` 480k/58m).

### Claude Adversarial Reviews of Gemini Trees (`claude-reviews/`, n=40)
- **35 FAIL / 5 PASS (87.5% FAIL)** — ~30 caught real save, sim, routing, or UI bugs that passed local unit tests; ~5 were dirty-JSON hygiene.

## 3. Practical Routing Takeaway
- **Best on Neon Medium:** `tooling` (82% 1-shot, 6m), `ui`/CSS (78% 1-shot, 14m), and well-specified implementation slices.
- **Best on Opus (or paired with Opus review):** `saves` (0% 1-shot on Neon, 87.5% review catch rate), tricky `logic`/state machines, root-cause architecture audits, and adversarial reviews.
