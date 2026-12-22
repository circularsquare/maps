# T-5902: achievements wait for final figures

No plan was written before the build (filed as a small gate). Approved by the orchestrator, 12-22, after the review (artifacts/trainworld/review/t5902-T-5902-final-20261222132418353968-neon.md, FIX 1, 2):
- `finalDay` also waits on `demandHeld`, so an edit made while paused with "Recalculate trips while paused" off earns no trip or money step.
- Profits are cleared only when trips stop being final, the game changes or it is a sandbox; the answer keeps the result, hour and inputs it was for, and the clock isn't asked again while those match.
- The `pastFares` query stays: `today` hands back the earlier answer while it works through new riders.
