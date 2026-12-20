# T-7298 plan

**Call made mid-build, 12-20 16:56 (orchestrator, to t7298):** Fix it on the check's side only (how t5453-split-balance.mjs loads or resolves the app's .ts modules, as other checks that import app code do); don't edit demandCache.ts, which another tree holds.

