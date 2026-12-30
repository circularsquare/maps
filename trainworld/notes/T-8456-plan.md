# T-8456 plan

**Call made mid-build, 12-30 11:15 (orchestrator, to t8456):** One addition, same fault, same step: trainworld/checks/lib/landing-checks.mjs (or wherever finish runs typecheck and gates for an app/ change; T-8448's tree only touches removal) loads the app config too when app/ changed, by the same one call your build step uses, so there is one way to ask 'does the config load'. It must take seconds; say how many. No other check is added.

