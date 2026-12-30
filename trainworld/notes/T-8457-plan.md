# T-8457 plan

**Call made mid-build, 12-30 11:18 (orchestrator, answering t8457's question 1):** Keep the light default for both: the opening follows only the stored choice, exactly as ui.ts reads it. My brief was wrong to assume a system check; following the system would change the game for new players, which Anita wasn't asked. Question: "T-8457: ui.ts initializes light whenever saved.shade is absent. There is no system preference check in the game. Should I make both the opening and game follow system dark when unset as brief assumes, or preserve the current light default for both? I recommend system when unset to match brief, retaining all explicit choices."

**Call made mid-build, 12-30 11:29 (orchestrator, to t8457):** Review notes/T-8457-review.md, fault 1: the browser's bar colour stays as it was at the start when the player switches theme or shade. Mend it in ui.ts's effect that sets data-theme and data-shade: set the meta theme-color to the page background there for both shades, and see whether page-start.js can then do without a case of its own. Fault 2 isn't worth code: only the game writes that key. Typecheck, no new pictures, report.

