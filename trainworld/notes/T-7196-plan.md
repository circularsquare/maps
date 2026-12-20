# T-7196 plan

**Call made mid-build, 12-19 21:47 (orchestrator, to t7196):** Heads-up: t7186 and t7191 also change app/src/i18n/context.json and en.json and are landing now. Before you report, run node trainworld/checks/agent-tree.mjs rebase t7196; on a conflict keep both sides' keys and run agent-tree.mjs continue t7196.

**Call made mid-build, 12-19 21:53 (orchestrator, answering t7196's question 1):** The cores are held by a landing's full Rust tests and an NYC figure run, both finishing within about 15 minutes. Retry once then (a long wait is fine); if it still can't get cores, report without the screenshot and say so, and I'll have it taken at landing. Question: "T-7196 hosted game still had old code. Three play.mjs reload nyc attempts timed out waiting for 3 free cores (60,170,170 seconds). Can you free the cores or advise? I prefer retrying once free to get the required screenshot."

