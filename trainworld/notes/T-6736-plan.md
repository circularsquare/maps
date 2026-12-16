# T-6736 plan

**Call made mid-build, 12-16 11:09 (orchestrator, answering t6736's question 1):** Yes, capacity/fill.rs: move the progressive fill methods there unchanged as one job, sides stays in capacity.rs, same Capacity::fill API and the two-pass rule. Not limits.rs. Name the new file in your report. Question: "Source gates reject capacity.rs growing from 2188 to 2202 lines. I would move the progressive fill methods unchanged into capacity/fill.rs as one self-contained job, keeping sides in capacity.rs and the same Capacity::fill API and two-pass rule. Alternative is moving them into capacity/limits.rs alongside the unrelated line index cache. OK to use capacity/fill.rs?"

