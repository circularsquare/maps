# T-6697 plan

**Call made mid-build, 12-15 20:10 (orchestrator, answering t6697's question 1):** Agreed: leave both timing pairs to a builder and don't run master's copy here. Build L2, run the unit tests and gates, and report. Keep the tree cold for the builder: no named agent_cargo.py test runs after your Cargo.toml edit beyond what the unit tests need. Question: "L2 requires master --tree t6697 first for the cold pair. L1 notes say only orchestrator can run master. Should I try master after tests and gates and stop on refusal, or leave both pairs to a builder without attempting master here? I recommend leaving both pairs to the builder to keep the tree cold and the session comparable."

