# T-6788 plan

**Call made mid-build, 12-17 03:35 (orchestrator, to t6788):** Go ahead with your proposed fix: the batch trial is the one pricing authority for every successful Construct quote, itemized from the same changes, and the partial reconciliation in money.rs for moves and held station plans goes (one path, not a third case). First write a Rust test that reproduces the gap (quote != charge after one blueprint piece is built), show it fails on master, then fix. Stop at Code written (filtered test passes, agent_cargo.py check clean) and report: money gets a review before the full suite. Then I'll resume you for agent_cargo.py test --full and one NYC game run showing quote = charge.

