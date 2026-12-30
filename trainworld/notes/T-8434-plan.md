# T-8434 plan: a brief says the plan's own counts are allowed

**Rule.** The budget limits game runs and timed benchmarks. A count, node test or Rust test the plan names is always within it, and a plan's named number of game runs wins over the row's.

**Steps**
1. In tools/brief.py, where the budget text is written: one sentence that says the rule above, once, for all kinds. Look at how the text reads as a whole and take out whatever now contradicts it ('no other measuring', 'nothing adds to it').
2. The same in trainworld/CLAUDE.md's 'Testing and measuring budget', in as few words: its 'nothing adds to it' becomes 'only the plan adds to it'. Keep that file no longer than it is.
3. The worker instructions that tell a builder to stop when plan and brief disagree: this case is no disagreement. Say it where that sentence stands.

**Proof.** The test of brief.py's text, extended by one case. No game run. About 15 minutes.

Budget: tooling

## Production files

- `trainworld/tools/brief.py`
- `trainworld/tools/test_brief.py`
- `trainworld/CLAUDE.md`
