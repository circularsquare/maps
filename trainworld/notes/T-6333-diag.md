# T-6333 diagnosis: stop rule 1 on Korea day 1737 (read only, 12-13)

Sources: the worker's notes in tree t6333 (untracked notes/T-6333.md, "Korea and stop rule 1"), the tree's own diff
(net/cycle.rs, cycle_tests.rs only; compared against 48a85ad7, the same sim tree as its base), the review, track-rules.md.

**1. The premise.** Stop rule 1 assumed both builds search the same network with uncapped searches, so any cost change
means the new bound overestimates; neither holds: master capped 408 searches, and the tree mends seven lines that master
left stopped or on legacy ends, so the tree's final network has crossovers (new cuts on shared pieces) that master's lacks.

**2. The 25 lines.**
- (a) Capped on master, known from the notes: 60, 105, 158, 160 (all their candidate passes capped; they ran on legacy
  ends). A changed cost here is the task's goal. 60/158/160 rose 2-6 s (crossover turns where master had zero-delay
  v0.4 turns); 105 is point 3.
- (b0) Same cycle, track re-cut, 15 lines: 3, 8, 31, 35, 81, 82, 88, 92, 107, 109, 113, 114, 115, 137, 144. Every delta
  is a sum of two quanta, A = +0.000775759 s and B = -0.000031966 s: 31/35/82/114/115/137 = 2A, 3/8/88/107/144 = B,
  81/109 = 2A+B, 92 = A, 113 = 5A. Unrelated lines sharing exact quanta is two shared pieces whose part time moved by
  a hair (a crossover cut on them: R7 refits on the 1 mm grid), not search order. Neither a fault nor a tie.
- (b?) Unknown, 6 lines in twin pairs: 77/83 +14.73 s, 80/116 -15.44 s (116 = 80 + 2A, so they share the re-cut piece
  too), 99/106 -883.9 s. A drop cannot come from a lower bound on the same graph unless master capped, so 80/116 and
  99/106 are capped-on-master or a new crossover nearby (99/106 look like a new cheaper turn). **77/83 rising is the
  only pattern that could be a real fault** (bound too high on an uncapped search) or a slower piece after a re-cut.
- Missing: per line and pass, whether the search capped, and per-hop run times; and above all a comparison on one graph.
- Cheapest probe (one Korea load, about 3 min, tree only): a temporary flag in `HopBounds` that restores master's
  `passage_m / v_top` aim; after load, for each running line call `route_cycle_search` with the old and the new aim on
  the same loaded network and print line, cost, settled, capped for each, plus per-hop times for any line whose costs
  differ. Same graph removes the network difference; old-aim "capped" stands in for capped-on-master. Pass: every line
  where neither search capped has equal cost (a different cycle at equal cost is a tie, fine). Second choice, weaker:
  the same print in both builds (the worker's 48a85ad7 setup), which still compares different networks.

**3. Line 105** (18,244 -> 32,489 s). Master's existing-track search capped, the line went to mend, its candidate
passes capped too, so it fell back to v0.4 turns at 6702 and 306, which cost no added time. The tree's existing-track
search closes (76,081, 187,222 and 193,642 settled, the last two near the 200,000 cap), so the line never enters the
mend list. Without a crossover at either end, the cheapest existing-track cycle runs on to a far crossover or reversal
and back at both ends, about 7,100 s each. With three uncapped closes and the bound shown admissible (review), this is
the cheapest cycle on existing track; it is not a sign of pruning. D6 makes v0.4 turning a fallback for "lines without
crossover space", never a priced option, so it should not win against a real cycle however much cheaper it looks. But
it is probably not the cheapest cycle the rules allow: D1 lays a new crossover where it saves more than 20 s, and no
candidate search ran for 105 on the tree (only E searches in its counts), because load mends only lines that do not run.

**4. Next (no identical rerun).** (i) Replace stop rule 1's cross-build cost diff with the same-graph probe above; land
if it passes, with 77/83's hop named either way. (ii) In the same load, print `propose_cycle` for 105 on the tree's
network: if a crossover cycle saves more than 20 s and fits, file a follow-up (outside T-6333) so a line coming off
legacy ends gets D1's candidate search at load even when existing track closes; players would otherwise see line 105
need nearly twice the trains after the update. Also good news to note: line 79 (not a target) left the stopped list.
