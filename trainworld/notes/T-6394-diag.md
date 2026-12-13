# T-6394 diag: t6183 case A fails (read only, 12-13)

**Verdict: (c).** The parting is real by the plan's own predicate and the old S does bend back, but part 2 removes the
bend by moving rails the edit didn't touch, which R3 and the precedence forbid. The plan's own test 2 asks for the
same move that t6183 forbids.

**Premise the failed run assumed:** the plan's part 2 step 1 ("the sharp partings of t6183 and t6197 land here,
unchanged"): master's S on an already laid leaving track would pass the "moves only outward" check, so no track laid
before the parting existed would ever be held.

**Observation that tests it:**
- Case A: quad, platforms end at 1,000 m, j at 1,040 m. d1 carries slots 0,1 on one to one (R66, not a parting), and
  master lays the station's S onto d1. Drawing d2 for slots 2,3 makes j a parting (`parts_at(e1, b)`: d1 and d2).
- Got exactly 6 m (the full push) at 1,010 m. That is part 2's hold (`hold = at`, the S starts at j). The cap loop can
  only shorten an S, which would give less than 5.972, never 6. So `outward_length(..., 0.0, push.l[side])` rejected
  master's S on d1: the rail does dip past j. Step 1's premise is false for a 60/600 parting.
- The move is not 28 mm. From 5.972156 at 10 m, the S is about 207 m long (radius about 1,800 m), so holding to j
  moves slot 0 on e1 by about 0.45 m at j, and re-lays the first ~250 m of d1. The player only drew d2.
- Rules: R3 lets a station move its own rails "spreading its tracks for platforms". R8 re-works the spread on a carry,
  but d2's carry is for slots 2,3. Moving slots 0,1 to remove a dip is a looks reason (precedence 4) against existing
  rails staying put (2). So (b) doesn't hold.
- So the line that misbehaves is net/spread.rs `spread_group`,
  `if let Some(j) = part.filter(|&j| !open[side] && way[j].at < stop.dist())` (and part 1's
  `stop = Stop::Hard(way[j].at)` has the same gap whenever room fits). Neither excludes a side whose leaving leg already
  carries this station's stored push. The deeper cause is that `parts_at` is a node-wide test: one track's S now depends
  on whether another track was drawn later.
- The plan's test 2 has the same order as case A (station, then the first single, then the second) and passes only
  because the first single's laid rail moves when the second is drawn. Test 2 and t6183 can't both hold under R3.

**What the worker changes next (needs the orchestrator's yes; no expectation edited):**
1. Part 1 and part 2 skip a side whose leaving leg (`way[j].piece`, that slot's key) already holds a push of this
   station in `stored_spread(owner)`. That track keeps master's S. Only tracks reaching the parting in this edit, or a
   spread worked out fresh (platforms or track count), get the close-up or the hold. t6183, t6115 and t6197 are then
   unchanged by construction.
2. Test 2 then can't hold for the first single. It should assert the outward rule only for the single drawn while j
   already parts, plus a fresh re-spread (platform edit) with both singles there. Or the plan picks order-free, which
   means changing R3, R8 or t6183, and that is Anita's call. Ask Anita only if the orchestrator wants the first single
   in Nanjing's order fixed too.
3. Small things found on the way: `way = long` is assigned even when `outward_length` returns None (harmless, since
   `pushed_legs` stops at its reach, but it is a second walk for nothing). `parted` is reset at each step, so it means
   "entered across a parting", as the plan says.
