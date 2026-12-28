# T-7754 plan: close

By reading master and tree t7795. Nothing was run.

**Proposal: close.** No player has a fault from how a charge is split between regions today, and every simpler way found so far puts some charges in the wrong region.

Today the clock thread books a charge, the page compares its network before and after that edit, and posts the split back.

**1. The sim can't say it.**
- Passages, bus roads and BRT lanes are one lump in its costs (`other_cost_parts`).
- Some charges are a price quoted before the edit (`EditPrice::Fixed`).
- It has no region outlines.

**2. The clock thread can't say it from its own network either.** It has one since T-5494, but rebuilds it only when a state goes to the page, and quick edits share one state (`goesAhead`, clockFollowUpOrder.ts:150). So the network before and after one edit isn't there:
- Track in one city and a station upgrade in another within one state: `chargeShares` looks at stations and upgrades only when no track was built, so the upgrade goes to the first city.
- Two upgrades of $5M and $50M count alike, so each city gets half of both.
- An edit undone before the state goes leaves no difference, so its charge gets no region.

The page gets these right for an edit whose map patch it was sent, because it lays each patch by itself.

**3. Putting that right costs more than it saves.** The clock thread would have to keep a network per edit, which is the matching this task wanted to delete, moved to the thread that answers clicks. Other parts need more code too: the line shares are worked out after the trip figures come in, so trains bought while a save loads would get no region until then, and a new line's number has to be passed along by itself.

**Smallest safe part:** none worth a landing. Two small faults on master are left as they are:
- Crossovers paid for as the game saves on leaving (`finalizeBeforeSave`, clock.worker.ts:667) are booked under no region. The total over all cities is right.
- Two paid edits in one state that sent no map patch share one split on the page too.

**Open it again** if a player reports a region's construction figure as wrong, or once the sim keeps an itemized bill for every edit (today only Construct all's trial has one, net/costs.rs `ConstructionBill`). With a place on each row of that bill, the first idea works.
