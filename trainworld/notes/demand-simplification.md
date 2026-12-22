# Demand simplification (line demand-simplification, her 12-09)

Her 12-09: "could we possibly simplify demand code in terms of like having separate casing in many places for commutes vs everday vs whatever?" then "lets organize this copied code stuff as a 'demand simplification' line. not sure if it should take priority tbh."

Sources: Fable review artifacts/trainworld/review/demand-casework-fable-2026-12-09.md, Carbon review artifacts/trainworld/review/demand-casework-carbon-2026-12-09.md (AGREE WITH CHANGES; its order and corrections win).

Order (Carbon's): T-5990 purpose table, T-5991 in-zone mode choice, T-5992 cross-line pair choice, T-5993 one tally layout, T-5994 cross-line outing draw shared. Dropped: splitting "into town" outings into their own purposes (LANES = 8 limit, more samples), site-anchored airports and attractions (visitor flip, coarse collapse onto 8 cells), one solve lifecycle (last, low payoff).

Bugs found on the way (each fixed inside its task):
- Trip explorer (trip.rs pair_choice, everyday_choice) has no ferry fans, so it can show shares the solver didn't assign (T-5991).
- Cross-line outings' walk share: the market inverted a share the tenth was already off, overstating rail on walks over 800 m. Fixed in T-5992: `Params::walk_for_no_rail` divides the tenth out, and commutes and outings across a line choose through `LineTrip::rail_share`.
- cross.rs feeds raw leisure_jobs into social, skipping everyday.rs's attraction-staff subtraction (T-5994; a market rebuild ships it).
- Not drift: cross-line trips skipping the walking rule is decided (DECISIONS.md:244, T-4721).
