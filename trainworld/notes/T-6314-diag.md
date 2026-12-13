# T-6314 diagnosis: NoRoomToSpread { node: 2 } placing the second island (read-only, 12-13)

Lines are in .tw-trees/t6314, trainworld/sim/src/track/; nothing was built or run. Everything past spread.rs:826 is the same as master.

**Premise.** The test's shape is the player's case, and it is the plan's "What the player will see": an island on a double drawn beside (and jogged around) a spread island station. So this is not (a). It is a real fault, but in neither of the two places the brief suspected. `lane_shifts` gives the numbers I2 says, and the bundle rule merges the right lanes. The refusal comes from a third reader the plan's table left out: the branch test in `room_out`.

**Evidence.**
- Lanes at the click, at their laid positions: [17, 13, 2, -2] (f at 15, its 3 m jog included; e at 0). Every lane has a face. middle = (17 - 2) / 2 = 7.5, so the middle gap is the 11 m gap between the doubles, which has no strip (deficit 4 - 11 = -7, so shift 0). Shifts come out [+6, 0, 0, -6] (spread.rs:811-824). The old cumulative loop gives the same numbers, so I2 is not the cause.
- In spread_group, the lane on the piece that is not the group's own piece (f's outer track, +6; or e's outer track if the group starts on f) gets `beside` = (e's way, gap = 15 m at the platforms) (spread.rs:1137-1154). room_out then stops hard where that piece's distance to e changes by more than `LANE_PARALLEL_M` = 1 m (spread.rs:1519-1533).
- f's jog is the old 3 m S, starting at the platform end (beside.rs:226-260). Read with each arc's radius r = v²/A_LAT (about 1,795 m at 160 km/h), the jog passes 1 m at about 60 m. Room = 60 - SPREAD_CLEAR_M 20 = 40 m. The least S for 6 m is s_len(6, S_LEAST_V 40 km/h) = about 52 m. `fit_room` returns None, so NoRoomToSpread (spread.rs:1178). Node 2 is the first station's anchor, the joined station's `spread_node`, which fits.
- On master, f is not in the run (11 m > 8.5 m). The island on f spreads f 3/3 inside its own piece, the group's own piece, so `beside` is None and nothing meets the jog. Master places it, as a separate station: the original bug. On master the branch test never saw a jogged piece, so this is a new reader of I1 and not a regression in old shapes.

**Which it is:** (b), a real fault. room_out's branch test assumes every lane beside the station runs parallel over the S. I1 now admits bundled pieces whose jog is by design a parting of up to the old push.

**Next change (not a rerun).** In spread_group (spread.rs:1137), give `beside: None` to a lane whose piece shares a bundle with `e`. A bundle member lies beside the station track by construction (route.rs `beside_bundle`), so it cannot be a branch. Read the bundle through one shared helper (for example `Network::same_bundle(a, b)`), used by both `lane_gap_max` and spread_group, so the rule has one copy. spread_clear still checks clearance. Keep the test as it is. Then expect step 5 (a third double, jogged by the new push) to pass the same way.

**Side note for the orchestrator (not the cause).** Splitting from the middle of the faced lanes puts the first island's push on its outer track only (+3/-3 becomes 0/-6), so both of e's S-curves are relaid, while the 11 m middle gap has room left over. A 3/3 split per island would leave e as it is, which fits track-rules' "existing rails staying put". This is a design call, not part of this fix.
