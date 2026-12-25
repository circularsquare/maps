# T-7829: no one-way warning between tracks that don't meet

**Call made mid-build, 12-25 14:29 (orchestrator, to t7829):** Reviewed: artifacts/trainworld/review/t7829-T-7829-code-written-20261225142704430213-opus.md. Fix every numbered finding (docs/ui-map.md 564-569 still states the old rule: say what the new R58 says); if you think one is wrong, say why instead. Then the closing checks: the full Rust run (agent_cargo.py test --full), WASM, edit-work.mjs --saves typical, then --saves big, gates. Any step over master in edit-work: report the numbers, don't tune. Changelog item, area track, with --fix, if the tree has none: 'fixed a one-way warning between two single tracks that don't meet'. Report Fate: done.

**Her words, 12-25 afternoon** (save day 70, copy in `artifacts/trainworld/scratch/t7828/`, node 246, pieces 187 and 188): "say i have 2 segments of normal double track. then on the top segment i delete one single track. then on the
bottom segment i delete the other single track. now it has like 2 single track segments that go the opposite direction but odnt actually meet. it says "unusable diverging one way track". we've arleady fixed many cases of false "unusable
diverging one way track" alerts. somehow they iddn't cover this case. this feels like it should be doable in a very simple way... we should come up with a simple general solution."

## Cause, and why the earlier fixes missed it

- The two rails end 4.1 m apart, side by side, and nothing joins them. The game even knows one of them is loose (`loose_track_ends` lists piece 188).
- `compile.rs` `end_unusable` asks "is this end joined to one across, **or is it single one-way track**?" The second half never looks at whether anything is joined. T-6085 excused a joint with track on one side only, T-6141 the
  crossovers; each excused a shape, and the "or" stayed.
- `wasm/lines.rs` (the block at `node_unusable(u) != 0`, in `track_steps`) has the same "or". Only `hop_way` reads it, to say whether an unreachable stop is "one-way track runs the wrong way" or "no track there", so across such a gap it
  gives the wrong one of the two. No line's path goes through it.

## The rule

**A warning needs two track ends that are joined and that no train can go between.** Ends that aren't joined are just track ends.

1. The game already has the one answer to "are these two ends joined, ways aside": `Network::connector(n, &p, &at, true)`, which `compile_node` takes the trains' moves from. It says no for a loose end, reads the stored pairs, and falls
   back to the default joins where there are none.
2. `end_unusable`, `joined_ahead` and the block in `lines.rs` ask it. `one_way_single` goes from the test in both, and `ends_paired` goes.
3. `node_unusable` keeps `one_sided` as its cheap first question, and builds `connector` once per node.

**Rule row R58**, old: "A paired track end or one-way single that no train move uses, either way, at a two-sided non-station node shows the converging or diverging badge."
New, in plain words (she asked for rules without terms, 12-25): "Away from stations, a red warning shows where a track joins others but no train can go between them. Track ends that aren't joined show none."
**Her yes, 12-25:** "i think this rule is fine". "Others" stays plural: where a track splits, it warns only when no train can get from it to any of the tracks it joins.

## Done

- Her day 70 save: no badge at node 246 (piece 188's end is `Join::Loose`, so `connector` says no).
- Her case goes into `t6081_opposite_ways_join_shows_unusable_badge` (R58 has its 5 tests): a double track of two pieces, one track deleted from each on opposite sides, no badge.
- `t3164_one_way_pieces_no_train_can_use`, `t6141_crossovers_show_no_unusable_badge` and the count of 3 badges in `mend_tests.rs` pass unchanged: joined ends that face each other still show it (her 12-10 call).
- Badges on the typical and the big save, before and after: list each one that goes. Each must be two ends that don't meet. If a real one goes, stop and report it.
- No line loses its path on those two saves. Edit time: the same reads per joint, no search; no count needed beyond the brief's.

No strings. Files: `compile.rs#ends_paired`, `#end_unusable`, `#node_unusable`, `#joined_ahead`, `wasm/lines.rs#track_steps`, `docs/track-rules.md`, one test extended. About 45 minutes. The first check failed a home-made join test, `notes/T-7829-check.md`; this is what it asked for.

For the builder, from the second check (`notes/T-7829-check2.md`, pass): take the ports with `self.ports_at(n)`, so a planned branch on built track counts; `end_unusable(n, k)` stays callable (`mend_tests.rs`). `joined_ahead` will now also
see tracks joined by default, which `net/opposed.rs` missed until now.
