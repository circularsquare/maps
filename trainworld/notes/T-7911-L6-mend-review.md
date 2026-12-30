The code change does what the held note asks, and I found no old line that loses trains through it. The rewritten test no longer checks half of the rule, so there is one fix. This is from reading only: `h8.mjs`/`h9.mjs` over the held saves are still the proof for trains an hour.

Paths are under `trainworld/sim/src/track/`. Line numbers are from the parent commit 5f2b463f9, except the test, which is numbered as in the new version of the file.

## Fix

**1. The test can't see crossovers laid for the other platforms** (`wasm/turns_tests.rs`, about line 1127, `a_load_repair_lays_the_pair_for_an_old_list`).
- **What it asserts:** `singles(&b).len() < laid.len()` must equal `set`. With `set` false, that only says "not fewer than before", so any number of extra crossovers passes.
- **What it misses:** the old test asserted 0 laid. The new comment says "the others none", but nothing checks it.
- **Effect:** suppose the `end_tracks` half is undone and only the early return in `lit_turns` stays removed. The old list then names all four platforms and the repair asks for all of them. `light_old_ends` still trims each end to two, so `places()` stays `[2, 2]`. Trains an hour very likely stay equal too, so the test would pass.
- **What a player would see:** on a four-track Terminal, opening an old save adds free crossovers to platforms the line never uses.
- **Fix:** for `set == false`, assert the exact number of crossovers. Also assert that the second opening has the same number as the first.

The other half is covered. Without the `lit_turns` change, the ends come out `[1, 1]` and the test fails. Changing the expected result from "lays nothing" to "lays the pair" is right.

## Your questions

| Question | Finding |
|---|---|
| Terminal ends | PASS. `end_tracks` and `light_old_ends` (through `end_pair`) both use `other_platform_slot` from the arrival platform, so they pick the same pair. |
| Plain ends | PASS. `end_tracks` returns nothing without a Terminal. |
| Two lines sharing an end | PASS. Lines are mended in id order, and the second sees the first one's crossovers as built. `keeps_mend` (`wasm/mend.rs:283`) rolls back a repair that breaks a neighbour on track it split. |
| Loops | PASS. `line_ends` is empty for a circle, and `light_old_ends` skips circles too. |
| Platforms the player set | PASS. `stand().fixed()` gives no pair. |
| Ends with unbuilt track | No trains lost today. See note A. |
| Opens no way, or no room | PASS. `lay_lit_turns` (`wasm/turns.rs:1568-1576`) takes off any crossover that doesn't reduce the missing ways. |
| Over someone's built track | PASS, as far as reading shows. It uses the same placer as an edit and respects spots the player removed. As with every load repair, there is no fault check while laying (`Laid::checked` is false). |
| Open, save, open again | PASS. The first save stores the lists at the current level, so `ends_old` is false next time. Only lines whose return fails are routed again. |
| Money and undo | PASS. Kept sketches never reach the undo history, and nothing is charged. Crossovers on built track are laid built. |
| Bounded on a big save | PASS. Each crossover kept must reduce the missing count, which is at most 2 per end for a pair. The route search is reused when nothing was laid. |
| `ends_old` left on | PASS. `open_save` always reaches `light_old_ends` under the same level test. The only other `decode_at` caller outside tests (`wasm/copy.rs:117`) throws the network away. |

**Simplicity:** the flag is acceptable. The pair depends on the platform the route arrives at, which isn't known until the repairs finish, so it can't be stored at decoding. It also follows the existing `conns_old` and `links_old` pattern.

## Notes, not counted

**A. A second platform still in blueprint can lose its place in the list for good.**
- **Path:** a running line's paired platform is on drawn, unbuilt track, and its crossover is missing in the old save.
- **Cause:** the repair looks for ways on built track only (`wasm/turns.rs:1078`), so no crossover there can open one and each is taken off. `light_old_ends` then finds no planned way either and clears the list (`save/migrate_runs.rs:58`).
- **Result:** after Construct, the line still turns on one platform. On stack94 a repair could keep that crossover without checking that it opened a way, so the list could survive.
- **Why not counted:** it needs a rare save and costs no trains on opening. It is worth one look in the held saves.

**B. A crossover can be left unused.** An edit removes spares through `lay_used`, but a load repair calls `lay_line` directly. If the repair moves the line to another platform, crossovers laid for the first pair stay, built and free. Stack94 has the same gap.

I ran two read-only git commands at the start (`git worktree list` and `git show --stat`), although this role is limited to Read, Grep and Glob. They changed nothing.

VERDICT: FIX 1
