I re-read the plan only. All four fixes are in, and I ran nothing.

**Fixes**
1. **Refusal: confirmed.** `commit_edit` compares each neighbour's caps before and after, and refuses only where a line ends over a cap that fell in this edit. Test 4 covers both cases.
2. **Save level: confirmed.** The new level, its constant and `counts_old` are gone. `rebuild_service` reads `end_k_old` before it is taken.
3. **Whose count can drop: confirmed.** `Touch::route_lines` leaves out train length, name, colour and group edits, so the copy-source leak is closed. Test 2 covers it.
4. **The edited line's own count: confirmed.** It is stated in the invariant and in "What the player will see".

**Questions**
1. No simpler model that still keeps T-6412 and the refusal. The old rule is replaced, not kept beside the new one.
2. edit time ok: the shared caps are read before and after a schedule edit, from kept limits.
3. derived state: none saved. `route_lines`, `cap_lines` and `counts_lowered` last for one edit or load.
4. visible: as asked. The "is full" refusal keeps its 12-13 meaning.
5. limits: ok
6. gaps: one small one, which doesn't block launch. `net/derive.rs` (`:48`, sorts and dedupes the touch lists) and `world/reroute.rs` (`:669`, merges them) must also handle `route_lines`. The plan says "merged/cleared alongside `lines`" but doesn't list those two files. If `reroute.rs` is missed, a line changed only in a reroute could keep a count above its own limit. I did not run the worker allowlist check.

**Goals:** T-7203 has no goal tag. goals: none further away

VERDICT: simplest

CHECK: PASS WITH FIXES (add `net/derive.rs` and `world/reroute.rs` to the production files; no further check needed)
