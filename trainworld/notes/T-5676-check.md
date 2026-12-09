VERDICT: simplest
edit time ok
derived state: none
visible: on older saves only, an Auto stop stored off its route moves to the platform trains use, split ends are joined by `share_ends`, and a line still off its route is routed once on load; saves from today's build load unchanged.
gaps: none

Re-check of earlier findings (all three fixed):
- [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1633-L1634) naming `keep_plats`: fixed in [T-5676-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5676-plan.md#L56) and Production files ([T-5676-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5676-plan.md#L113)); grep confirms no other doc or non-note code references remain for `keep_plats` or `plats_now`.
- Gate S wording vs [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L35-L36) refusing `agent_cargo.py --tree`: fixed in [T-5676-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5676-plan.md#L99) (run S in the worker's own tree before and after edits; all six gate commands are allowed).
- `settle_lines` step 3 fetching its own `LineData`: fixed in [T-5676-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5676-plan.md#L39) (`let Some(mut d) = self.net.line_data(l) else { continue };`), and step 3's `&d.runs` argument matches T-5675's [validate.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t5675/trainworld/sim/src/track/net/validate.rs#L400) and [load.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t5675/trainworld/sim/src/track/world/load.rs#L105).

No findings left to fix before launch.
PASS
