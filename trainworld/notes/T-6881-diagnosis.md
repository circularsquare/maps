# T-6881 diagnosis (d6881, 2026-12-17)

## Premise the failed run assumed

With node ports made growable `Vec`s (`MAX_PORTS`, `Issue::TooManyPorts` and the u8 port bitmasks removed), an
eight-track station's end node takes an inlet single on every track (9 piece ends) and each inlet compiles a move
with its station track.

## What the code says

- No port limit is left in `sim/src`: no `MAX_PORTS`, no `TooManyPorts`, no `[_; MAX_PORTS]` array, no `u8`
  port index or `1 << port` mask. Greps over `track/` for `MAX_PORTS|TooManyPorts`, `port...: u8`, `1 << ...port`,
  `u8::MAX`, `as u8` on `port_count`/`Ports.n`, and `[...; 8]` found nothing port-related (the `[_; 8]` hits are
  demand SIMD lanes, diagram rings, save blocks and turn marks).
- Readers checked: `Ports::{add,remove}` (Vec insert/remove keep the two tail slots), `ports_at` (clones and
  writes `end[real]`, `end[real+1]`, always in bounds since the Vecs hold `n + 2`), `port_count` (u16),
  `compiled_port_side` (reads `node_ports[n].side[ix]`, ix at most `n + 1`, in bounds), `port_links` (iterates to
  `port_count`, reads `side[j]`, in bounds), `connector_with` (sorted `Vec<(u16, u16)>` pairs, `binary_search`),
  `auto_rank`, `store_joins`, `settle_old_joins`, `build_node_tracks`, `derive_node` (all sized `vec![_; p.n]`).
- Run 3's own output already passed the part that tests the premise: all 8 draws returned 0 issues,
  `port_count(end) == 9`, `node_ports[end].n == 9`, and all 8 `moves_from` checks.
- The failure is line 101 of `sim/src/track/wasm/conns_tests.rs`:
  `a.add_station(10, far, ...)`. `station_at` (`wasm/stations.rs`) treats `kind == 1` as a node station and any
  other kind but 4 as an edge station, so kind 10 looks for edge `far` and refuses `NoSuchEdge { edge: far }`.
  The panic `NoSuchEdge { edge: 10 }` means `far == 10`. Line 103 then hard-codes the station id as `10`.

## Rerun with temporary prints

Temporarily, line 101 was changed to `add_station(1, far, ...)` and line 103's stops to `&[far, st]`, with prints
added (all reverted afterwards). There were 2 `agent_cargo.py test` calls: the first did not compile (a borrow in my
print) and ran no test, the second ran it. From `sim/target/agent-test.log`:

```
D6881 far=10 at=(-1201.585,-126.09) ports_at_far=1 st=2 next_line=0
D6881 after add_station: platform_len(far)=120 is_station(far)=true
D6881 set_line r=0 issues= running=true
test track::wasm::tests::conns_tests::t6881_an_eight_track_station_takes_an_inlet_on_every_track ... ok
```

So `far` is the inlet's open end at about x = -1200 (a bare node with 1 port). A node station builds there, and a
line from it to S routes and runs. The whole test passes.

## What the next run should change

Only the test, two lines in `sim/src/track/wasm/conns_tests.rs`:

- line 101: `a.add_station(10, far, fx, fy, 120, "Inlet8".into())` -> `a.add_station(1, far, fx, fy, 120, "Inlet8".into())`
- line 103: `a.set_line_with_trains(1, &[10, st], ...)` -> `a.set_line_with_trains(1, &[far, st], ...)` (the hard-coded 10
  only matched `far` by chance)

No sim code changes. The builder's own read (a typo in the test) is right, but its proposed fix is not enough on its
own: line 103's hard-coded `10` should become `far` too.
