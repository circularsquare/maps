# T-6973 diagnosis: A at Leeds Regent St still turns on one track

Save: `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save`
Line: **Line 3** (`id = 2`, `exact = true`), stops: Marcelo Bielsa Way (34) -> Edward St (14) -> Regent St (15, Terminal, `upgrades = 0x1`) -> Edward St (14) -> Marcelo Bielsa Way (34).

## Summary

The router **does not** keep running past Regent St after re-picking. Clicking **any** Regent St platform and then clicking **A** routes Line 3 to arrive from the west (`side 0, place 0`), turn at Anita's west double crossover (leg 29), drop `runs_on` to `(false, false)`, clear `end_turns` to `[]`, and cut the round trip from **682.89 s** to **587.65 s** (-95.25 s, matching the 12-17 probe).

Line 3 still **shows and draws on one track only** (platform 0, no faded mark on platform 1, no alternate polyline or opposing leg 46) because **`TrackApi::terminal_alt_ends`** (`sim/src/track/wasm/crossovers.rs:1455`) skips Regent St (node 15): its scissors lookup **`crossover_on_side_info_net`** (`crossovers.rs:270`) walks with **`pair_on`** (`pair_walk.rs:29`), which calls **`Network::track_partner_inner`** (`net/conns.rs:1501`), and `track_partner_inner` returns `None` when a track has more than 1 partner (`partners.next().is_some()`). At **node 20** (32.33 m west of Regent St's platform, well inside `THROAT_MAX_M = 450.0 m`), 2-track edge `15` fans out onto 4-track edge `33` (`slot 0 -> slots 0, 1`, `slot 1 -> slots 2, 3`), so `pair_on` stops before reaching Anita's west double crossover (legs **29** and **46** between edges `28`, `31`, `27`, at **52.38 m – 110.51 m** west of Regent St, joining **slots 1 and 2** of the 4-track trunk).

## Observed behaviour after each click

All calls use `TrackApi::platform_stop(2, 15, side, place)` (the exact WASM call `clockEdits.ts:462` makes for both platform circles and the `A` circle with `ANY_PLACE = 254`).

| State | Regent St stop (`runs[0].last`, `runs[1][0]`) | Tracks at Regent St (edge 32) | `end_turns` | `runs_on` | `terminal_alt_ends` | Round trip | Regent St `pin=2` faded buttons |
|---|---|---|---|---|---|---|---|
| Initial (loaded) | `side 1, place 1, Pin::Any` / `Auto` | runs past east on `key 0`, reverses past station, stops west on `key 1` | `[21]` | `(true, false)` | `[(1, 34, TrackId(57))]` (no 15) | **682.89 s** | `(side 1, place 1)` only |
| Click `side 0, place 0` | `side 0, place 0, Pinned` / `Auto` | arrives/leaves west on `key 0`, crosses at leg `29` | `[]` | `(false, false)` | `[(1, 34, TrackId(57))]` (no 15) | **587.65 s** | — (`on=1` on `(0,0)`) |
| Click `side 0, place 0` -> **A (side 0)** | `side 0, place 0, Pin::Any` / `Auto` | arrives/leaves west on `key 0`, crosses at leg `29` | `[]` | `(false, false)` | `[(1, 34, TrackId(57))]` (no 15) | **587.65 s** | **`(side 0, place 0)` only** (`(0,1)` is `pin=-1`) |
| Click `side 0, place 1` | `side 0, place 1, Pinned` / `Auto` | arrives west via leg `46` onto `key 1`, leaves west on `key 1` | `[]` | `(false, false)` | `[(1, 34, TrackId(57))]` (no 15) | **591.14 s** | — (`on=1` on `(0,1)`) |
| Click `side 0, place 1` -> **A (side 0)** | `side 0, place 0, Pin::Any` / `Auto` | arrives/leaves west on `key 0`, crosses at leg `29` | `[]` | `(false, false)` | `[(1, 34, TrackId(57))]` (no 15) | **587.65 s** | **`(side 0, place 0)` only** |
| Click `side 1, place 0` | `side 1, place 0, Pinned` / `Auto` | runs past east twice (legs `11`, `9`, `47`) | `[21]` | `(false, false)` | `[(1, 34, TrackId(57))]` (no 15) | **1119.02 s** | — (`on=1` on `(1,0)`) |
| Click `side 1, place 0` -> **A (side 1)** | `side 0, place 0, Pin::Any` / `Auto` | arrives/leaves west on `key 0`, crosses at leg `29` | `[]` | `(false, false)` | `[(1, 34, TrackId(57))]` (no 15) | **587.65 s** | **`(side 0, place 0)` only** |
| Click `side 1, place 1` | `side 1, place 1, Pinned` / `Auto` | same as initial | `[21]` | `(true, false)` | `[(1, 34, TrackId(57))]` (no 15) | **682.89 s** | — (`on=1` on `(1,1)`) |
| Click `side 1, place 1` -> **A (side 1)** | `side 0, place 0, Pin::Any` / `Auto` | arrives/leaves west on `key 0`, crosses at leg `29` | `[]` | `(false, false)` | `[(1, 34, TrackId(57))]` (no 15) | **587.65 s** | **`(side 0, place 0)` only** |

Forced west-crossover turn (`side 0, place 0`, matching the 12-17 probe): **587.65 s** (`587.646 s`), identical to what the router already chooses on **A** (against **682.89 s** / `682.892 s` on the stored pre-T-6902 route).

## Exact cause (trace of `terminal_alt_ends` at Regent St)

After `platform_stop(2, 15, 0, 0)` -> `platform_stop(2, 15, 0, ANY_PLACE)`:
- `upgrades = 0x1` (`TERMINAL`), `end_platform_set(runs, 0, 15) = false`, `capacity::turn_spreads(net, 15, false) = true`. (Capacity already counts 2 turning places at Regent St.)
- `p_arr = (edge 32, key 0, dir 0)`, `p_dep = (edge 32, key 0, dir 1)`, `slot_used = 0`, `slot_alt = 1`.
- `arrival_side` starts at `arr_s = 7.87 m, arr_fwd = false` on edge `32` (`len = 212.92 m`, platform cover `[7.87, 207.87]`).
- Walk west from Regent St's platform:
  1. `edge 32` (2 tracks, `seg = 7.87 m`, `cum = 7.87 m`) -> `node 38` -> `edge 17` (`slots [0, 1]`).
  2. `edge 17` (2 tracks, `seg = 17.46 m`, `cum = 25.33 m`) -> `node 22` -> `edge 15` (`slots [0, 1]`).
  3. `edge 15` (2 tracks, `seg = 7.00 m`, `cum = 32.33 m`) -> **`node 20`** -> `edge 33` (4 tracks):
     - `slot 0` links to `edge 33` `slots 0, 1` (`2` partners).
     - `slot 1` links to `edge 33` `slots 2, 3` (`2` partners).
  4. `crossover_on_side_info_net` (`crossovers.rs:293`) calls `pair_on(net, 15, 0, [0, 1])` (`pair_walk.rs:29`) -> `Network::track_on_past_crossover` (`net/conns.rs:1622`) -> `Network::track_partner_inner` (`net/conns.rs:1501-1508`).
  5. **`track_partner_inner` fails at line 1506 (`partners.next().is_some()`, 2 partners > 1)** and returns `None`.
  6. The walk never reaches `edge 33` (`cum = 44.56 m`), `edge 28` (`cum = 52.38 m`), or Anita's west double crossover at **`node 36` / `edge 31` (`cum = 96.16 m`) / `node 52` / `edge 27` (`cum = 110.51 m`) / `node 35`**, where legs **29** and **46** join **slots 1 and 2** of the 4-track trunk (well inside `THROAT_MAX_M = 450.0 m`).
- Note: `terminal_alt_ends` Step A (`crossovers.rs:1549`) also steps with `pair_on`, and `throat_crossover` / `ensure_terminal_scissors` (`turns.rs:775, 794`) also call `crossover_on_side_info_net` / `Walk::Throat`, so they miss scissors past a 2-to-4 fan for the same reason.
- Note on `Walk::PastJunction` (`pair_walk.rs:71-86`): it cannot be dropped in unchanged here because `connected_pair` requires a unique surviving target for both slots: with `None` both slots keep 2 targets on `edge 33`, and with `Some(&line_path)` Line 3's stored cycle only traverses `(33, key 1)` (it crosses onto `key 2` west of `28`, at leg `29`), so `slot 1`'s targets (`slots 2, 3`) would filter to empty.

## What `docs/track-rules.md` says

Yes — the rules say **both platforms** at Regent St once the end is open on `A`:
- **R93**: A opens a turning end to any platform (from either side, per T-6902).
- **R21** & **R100**: One router picks the quickest full round trip including turnaround (587.65 s at the west crossover beats 682.89 s running past).
- **E30** & **E7**: A turn opened to any platform at a Terminal spreads across every platform track (Regent St is a 2-track Terminal).
- **D2**: A Terminal station gets arrival-side scissors on the arrival track and its partner (Anita's legs 29 and 46 sit 52.4–110.5 m west, well inside R80's `THROAT_MAX_M = 450.0 m`).

## Simplest fix

1. **Let `crossover_on_side_info_net` (and `terminal_alt_ends` Step A) step across a widening fan (e.g. 2-to-4 tracks at node 20):**
   - Keep `pair_on` as the fast path.
   - When `pair_on` returns `None` at a plain joint onto a piece `o` with more tracks (`tracks_into(e, w, s0)` and `tracks_into(e, w, s1)` both hit `(o, ow)`), pick/try the connected track pairs `(sa, sb)` on `(o, ow)` (preferring `sa` on the line's arrival path if given, and adjacent `sb` with `|sa - sb| == 1`, or branching over the small set of `tracks_into` pairs within `THROAT_MAX_M`) and return the walked `(edge, slot_alt)` legs alongside the found crossover so `terminal_alt_ends` Step A draws the exact alternate track across the fan (`edge 32 -> 17 -> 15 -> 33 slot 2 -> 28 slot 2 -> 31 slot 2` + opposing leg `46`).
   - Because `throat_crossover` / `line_scissors` also call `crossover_on_side_info_net`, D2's scissors check will see existing scissors past a fan too.
2. **(Separate, from T-6965):** Pre-T-6902 saves still hold Line 3's old side-1 route (682.89 s) on load until re-picked; if old saves should switch without a manual re-pick, T-6965's one-time load conversion handles that half.
