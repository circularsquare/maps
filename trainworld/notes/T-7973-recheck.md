**Do not build `notes/T-7973-plan.md` — Landing 3 is already on master.**

### What is on master now (every place in `notes/T-7973-plan.md` is already landed)

- **Production change ([slot_price.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/slot_price.rs#L286-L294)):** The skip beside `left_out` is already in `price_slots`, including the defensive index guard from [T-7973-L3-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7973-L3-check.md#L23) and the cached `OnceCell` lookup (`line_at(b.0)?` at [slot_price.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/slot_price.rs#L213-L214), instead of calling `(slots.line)(b.0)?` directly):
  ```rust
  if let Some((b, ..)) = &mut best {
      if line_at(b.0)? == line {
          b.0 = b.0.min(i);
          continue;
      }
  }
  ```
- **Test ([stop_edit_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_edit_tests.rs#L200-L217)):** `t7618_a_bound_drops_no_winner` already has the exact duplicate-line case (`choose_runs_in` over `&line` vs `&[line.clone(), line]`, asserting `take_search_counts().2 == n1` and pick `Some(0)`).
- **Measurements ([T-7973.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7973.md#L3-L18)):** Landing 3's counts are already recorded (60:5515:1:0 down 239.7 → 193.4 G, -46.3 G; 60:5515:0:3 down 139.8 → 117.4 G, -22.4 G; `edit-work.mjs` unchanged across all 93 steps on typical and big).
- **Stale pointer in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L71-L74):** Line 74 (`Other:`) still points to `notes/T-7973-plan.md with notes/T-7973-L3-check.md`, while line 72 (`Context:`) correctly names **Landing 2 of [T-8655-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8655-plan.md#L32-L40)** as the remaining work for T-7973. (Note also that its dependency `T-8438` has since landed per [ARCHIVE.md](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md#L7), while `T-8655` is still open at [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L498).)

### Is it still worth building / what must be corrected before a builder starts

- **Not worth building:** There is nothing left to build in `notes/T-7973-plan.md`; the code, test, and counts are already in.
- **Before starting a builder for T-7973:** Replace the stale `Other:` link at [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L74) with [T-8655-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8655-plan.md) (Landing 2) and [T-8655-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8655-check.md), and recheck Landing 2 of `T-8655-plan.md` against current master if needed (especially after `T-8438` and the recent `platforms.rs` growth noted at [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L464)).

CHECK: FAIL
