I didn't write anything to the plan file or open a plan for approval. This is a review, so the report below is the whole result.

# T-7197 review (tree t7197)

**What the change does.** On a constructed station, a new platform added between new tracks now has its sides laid at once. This happens only when a check finds that taking its room moves no built track, so the outer new track moves out straight away. The platform keeps its blueprint flag and its planned sides, so it is still built and charged at Construct. Only the new platform's own sides are laid at once; a side change on an existing built platform still waits for Construct.

- `net.rs:441-464`: `face_valid` now allows laid sides on a blueprint face only when they equal its plan. A new helper, `face_laid`, says whether a platform's sides take room now.
- `net/spread.rs:647-692`: one new function, `lay_blueprint_platforms`, makes the decision. The plan's five readers in the same file use `face_laid`.
- The function is called from `add_station_platform` (`platpic.rs:201`), `edit_platform_edges` (`platpic.rs:313`) and `join_op` (`stations.rs:1181`).

## Findings

**1. PLAN CHANGE. Editing a laid blueprint platform can move built track at an edit that should wait for Construct (important).**
- What happens: `edit_platform_edges` rebuilds a blueprint face from scratch, dropping its laid sides (`platpic.rs:288-289`). It then asks `lay_blueprint_platforms` to lay them again. If that check fails, the platform goes back to no laid sides, and the edit's spread no longer holds its room.
- Why the track can be built: R78 lets Construct build a piece alone (`links.rs:184`, called with no stations). So the track this platform pushed out can be built track by the time of the edit.
- Scenario, from reading the code (not run): add two tracks beside a built station, add platform B between them (the outer track moves out), Construct just the piece, then flip B's edge in the picture toward the original built track. The edit is held, B loses its laid sides, and the now-built outer track moves back about 6 m at once, uncharged.
- A second trigger: a use-only edit on B when any other held side change exists at the station (see finding 2).
- How built platforms differ: the same edit on a built platform keeps its laid sides (`hold(face & FACE_SIDES)`, `platpic.rs:304-305`). `face_valid` (`net.rs:448`) forbids laid sides on a blueprint face that differ from its plan, so the code has no way to keep them. Refusing the edit instead would add a refusal, which the plan rules out.
- Fix: let a blueprint face keep laid sides that differ from its plan, the way a built face does. Then a held edit keeps the old laid sides and only re-lays when the check passes. This changes the `face_valid` rule the plan set.

**2. PLAN CHANGE. The check solves a different spread from the one the edit applies (important).**
- The check runs with `planned: true` (`spread.rs:654`). That reads the planned sides of every platform in the station and its cluster (`spread.rs:873`), including held side changes on built platforms and other blueprint platforms that are still held. The edit then applies the laid solve, which has the blueprint's laid sides plus built platforms' current sides.
- Order matters: if any other held change at the station moves built track, no blueprint platform is laid. Add B and then make a held side change, and B is laid. Make the held change first and then add B, and B is held. Same station, different saved state. With finding 1, a later edit on B then undoes its laying.
- The check doesn't prove the committed edit is safe (plausible, not reproduced): a held side removal could free room on a built track in the planned solve and cancel B's push there. The check passes, but the laid solve still moves that track.
- Fix: test exactly what will be committed. Run the laid solve (`planned: false`) with only the platform being added or edited laid, and compare built tracks' pushes to the stored spread. The held-plan check at `world/ops.rs:457` still guards Construct. This changes the formula the plan specified.

**3. Test gaps (nit).**
- The test covers adding from the picture, the station tool click joining the station, and the case where built track would move. Nothing covers `edit_platform_edges`: a use-only edit on a laid blueprint, the moved no-op check at `platpic.rs:316`, or a failed re-lay.
- Nothing covers Construct of the piece alone while the blueprint platform holds a push. I didn't follow whether that push's price is charged at the piece Construct or at the station Construct.

## Readers of blueprint faces and laid sides (searched all of sim/ and app/)

- **Changed, and correct:**
  - the five `face_laid` readers in `net/spread.rs`
  - `demand.rs:56/109/152`
  - `wedge.rs:813`
  - `platpic.rs:561` (the Construct button and the held marks stay, as the test asserts)
- **Unchanged, and still correct:**
  - `net/stations.rs:50/186/333/360/699/816` and `stops.rs` (trains still don't stop at the platform)
  - `stations.rs:239`, so `station_faces` still leaves it out of what the map draws
  - `upgrade.rs:33/57`, `beside.rs:54`, `swap_face` (keeps the flag)
  - `across.rs:419`, which now reads real sides instead of a guess by slot; that's fine
  - `stations.rs:766` (now leaves laid blueprints alone)
  - `wedge.rs:560/607/669` (read the planned face)
- **app/** doesn't read the face bits; faces reach it through `station_faces` and `station_picture`.
- **Loading saves:** the check at `save.rs:701` accepts the new laid form. Older builds would refuse such a save, which is acceptable under her "saves are a nicety" rule.

## Pricing, undo, rails

- Pricing is unchanged for the tested paths. `pushes_price` (`spread.rs:1849`) doesn't count the price of a push on a still-planned track as built. `spread_split` still goes through `held_price` because `station_planned` still holds. The test pins the quote to master's figure (146.926) and checks that Construct charges exactly that.
- Undo and redo are byte-exact in the test, for both the platform picture and the station tool click.
- No built rail moves at the add or the join (1 mm checks). The exception is the edit path in finding 1.

## Docs

- `docs/track-rules.md`: only R16's Check cell changed, gaining the new test name (now 4 names, under the limit of 5). No rule row was added and no rule text was reworded.
- `docs/track-and-service.md` changed in two places:
  - the `join_op` sentence is reworded to say added platforms get laid sides when no built track moves;
  - "Held until Construct" gains one sentence.
  
  Both match the plan. Once finding 1 is fixed, the new sentence stays true.

## Simplicity

The model is the right one: storing the laid sides once is the simplest record of the room. The fault is that the edit path throws that stored state away and works it out again on every blueprint edit, without the same conditions it was first laid under. Keeping the laid sides through edits, the way built faces do, makes finding 1 disappear and shrinks finding 2. That is a targeted change, not a redo, so this is on the edge rather than "redo simpler".

VERDICT: FAIL. PLAN CHANGE: let a blueprint face keep laid sides that differ from its plan, so a held edit never drops its room (finding 1). PLAN CHANGE: decide the laying with the laid solve that the edit commits, for the edited platform only, not the station-wide planned solve (finding 2).
