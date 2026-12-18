1. **Built doubles: PASS.** On the main sweep, the high-speed "after" row keeps one orange stroke with a continuous white centre from 14.8 to 18.0. Master has slivers at 16.2 and goes solid at 16.4; the tree has neither, and no frame shows touching bands. The ordinary blue and green rows match master. I can't measure a 0.2-zoom width step at thumbnail size (14.8 to 15.0 looks a little heavier, but that is within normal growth). The worker's 0.05-zoom shader test covers that.

2. **Through island: PASS, with one small doubt.** At Friedrichstrasse (`t6900-ob-shared-16.png`, `t6900-ob-train.png`), yellow stays one stroke on both tracks and there are no per-track slivers. The doubt: in `t6900-ob-train.png` at zoom 17, the upper yellow track left of the platform looks a little thinner than the lower one. I'm not sure of this; worth one closer shot. The "island" block on the sheet is the Bunsenstrasse terminal, which is leftover 2 (item 5).

3. **Trains, stations, dark map: PASS.** The train sits on the upper track inside the platform, and strokes stay inside the station boxes. The dark map reads as well as light: the stripe and the platform boxes are clear on the dark background.

4. **Worse than master: yes, at the terminal.** At Bunsenstrasse at 16.5 and 17.0, master is one even, solid orange width through the crossover. The tree draws thin per-track strands, each with its own white stripe, which then step up to a visibly thicker band where they join the double (`t6900-ob-after-island-16.5.png`, around x 640). At 16.0 the two look about the same, with thin strands in both. Nothing else on the sheet is worse than master.

5. **The two leftovers.**
   - **Leeds four-track (leftover 1):** not worse than master, but `t6900-ob-curve-17.png` is her own Leeds stretch near New York Road. It still shows three thin blue lines that become two thick lines at the double, which is her first picture almost exactly. If she goes back to check, she sees her complaint unchanged.
   - **Terminal crossover (leftover 2):** worse than master at 16.5 to 17.0, as in item 4. It also happens at any terminal where both directions share one platform track and a crossover sits in front. That is far more common than four-track pieces. I'd say she would call this more jarring than master.
   - **One cause for both:** a stroke on a single track draws its own full white centre and a thinner colour than one side of the joined double, so every join steps in width. **Simpler model:** draw a high-speed stroke on one track the same as one side of the double (same colour width, white on the inner edge only, or no white). Then joins can't step, and both leftovers go away with no special case for terminals or four-track pieces.

VERDICT: FIX: the terminal crossover at Bunsenstrasse (zoom 16.5 to 17) steps from thin per-track strands to a thicker joined band where master was even; fold it in by drawing high-speed per-track strokes the same as one side of the double, which also fixes the Leeds four-track join (her own picture 1 spot, still unchanged in `t6900-ob-curve-17.png`).
VERDICT: PASS for built doubles across the 14 to 18 sweep, the through island, trains and stations, and the dark map.

Read-only, nothing edited.

**For Anita (to relay)**

Questions
- Hold T-6900 until the terminal crossover and Leeds four-track joins also stop stepping in width? Or land it now with both as follow-ups? I'd hold: the terminal case looks worse than today at zoom 16.5 to 17, and Leeds still shows your first picture.

Check
- Friedrichstrasse at zoom 17, left of the platform (`C:\Users\anita\projects\maps\artifacts\trainworld\review\t6900-ob-train.png`): the upper yellow track may be drawn thinner than the lower one. Ask the worker for one closer shot.
