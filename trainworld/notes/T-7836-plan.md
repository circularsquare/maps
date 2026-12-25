# T-7836: a detour test tour for Anita, on real player saves

Anita, 12-25: "its hard for me personally to test this detour stuff cuz idk ow to make some of these heavily interlined situations that players make. i imagine its also hard for u to test this stuff ... maybe u walk me through how to do this."

**What she gets:** one plain text file with 5 or 6 stops, each a few minutes, that she can do on 8800 without building anything herself; then one small setup she can build by hand in Sandbox to see how a detour comes about.

Each stop has: the save's full path (a copy in one folder, names like `1-hong-kong.save`), the line's name as the panel shows it, the place to search or fly to, what to click, what she should see, and what would be wrong. Everyday words only: no node ids, track rule numbers or our terms (docs/orchestrator.md, "Rule wording she approves is plain").

**Cases to choose from** (all real, all measured): the 26 detours in notes/T-7681-plan.md (table "Of the 26 lines") and notes/T-7681-plan-1.md; the one-way station cases in notes/T-7764-plan.md (Hong Kong 610; St Petersburg trams 14, 16, 28, 29, 33; St Petersburg 60 and 62; Boston 50). Paths by id: artifacts/trainworld/scratch/t7491/saves.json. Wanted, one of each:
1. a long detour with no ring, the line view says both distances (T-7681)
2. a long detour with a ring where one switch would fix it: draw the crossover there, construct it, the detour goes (T-7681)
3. two one-way stations on separate tracks: one click adds one, the second click the other (T-7764)
4. a one-way station no train passes: tag only, line drawn after the click (T-7764, if Anita says yes)
5. a saved line with an old detour that must open unchanged (T-7764)
6. a line trains lost to full track, given back when another line is thinned out (T-7739)

**The hand-made setup:** the fewest clicks in Sandbox that give two lines sharing double track where one has to go far to turn or change tracks. Found by doing it in the game, then done a second time from the written steps alone.

**Two passes.** Now, on the 8800 of commit bdac198c4 (T-7681 and T-7764 are not in it): choose the cases, find names and places, check each save opens and the line looks as described today, find and repeat the hand-made setup. When an 8800 has the new work: walk every step again, correct what she should see, screenshots.
Files: only `artifacts/trainworld/review/detour-tour/` (tour.txt, saves/, pictures). Player saves stay on this computer, player names out of the text.
