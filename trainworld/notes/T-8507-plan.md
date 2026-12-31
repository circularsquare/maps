# T-8507: the travel time map darkens with time

**Call made mid-build, 12-30 22:46 (orchestrator, to t8507):** Anita picked C, with a new scale: read the top of C:/Users/anita/projects/maps/trainworld/notes/T-8507-plan.md (committed on master) and build that. Her words: 'its a lot of pink. i think we should just start the logarithmic scaling earlier so that the light purple is like ~ 2 hours'. The endpoints and marks in travelState.test.ts change with the scale: approved, list old and new. The managed game with 3 cores is fine again. Two pictures: the same New York view as before (final-near.png), and one zoomed out until trips of 4 hours and more show, with the scale in view (final-far.png). Look at both, then typecheck, gates, report with Fate done.

## Her pick, and a new scale (Anita, 12-30 22:4x; this wins over the text below)
"ok it looks better but its a lot of pink. i think we should just start the logarithmic scaling earlier so that the light purple is like ~ 2 hours. this can just push out the scale so that the last color is like way longer than 10h. also i think C looks the best."

- **C's colors.**
- **One curve from the start, no straight part:** place on the scale = 9 x ln(1 + hours) / ln(25), so the last color is 24 hours. Violet (b893f7) comes at 2 hours, green at about 26 minutes, blue at 1 hour, pink at just over 3 hours, orange at 5. Longer trips keep the last color.
- **Labels on the scale:** 0, 30min, 1h, 2h, 4h, 8h, 24h. If they touch, drop 30min.
- **The near colors look dull** because the dark ground shows through the picture: raise the picture's opacity (now 221 of 255) or lighten what is under it, so green, blue and violet are as clear as on master. Say which.
- The rule stays: from violet on, darker evenly with time. Land without an answer and water stay darkest.

**Call made mid-build, 12-30 22:34 (orchestrator, answering t8507's question 1):** Yes: use the managed game as provided, 3 cores are fine for the one New York run with nyc.save, and sleep it right after the pictures. Take all three versions in that one run (swap the color table between shots), the pin in Queens as in her picture. Pan or zoom so land without an answer, water and the far end of the scale are all in view. Question: "The hosted game reports 3 cores in play.mjs status, brief requests 2 and reload cannot change cores. May I use the managed game as provided for the one NYC run with data/packs/real/nyc.save to match her screenshot? I would use it and sleep immediately after pictures."

Orchestrator, 2026-12-30. Anita picked color map B on 12-30; it is on 8800 as T-8482. Her words on New York (pin in Queens; her picture: `C:\Users\anita\AppData\Local\Temp\claude\dce1fefcc1d43aef\534ff867-24ec-43dd-9a94-5d1cef45a40b\images\13.webp`): "i think for travel time map the dark yellow orange/yellow color is quie ugly. hm. maybe we make it lighter and mroe gradually darken. also i feel like the gray should be much darker, and the water should maybe be darkened too so that we keep liek dark = inaccessible."

## Rule

**The farther away, the darker, with no step back to a lighter color; what can't be reached is darkest of all: land without an answer, and water.**

- Near the pin stays as in B (green, blue, violet, pink). Change B from about an hour on, where it goes to brown and dark yellow: a lighter, warmer color there, then darker evenly to the end of the scale (ten hours). Lightness falls steadily from one hour on; no olive, no mustard.
- Land with no answer (now mid gray) becomes much darker than the scale's end. Water is darkened too while the travel time map is on, and stays recognisable as water. Both only in this view; the map goes back when it closes. Light and dark theme.
- White roads, line colors, station dots and names stay readable on the dark parts. If the white roads shout on dark land, dim them in this view only.
- The scale at the bottom left uses the same color table as the map (one source). Its mark for the hovered time stays visible on the dark end.

## Pictures to choose from

She chooses by looking. Three versions of the far end (for example a. pink to peach to red-brown to near black, b. pink to rose to plum to near black, c. pink to orange to deep red to near black), each on the same view as her picture, New York with the pin in Queens, light theme, 1500 px wide, the scale in view. Save as `artifacts/trainworld/scratch/t8507/far-a.png`, `far-b.png`, `far-c.png`. Put your pick in the code and report with Fate "left: her pick".

## Production files

- `trainworld/app/src/map/travelTime.ts`
- `trainworld/docs/ui-demand-views.md` "Travel time to here"
- wherever T-8482's color table, the scale's component and its styles live (name them in the report)

No new strings. No changelog item: the travel time map is new in 0.6. Typecheck, gates, the game run for the pictures.
