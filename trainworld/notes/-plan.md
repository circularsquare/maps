# : the travel time map darkens with time

Orchestrator, 2026-12-30. Anita picked color map B on 12-30; it lands on 8800 as T-8482. Her words on New York (pin in Queens, picture `C:\Users\anita\AppData\Local\Temp\claude\dce1fefcc1d43aef\534ff867-24ec-43dd-9a94-5d1cef45a40b\images\13.webp`): "i think for travel time map the dark yellow orange/yellow color is quie ugly. hm. maybe we make it lighter and mroe gradually darken. also i feel like the gray should be much darker, and the water should maybe be darkened too so that we keep liek dark = inaccessible."

## Rule

**The farther away, the darker, with no step back to a lighter color; what can't be reached is darkest of all: land without an answer first, water after it.**

- Near the pin stays as in B (green, blue, violet, pink): she likes it. Change B from about an hour on, where it goes to brown and dark yellow: a lighter, warmer color there, then darker evenly to the end of the scale (ten hours). Lightness falls steadily from one hour on; no olive, no mustard.
- Land with no answer (now mid gray) becomes much darker than the scale's end. Water is darkened too while the travel time map is on, and stays recognisable as water. Both only in this view; the map goes back when it closes. Light and dark theme.
- White roads, line colors, station dots and names must stay readable on the dark parts. If the white roads shout on dark land, dim them in this view only.
- The scale at the bottom left uses the same color table as the map (one source). Check its mark for the hovered time on the dark end.

## First step: pictures to choose from

She chooses by looking. Before finishing: three versions of the far end (for example a. pink to peach to red-brown to near black, b. pink to rose to plum to near black, c. pink to orange to deep red to near black), each on the same view as her picture, New York with the pin in Queens, light theme, 1500 px wide, with the scale in view. Save as `artifacts/trainworld/scratch//far-a.png`, `far-b.png`, `far-c.png`. Put your pick in the code, report the three with Fate "left: her pick".

## Production files

- `trainworld/app/src/map/travelTime.ts` and wherever the color table of T-8482 lives (one place)
- the scale's component and its styles
- `trainworld/docs/ui-demand-views.md` "Travel time to here"

No new strings. No changelog item: the travel time map is new in 0.6. Typecheck, gates, the game run for the pictures.
