# T-6967, what's left: a high speed line draws like a regular line, plus a white stripe per stroke

Her words, 12-18 ~11:10, with two screenshots (artifacts/trainworld/review/t6967-her-hsr-balloon.png: a yellow high
speed line, single track, entering a double-platform station, Line view, zoomed in; t6967-her-hsr-vs-regular.png: the
same beside a purple regular line doing the same thing):

"one thing i really dont like is how currently on 6967 if we have a single track line that enters a double platform
station, in "line" view, the line's visual thickness balloons like more than 2x. i think it should look like two strokes
in this situation, i thikn when very zoomed in we kinda just want it to look the same as a regular track, except each
stroke gets a center white stroke with it. liek i think the zoomed in look, these can look identical except the high
speed one gets a white stripe. i think the zoomed out look looks fine."

Earlier the same day: "treat the line and its white center stroke as a unit and theyer just drawn as if theyre like one
stroke"; "i want the white center to remain like 1/3 the width of the line as displayed always".

So the model: zoomed in, a high speed line has exactly a regular line's geometry and widths (how it splits into two
strokes at a double platform, how its tracks part, how wide each stroke is); the only difference is that each of its
strokes carries a white centre stripe, a third of that stroke's width. Zoomed out stays as it looks now.

Also open from T-6967's visual reviews (artifacts/trainworld/claude-reviews/t6967-visual3.md): white lost where a ribbon's
tracks part (Berlin and Leeds Traffic z16.4), white lost inside thin station-box ribbons (Swan St z14-15.8), an extra white
strip in the Swan St box at z17.6+. The model above should remove these by deleting the high speed line's own width and
parting rules, not by patching each.
