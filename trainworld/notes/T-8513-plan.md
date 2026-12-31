# T-8513 plan

**Call made mid-build, 12-30 23:24 (orchestrator, to t8513):** One addition: in the Region achievements window the tick for other games is a raw browser checkbox. Use the Check of ui/widgets.tsx, as Settings does, and show it in a picture.

**Call made mid-build, 12-30 23:32 (orchestrator, to t8513):** Cores are scarce tonight: if your game is still waiting for 3 cores, start it again with --cores 1; your pictures need no trips. Stop it as soon as you have them.

**Call made mid-build, 12-30 23:33 (orchestrator, answering t8513's question 1):** Stay queued, I can't change the host. Finish all that needs no game meanwhile. The same goes for any other wait on cores tonight: no need to ask. Question: "Hosted :6163 still queued place 2 for 3. play.mjs reload ignores --cores, only start takes it, and brief forbids starting a Vite. Can you switch the hosted game to 1, or should I stay queued? I would stay queued unless you can change the host."

**Call made mid-build, 12-30 23:43 (orchestrator, to t8513):** Looked at all four pictures: the five colors, the name and the buttons are right. Two last mends in this map, both windows. 1. Water is still too strong: Anita asked for it paler and closer to the land. In light, take the middle between today's water and the land (about #d1dde2 beside land #e3e3e0); in dark, move it about a third of the way towards the dark land. It must still read as water beside None yet. 2. Region borders run across the lakes and the sea, and as a loose ring along the coast. Draw them before the water, so water covers them; the hovered region's outline and the marks stay on top. Then one new light picture and one dark one of the same view, final-light.png and final-dark.png, typecheck and gates, and report done.

**Call made mid-build, 12-30 23:46 (orchestrator, answering t8513's question 1):** You're right, there is no outline: keep the hover tag as it is, add nothing, just the two mends. Question: "Both windows currently show a hover name tag via regionAt and dataset.tip. There is no hover outline in regionMap.ts. Should I preserve that hover behavior and just move ordinary borders under water, or add a new hover outline? I would preserve the hover tag as is since you asked for just the two mends."

