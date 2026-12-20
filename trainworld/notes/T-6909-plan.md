# T-6909: no plan; close it as done by T-6998 landing 2

Written 12-20 against master 75f0dad4c. Read only; nothing run.

## Why no plan
- T-6998's plan (notes/T-6998-plan.md, landing 2) says "Closes T-6909". That landing is on master (6296d7fc9, 12-18):
  Traffic view close in now draws on the Line view stroke, one width rule for both views, with every view difference
  named in `VIEW_DIFFERENCES` (app/src/map/strokeWidth.ts) and held there by the parity loop and tag check in
  strokeWidth.test.ts. Its archive line: "Traffic close in matches Line view (visual PASS)". T-6909 was left open by
  mistake.
- The pale riders band was settled as unchanged (a-2026-12-17-72). Her 12-17 words on it: "i dont know what a riders
  band is. ive never seen one." and "i dont see a band?" on her own Traffic screenshot close in.

## What is left, and why it is not worth a task
- The band is drawn per stroke (rendererShaders.ts `trafficBand`, lane mode 1). A one-stroke double gets one band under
  both tracks. Where the sim still sends one stroke per track, each track gets its own band. That happens on a double with
  one track still planned, on a double pushed wider than one stroke covers (T-7147), and on two singles side by side.
- It shows only for quiet lines whose riders width is narrower than 4 m on screen (about z17 and closer): two thin pale
  edges, one per track, instead of one pale band. Busier lines' two bands overlap and look like one band.
- She has never noticed the band itself, so a player would not notice this difference either. Changing it would mean
  telling a lone stroke whether it has a neighbour track (new per-stroke data) for a look nobody has seen.

## Suggested close
`tasks.py done T-6909 --outcome "done by T-6998 landing 2 (Traffic close in on the Line stroke); the pale band under
per-track strokes stays per track, a look she has never seen (a-2026-12-17-72)"`. No code, no en.json change.
