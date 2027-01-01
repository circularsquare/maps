# T-8639: undoing a stop keeps the line's own choice of trains

Found by T-8637's builder (notes/T-8637.md, "Undo of stop 2"). App only, small.

- Today: two stops on high-speed track make a high-speed line. After undoing the second stop the line is an ordinary train line
  again, but the line tool still remembers high speed (`newLine.type`). The next click then sees "ordinary" where it expected
  "high speed", takes that for the player's own pick, and the line stays ordinary on high-speed track.
- Change: after an undo or a redo that changes the stops of the line being drawn, the line tool reads the line's type again
  (`noteFast(id)` in lineTool.ts), as it does after a click. No other rule changes: a type the player picked by hand stays
  theirs, also after an undo.
- Proof: a unit test beside the line tool's own, with the three cases (undo the second stop, then click again on high-speed
  track: high speed; redo: high speed; picked by hand, undo, click: stays as picked), failing first on the old code; then the
  same by hand in the game, in New York as T-8637 did.
- Starts once T-8637 is on master.

## Production files
- trainworld/app/src/map/lineTool.ts
