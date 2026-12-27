# T-8047 plan

**Call made mid-build, 12-27 14:23 (orchestrator, to t8047):** A corrected copy that passes on tree t7937 is C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7937/loadfail-fixed.mjs. Take its idea, not its text: its pattern for the import request got garbled in an edit and works by luck. Two changes matter: a request whose address has the query ?import (or &import) is let through before anything is cut, and the second page.goto takes GAME_NAVIGATION like the first. Keep the import from './lib.mjs'. Still show it passing on master's code, and failing once with the retry switched off.

