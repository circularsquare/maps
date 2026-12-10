"""Redraw one Indian state's sub-district lines in asia1m's 'adm' layer from helper1m's units.

Kept so the 2026-11-22 J&K command still works; the tool is now redraw_adm.py (target `india`),
which also does Pakistan. Same arguments, same output:

Run from maps/:  python asia1m/redraw_india_adm.py --state 01 --prefix asia1m/jk
            or:  python asia1m/redraw_adm.py india --state 01 --prefix asia1m/jk
"""
import sys

import redraw_adm

if __name__ == "__main__":
    redraw_adm.main(["india"] + sys.argv[1:])
