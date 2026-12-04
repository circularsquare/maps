"""A game save's network bytes (the track model's own save), for Rust tests that load a real save.

    python trainworld/checks/save_net.py <game.save> <out file>
    python trainworld/checks/save_net.py --level <game.save>

A .save is gzip of "TWG1", a u32 header length, the JSON header, then the network (saveFile.ts).
--level prints the header's save level (empty for a save from before levels), so a test can load at the save's own level.
"""
import gzip
import json
import struct
import sys

level = sys.argv[1] == '--level'
src = sys.argv[2] if level else sys.argv[1]
b = gzip.decompress(open(src, 'rb').read())
assert b[:4] == b'TWG1', 'not a game save'
n = struct.unpack('<I', b[4:8])[0]
if level:
    print(json.loads(b[8:8 + n]).get('level', ''))
else:
    open(sys.argv[2], 'wb').write(b[8 + n:])
