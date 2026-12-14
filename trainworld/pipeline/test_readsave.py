"""T-3973: readsave reads a TWT7 body of level 9, where a track with a purpose (varint bits 2-3 = 1) carries its line set's
place after the varint, before its joins, and keeps its place in the bytes after it."""
import unittest

import readsave


def u(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def i(n):
    return u((n << 1) ^ (n >> 63))


def body(level, tracks_of_edges, joined=False, pairs=u(0)):
    """Two nodes 10 m apart, no stations or platforms, one line set of lines 0 and 1 (from level 8), then one piece per
    entry of tracks_of_edges, each a list of (varint, extra bytes after it) tracks."""
    b = bytearray(u(level) + u(0) + u(0))
    b += u(2) + i(0) + i(0) + i(0) + u(0) + i(10000) + i(0) + i(0) + u(0)
    b += u(0) + u(0)
    b += u(1) + u(2) + u(0) + u(1) if level >= 8 else u(0)
    b += u(len(tracks_of_edges))
    for tracks in tracks_of_edges:
        b += i(0) + i(1) + u(1 | (1 << 8 if joined else 0)) + u(len(tracks))
        for v, after in tracks:
            b += u(v) + after
        b += u(0)  # no PIs
    if level >= readsave.CONNS_BODY_LEVEL:
        b += pairs
    return bytes(b)


PURPOSE = 3 | 1 << 2  # runs both ways, purpose 1: its set's place follows


class Level8(unittest.TestCase):
    def read(self, data):
        r = readsave.R(data, 0)
        nodes, edges, level = readsave._twt7_body(r)
        self.assertEqual(r.o, len(data), "the body is read to its end")
        return nodes, edges, level

    def test_a_track_with_a_purpose_keeps_the_bytes_in_step(self):
        # a purpose on the first piece's first track, then a second piece that would read wrong if it were out of step
        data = body(9, [[(PURPOSE, u(0)), (3, b"")], [(3, b""), (PURPOSE, u(0))]])
        nodes, edges, level = self.read(data)
        self.assertEqual((level, len(nodes), [e["tracks"] for e in edges]), (9, 2, [2, 2]))
        self.assertTrue(all(e["built"] for e in edges))

    def test_the_set_comes_before_the_joins(self):
        data = body(9, [[(PURPOSE, u(0) + u(0)), (3, u(0))]], joined=True)
        _, edges, _ = self.read(data)
        self.assertEqual(edges[0]["tracks"], 2)

    def test_track_end_ids_and_pairs_are_read_past(self):
        # body level 8 (T-4826): a linked end has no link number, an id sits after the joins (its bit 8 or 9), the nodes'
        # pairs follow the pieces; a purpose (bits 2-3 of the way word) comes before the joins and does not meet them
        ids = 1 << readsave.CONNS_ID_BIT | 1 << (readsave.CONNS_ID_BIT + 1) | 1 << 6
        pairs = u(1) + u(0) + u(2) + u(5) + u(6) + u(7) + u(8)
        data = body(9, [[(PURPOSE, u(0) + u(ids) + u(11) + u(12)), (3, u(0))]], joined=True, pairs=pairs)
        _, edges, _ = self.read(data)
        self.assertEqual(edges[0]["tracks"], 2)

    def test_purposes_and_fifths_in_one_body_level_10_save(self):
        # T-4754 on T-3973: body level 10 holds both, so a purpose reads past the same way and a level is in fifths
        data = body(10, [[(PURPOSE, u(0)), (3, b"")]])
        nodes, edges, level = self.read(data)
        self.assertEqual((level, edges[0]["tracks"], nodes[0]["level"]), (10, 2, 0))

    def test_a_save_with_no_purposes_reads_as_before(self):
        for level in (7, 8, 9, 10):
            _, edges, got = self.read(body(level, [[(3, b""), (3, b"")]]))
            self.assertEqual((got, edges[0]["tracks"]), (level, 2))

    def test_stored_ways_and_openings_leave_track_end_ids_in_step(self):
        for level, joins in [(13, [1 << 10, 0]), (14, [0, 1 << 10, 0]), (15, [3 << 11, 0])]:
            with self.subTest(level=level):
                tracks = [(1, u(j | 1 << readsave.CONNS_ID_BIT) + u(k)) for k, j in enumerate(joins, 1)]
                _, edges, got = self.read(body(level, [tracks, [(3, u(0))]], joined=True))
                self.assertEqual((got, [e["tracks"] for e in edges]), (level, [len(joins), 1]))

    def test_a_newer_body_level_is_refused(self):
        with self.assertRaises(AssertionError):
            self.read(body(readsave.MAX_BODY_LEVEL + 1, [[(3, b"")]]))


if __name__ == "__main__":
    unittest.main()
