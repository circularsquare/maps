"""Japan census meshes on reclaimed land."""
import unittest

import numpy as np
from shapely.geometry import box

import japan


class JapanReclaim(unittest.TestCase):
    def test_mesh_inside_share_on_reclaimed_coast(self):
        code = int(japan.mesh_of(35.55, 139.78))
        lat, lon = japan.mesh_sw(code)
        # Reclaimed strip on the west 32% of the mesh; mesh centre is in the sea
        boundary = box(lon, lat, lon + 0.002, lat + 1 / 240)
        n03_elsewhere = box(lon - 0.01, lat, lon - 0.005, lat + 1 / 240)
        s = japan.mesh_inside_share(np.array([code]), boundary, n03_elsewhere)
        self.assertAlmostEqual(float(s[0]), 1.0, places=6)
        # With a neighbouring prefecture covering the east 36% of the mesh, share splits evenly
        neighbour = box(lon + 0.004, lat, lon + 1 / 160, lat + 1 / 240)
        s2 = japan.mesh_inside_share(np.array([code]), boundary, neighbour)
        self.assertAlmostEqual(float(s2[0]), 0.5, places=6)

if __name__ == "__main__":
    unittest.main()
