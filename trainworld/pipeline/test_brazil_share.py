"""Brazilian jobs across two rows and addresses outside both."""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brazil  # noqa: E402


class BrazilShare(unittest.TestCase):
    def test_split_and_outside_only_keys(self):
        for cells, fraction in [([0, -1, -1], .7), ([-1, 0, -1], .3)]:
            shares = brazil._share([1, 1, 2], [7, 3, 10], cells, [1, 2])
            self.assertEqual(shares.groupby("k").w.sum().to_dict(), {1: 1, 2: 1})
            self.assertEqual(shares[shares.c >= 0].set_index("k").w.to_dict(), {1: fraction})

    def test_outside_cep_cannot_fall_back_to_its_prefix(self):
        mun = 510001
        addresses = dict(mun=np.full(3, mun), cep=np.array([1000, 1000, 1001]),
                         work=np.array([7, 3, 0]), all=np.array([7, 3, 10]), h3=np.arange(3, dtype=np.uint64))
        jobs = dict(mun=np.full(6, mun), cep=np.array([1000, 1001, 1002, 2000, 0, 0]),
                    kind=np.array([brazil.KIND_AT_CEP] * 4 + [brazil.KIND_PUBLIC, brazil.KIND_AWAY]),
                    jobs=np.full(6, 100.0))
        tracts = pd.DataFrame(dict(CD_SETOR=[str(mun) + "0"], geometry=[None]))
        with mock.patch.object(brazil, "plan_setores", return_value=tracts), \
                mock.patch.object(brazil.england, "cell_units", return_value=(np.array([0]), {})), \
                mock.patch.object(brazil, "rais_ceps", return_value=jobs), \
                mock.patch.object(brazil, "cnefe_cells", return_value=addresses), \
                mock.patch.object(brazil, "state_rates", return_value={51: dict(public=1, pnad=.5)}), \
                mock.patch.object(brazil, "_cell_index", side_effect=[[0, -1, -1], [-1, 0, -1]]):
            for fraction in (.7, .3):
                out, _ = brazil.plan_jobs("row", None, dict(lat=[0], lon=[0], pop=[0]), [1], [])
                # Three private keys use work addresses. Half of all addresses lie outside both rows.
                self.assertAlmostEqual(out[0], fraction * (300 + 200 / 2))
