"""Historical configurations reproduce rollouts recorded from the code before the shared-task changes.

S6 (traffic) episode 1 differs between two runs of the SAME code (pre-existing traffic nondeterminism, seen on commit
aadaca0 as well), so only its episode spec, observation size and ending are compared.
"""
import json
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import legacy_rollout as lr  # noqa: E402

LOOSE = {("S6/HS/", 1)}


class LegacyRollouts(unittest.TestCase):
    def test_against_golden(self):
        with open(lr.GOLDEN) as f:
            golden = json.load(f)
        now = json.loads(json.dumps(lr.run_all()))
        self.assertEqual(sorted(now), sorted(golden))
        for key, episodes in golden.items():
            for i, old in enumerate(episodes):
                new, where = now[key][i], f"{key} episode {i}"
                self.assertEqual((new["spec"], new["obs_dim"]), (old["spec"], old["obs_dim"]), where)
                if (key, i) in LOOSE:
                    self.assertEqual(new["done"]["success"], old["done"]["success"], where)
                    continue
                self.assertEqual((new["done"], new["hold"]), (old["done"], old["hold"]), where)
                for field in ("obs0", "rewards", "obs_sum"):
                    np.testing.assert_allclose(new[field], old[field], atol=1e-5, err_msg=f"{where} {field}")


if __name__ == "__main__":
    unittest.main()
