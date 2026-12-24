import unittest
import numpy as np
from scripts.bold.joint_step import choose,GRID


class JointTest(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(GRID,(0.,.0015,.003,.0045,.006,.009))

    def test_average(self):
        x=np.zeros((7,6))
        self.assertEqual(choose(x),5)
        x[:,2]=1.
        x[0,0]=6.
        self.assertEqual(choose(x),2)
        x[0,0]=8.
        self.assertEqual(choose(x),0)
        x[0,0]=np.nan
        with self.assertRaises(AssertionError):
            choose(x)
