import numpy as np
import unittest
from scripts.emotic.multilane_mv_eval import fuse, ranking, select


class TestLateFusion(unittest.TestCase):
    def test_missing(self):
        x=np.asarray([[[.2,.6,.1]],[[.2,.6,1.]]])
        mask=np.array([True,False])
        np.testing.assert_allclose(fuse(x,mask,[1/3]*3).ravel(),[.3,.4])
        np.testing.assert_allclose(fuse(x,mask,[.4,.1,.5]).ravel(),[.19,.28])
        with self.assertRaises(ValueError):
            fuse(x,mask,[0,0,1])

    def test_selection(self):
        # The project AP reverses argsort. Put positives first so a constant
        # tied prediction does not happen to obtain perfect AP in this toy test.
        y=np.asarray([[1],[1],[0],[0]])
        x=np.stack([y,1-y,1-y],axis=-1)
        w=select(x,np.array([True]*4),y)
        self.assertGreater(w[0],.5)

    def test_ranking(self):
        ids=['i#person=0','i#person=1','i#person=2','j#person=0','j#person=1']
        y=np.array([[1,0],[1,1],[0,1],[1,0],[0,0]])
        p=np.array([[1,1],[0,1],[0,1],[0,0],[1,0]])
        imgs,a,n=ranking(ids,y,{'x':p,'const':np.ones_like(p)})
        self.assertEqual(n,5)
        np.testing.assert_allclose(a,[[62.5,50],[0,50]])
