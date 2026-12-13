from scripts.emotic.paper_heatmaps import windows, perturb
import numpy as np
from PIL import Image


def test_occlusion_geometry():
    for w,h in [(211,137),(140,270)]:
        grid = windows((w,h),.08)
        cover = np.zeros((h,w),int)
        for x,y,r,b in grid:
            cover[y:b,x:r] += 1
        assert cover.min() >= 1 and grid[:,2].max()==w and grid[:,3].max()==h
        im = Image.fromarray(np.random.default_rng(1).integers(0,256,(h,w,3),dtype='uint8'))
        original, masked = perturb(im,grid[:1])
        diff = np.any(np.asarray(original)!=np.asarray(masked),axis=2)
        assert diff.any() and not diff[grid[0,3]:].any() and not diff[:,grid[0,2]:].any()
