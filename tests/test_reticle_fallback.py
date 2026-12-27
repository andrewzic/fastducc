import importlib
import sys
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np


class TestReticleFallback(unittest.TestCase):
    def test_fallback_reticle_rt_geometry(self):
        from fastducc.candidate_tools.utils import _fallback_reticle

        marker = _fallback_reticle(which="rt")
        self.assertIsInstance(marker, mpath.Path)
        self.assertNotEqual(marker, "o")
        np.testing.assert_allclose(
            marker.vertices,
            [[0.5, 0.0], [1.0, 0.0], [0.0, 0.5], [0.0, 1.0]],
        )
        np.testing.assert_array_equal(
            marker.codes,
            [
                mpath.Path.MOVETO,
                mpath.Path.LINETO,
                mpath.Path.MOVETO,
                mpath.Path.LINETO,
            ],
        )

    def test_fallback_reticle_all_arms(self):
        from fastducc.candidate_tools.utils import _fallback_reticle

        marker = _fallback_reticle(inner=0.25, outer=0.75, which="rtlb")
        self.assertIsInstance(marker, mpath.Path)
        self.assertEqual(marker.vertices.shape, (8, 2))
        self.assertEqual(len(marker.codes), 8)

    def test_modules_use_path_fallback_without_ligo_skymap(self):
        from fastducc.candidate_tools import aggregation, plotting, utils

        blocked = {
            "ligo": None,
            "ligo.skymap": None,
            "ligo.skymap.plot": None,
            "ligo.skymap.plot.marker": None,
        }
        with patch.dict(sys.modules, blocked):
            importlib.reload(utils)
            importlib.reload(plotting)
            importlib.reload(aggregation)

            for mod in (utils, plotting, aggregation):
                marker = mod.reticle(which="rt")
                self.assertIsInstance(marker, mpath.Path)
                self.assertNotEqual(marker, "o")

    def test_render_cutout_with_fallback_reticle(self):
        from fastducc.candidate_tools.utils import _fallback_reticle

        img = np.zeros((32, 32), dtype=float)
        img[16, 16] = 10.0

        fig, ax = plt.subplots(figsize=(2, 2), dpi=100)
        try:
            ax.imshow(img, origin="lower", cmap="viridis")
            ax.plot(
                [16],
                [16],
                marker=_fallback_reticle(which="rt"),
                ms=36,
                mec="white",
                mew=1.5,
                mfc="none",
            )
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            self.assertEqual(rgba.shape, (200, 200, 4))
            # Marker should draw white pixels inside the axes area.
            self.assertTrue(np.any(np.all(rgba[..., :3] == 255, axis=-1)))
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
