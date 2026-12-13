"""Native-filter/rectified-BP composition against independent native pixel BP."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from clinical.operator import ClinicalOperator
from clinical.native_reference import native_filter_config, native_filtered_view
from clinical.tests.test_operator import camera_fixture
from fm3d.projector_3d import _backproject_static_torch
from fm3d.rigid_motion import params_to_Pmot


class NativeOperatorTest(unittest.TestCase):
    def fixture(self):
        p, _, _ = camera_fixture(views=12, nv=6, nu=8, pitch=.3)
        p[:, 0] -= 2 * p[:, 2]  # native principal point1.5; exact cell-boundary lattice
        scales = np.linspace(.7, 1.3, 12)
        p *= scales[:, None, None]
        metadata = {
            "projection_shape_view_v_u": [12, 6, 8],
            "projection_geometry": {"scan_angle_degrees": 360, "dynamic_calibration": 0,
                                    "rotation_dir": -1, "ureverse": -1, "vreverse": -1,
                                    "volume_xy_transpose": True,
                                    "detector_pixel_uv_mm": [.3, .3], "sod_sdd_mm": [40, 65]},
            "projection_binning": {"factor_uv": [2, 2], "before_shape_view_v_u": [12, 12, 17],
                                   "detector_extent_before_uv": [20, 12],
                                   "array_shift_before_uv_pixels": [4.5, 0],
                                   "array_shift_after_uv_pixels": [2, 0],
                                   "array_center_after_uv_pixels": [2, 3]},
            "native_parameters": {"proj_extrapolation_ulen": ".25", "proj_extrapolation": "1",
                                  "CUTOFF_V": ".45", "SMOOTH_V": ".5"},
        }
        adapter = SimpleNamespace(verified=True, pixel_pmat=p)
        op = ClinicalOperator(p, (6, 8), (3, 5, 5), (.5, .5, .5), 40, 65,
                              device="cpu", backend="torch_reference", detector_pitch_uv_mm=(.3, .3),
                              fdk_mode="source_native", native_fdk_metadata=metadata,
                              native_geometry_w=40*scales, native_geometry_adapter=adapter)
        return op, p, metadata, 40*scales

    def expected(self, y, p, cfg, wref):
        filtered = np.stack([native_filtered_view(y, i, cfg) for i in range(cfg.views)])
        filtered *= (wref**2 * np.pi / cfg.views)[:, None, None].astype(np.float32)
        return _backproject_static_torch(torch.tensor(filtered)[None], torch.tensor(p).float()[None],
                                         D=3, H=5, W=5, dx=.5, dy=.5, dz=.5,
                                         du=1, dv=1, u0=(cfg.nu_ext-1)/2, v_off=(cfg.nv-1)/2,
                                         half_u=cfg.nu_ext/2, half_v=cfg.nv/2, eps=1e-8,
                                         view_chunk=4, vox_chunk=262144).reshape(3, 5, 5)

    def test_native_scaled_camera_filter_and_backprojection_composition(self):
        op, p, meta, wref = self.fixture()
        y = np.random.default_rng(11).normal(size=op.projection_shape).astype(np.float32)
        actual = op.fdk(y)
        expected = self.expected(y, p, native_filter_config(meta), wref)
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)

    def test_same_fixed_native_filter_maps_survive_right_multiplied_motion(self):
        op, p, meta, wref = self.fixture()
        y = np.random.default_rng(21).normal(size=op.projection_shape).astype(np.float32)
        theta = torch.zeros((op.n_views, 6))
        theta[:, 0] = torch.linspace(-.1, .1, op.n_views)
        theta[:, 4] = torch.linspace(-.01, .01, op.n_views)
        actual = op.fdk(y, params_to_Pmot(theta, op.P_nom))
        native_moved = params_to_Pmot(theta.double(), torch.tensor(p)).numpy()
        expected = self.expected(y, native_moved, native_filter_config(meta), wref)
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-5)


if __name__ == "__main__":
    unittest.main()
