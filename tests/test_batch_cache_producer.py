"""Real producer assembly/ground alignment, synthetic deterministic source geometry."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import contextlib
import io
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import retarget_smpl_to_humanoid_surface_vector_batch as retarget
from source_feature_storage import load_cache


class ProducerParityTests(unittest.TestCase):
    def test_full_global_ground_alignment_and_tail_match_legacy_npz(self):
        frames = np.arange(7, dtype=np.int32)

        def motion(sequence, ids, *args, **kwargs):
            v = np.ones((len(ids), 3, 3), dtype=np.float32) * ids[:, None, None]
            j = np.zeros((len(ids), 55, 3), dtype=np.float32)
            j[:, :, 2] = (9 - ids[:, None]) * 0.1
            return v, j, np.array([[0, 1, 2]])

        args = SimpleNamespace(
            stream_chunk_frames=3,
            smplx_model_dir="",
            batch_size=3,
            zero_source_finger_pose=False,
            smplx_device="cpu",
            smplx_batch_size=3,
            smplx_batch_size_max=3,
            smplx_batch_size_safety_factor=0.8,
            source_ground_align="toe",
            surface_normal_cost_mode="tpose_offset",
            mat_height=0.05,
            ground_contact_map_cost=0,
            ground_contact_anchor_cost=0,
            self_contact_map_cost=0,
            data="same_input.npz",
            slots="same_slots.npz",
        )
        kwargs = dict(
            args=args,
            sequence={},
            seq_key="motion",
            frame_ids=frames,
            template_cfg={"name": "same"},
            faces=np.array([[0, 1, 2]]),
            source_joint_names=None,
            source_model_type="smplx",
            soma_usd_path="",
            smpl_scale=1.3,
            template_vertices_centered=np.zeros((3, 3)),
            source_binding=None,
            source_slot_part_ids=np.array([0, 1]),
            selected_slot_ids=np.array([0, 1]),
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(
                retarget.common, "source_motion_vertices_joints", side_effect=motion
            ),
            patch.object(
                retarget.common,
                "source_points_to_retarget_frame",
                side_effect=lambda x, *a: x,
            ),
            patch.object(
                retarget,
                "source_slots_and_normals_for_vertices",
                side_effect=lambda x, *a: (x[:, :2], np.ones_like(x[:, :2])),
            ),
            patch.object(
                retarget,
                "source_face_rotations_for_vertices",
                side_effect=lambda x, *a: np.broadcast_to(
                    np.eye(3, dtype=np.float32), (len(x), 2, 3, 3)
                ),
            ),
        ):
            a = Path(tmp) / "legacy.npz"
            b = Path(tmp) / "direct.npycache"
            retarget.save_source_feature_cache(a, **kwargs)
            retarget.save_source_feature_cache(b, **kwargs)
            x, y = load_cache(a), load_cache(b)
            self.assertEqual(x.keys(), y.keys())
            self.assertAlmostEqual(float(x["ground_z"][0]), 0.25, places=6)
            for key in x:
                np.testing.assert_array_equal(x[key], y[key], err_msg=key)
