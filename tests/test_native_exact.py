import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from native_exact.reference import assert_array_equal, assert_pack_equal, reference_pack


class ExactReferenceTests(unittest.TestCase):
    def test_signed_zero_and_dtype_are_not_tolerated(self):
        with self.assertRaises(AssertionError):
            assert_array_equal(np.array([0.0]), np.array([-0.0]), "zero")
        with self.assertRaises(AssertionError):
            assert_array_equal(
                np.array([1], dtype=np.int32), np.array([1], dtype=np.int64), "dtype"
            )

    def test_soft_and_soc_order(self):
        A, b, cones = reference_pack(
            np.array([-1.0, -np.inf]),
            np.array([2.0, 3.0]),
            np.array([[0.0, 4.0], [5.0, 0.0]]),
            np.array([6.0, 7.0]),
            np.array([False, True]),
            [(np.array([1, 1, -1, 3, 0]), 0.4, "test")],
        )
        np.testing.assert_array_equal(
            A.toarray(),
            [
                [1, 0, 0],
                [0, 1, 0],
                [-1, 0, 0],
                [0, 0, -1],
                [0, 4, 0],
                [5, 0, -1],
                [0, 0, 0],
                [0, -1, 0],
                [0, -1, 0],
                [-1, 0, 0],
            ],
        )
        np.testing.assert_array_equal(b, [2, 3, 1, 0, 6, 7, 0.4, 0, 0, 0])
        self.assertEqual([c.dim for c in cones], [6, 4])
        assert_pack_equal((A, b, cones), (A.copy(), b.copy(), cones))


@unittest.skipUnless(
    (Path(__file__).resolve().parents[1] / "scripts/native_exact/build.json").exists(),
    "Build native_exact on this host first",
)
class ExactCppTests(unittest.TestCase):
    def test_randomized_constraints_bit_exact(self):
        from native_exact.constraints import assemble

        rng = np.random.default_rng(8241)
        for n in [0, 1, 3, 35]:
            for m in [0, 1, 7]:
                for repeat in range(6):
                    lower = rng.normal(size=n)
                    upper = lower + 1
                    lower[rng.random(n) < 0.4] = -np.inf
                    upper[rng.random(n) < 0.4] = np.inf
                    a = rng.normal(size=(m, n))
                    a[rng.random((m, n)) < 0.6] = 0
                    if a.size:
                        a.flat[0] = -0.0
                    b = rng.normal(size=m)
                    soft = rng.random(m) < 0.5
                    groups = [
                        (rng.integers(-2, n + 2, size=7, dtype=np.int32), 0.4, "g"),
                        (np.array([], dtype=np.int32), 1.0, "empty"),
                    ]
                    args = (lower, upper, a, b, soft, groups)
                    assert_pack_equal(reference_pack(*args), assemble(*args))

    def test_full_qp_and_failure_match_original(self):
        from types import SimpleNamespace

        import smpl_surface_retarget_common as common
        from native_exact import install

        original = common.solve_clarabel_qp_step
        proxy = SimpleNamespace(**common.__dict__)
        install(proxy, "shadow")
        rng = np.random.default_rng(41)
        for n in [1, 7]:
            for soft in [False, True]:
                kw = dict(
                    J=rng.normal(size=(12, n)),
                    residual=rng.normal(size=12),
                    damping=0.01,
                    lower=np.full(n, -0.5),
                    upper=np.full(n, 0.5),
                    ineq_A=rng.normal(size=(3, n)),
                    ineq_b=np.ones(3),
                    ineq_soft_costs=np.full(3, 2.0 if soft else 0.0),
                    l2_step_limits=[(np.arange(n), 0.4)],
                )
                assert_array_equal(
                    original(**kw), proxy.solve_clarabel_qp_step(**kw), "dq"
                )
        for kw in [
            dict(
                J=np.ones((1, 1)),
                residual=np.ones(2),
                damping=0.1,
                lower=[-1],
                upper=[1],
            ),
            dict(
                J=np.ones((1, 1)),
                residual=[0],
                damping=0.1,
                lower=[-1],
                upper=[1],
                ineq_A=[[0]],
                ineq_b=[-1],
            ),
        ]:
            errors = []
            for fn in [original, proxy.solve_clarabel_qp_step]:
                try:
                    fn(**kw)
                except Exception as exc:
                    errors.append((type(exc), str(exc)))
            self.assertEqual(len(errors), 2)
            self.assertEqual(errors[0], errors[1])

    def test_nonfinite_values_and_negative_zero_payload(self):
        from native_exact.constraints import assemble

        args = (
            np.array([-0.0, np.nan, -np.inf]),
            np.array([0.0, np.inf, np.nan]),
            np.array([[np.nan, np.inf, -0.0], [-np.inf, 0.0, 1.0]]),
            np.array([-0.0, np.nan]),
            np.array([True, False]),
            [],
        )
        assert_pack_equal(reference_pack(*args), assemble(*args))

    def test_unaligned_inputs_are_aligned_before_native_call(self):
        from native_exact import constraints
        from unittest.mock import patch
        from types import SimpleNamespace

        def unaligned(values):
            v = np.asarray(values, dtype=np.float64)
            a = np.ndarray(
                v.shape, dtype=v.dtype, buffer=bytearray(v.nbytes + 1), offset=1
            )
            a[:] = v
            return a

        args = (
            np.full(2, -1.0),
            np.full(2, 1.0),
            unaligned([[1.0, 2.0]]),
            unaligned([0.3]),
            np.array([False]),
            [],
        )
        fn = constraints.library().pack_constraints

        def checked(*a):
            for index in [3, 4, 5, 6, 10, 15, 16]:
                self.assertEqual(a[index] % 8, 0, "unaligned C++ double pointer")
            return fn(*a)

        with patch.object(
            constraints,
            "library",
            return_value=SimpleNamespace(pack_constraints=checked),
        ):
            assert_pack_equal(reference_pack(*args), constraints.assemble(*args))

    def test_original_multidimensional_bound_behavior_is_preserved(self):
        import smpl_surface_retarget_common as common
        from native_exact import install
        from types import SimpleNamespace

        proxy = SimpleNamespace(**common.__dict__)
        install(proxy, "cpp")
        for finite in [False, True]:
            kw = dict(
                J=np.eye(2),
                residual=np.ones(2),
                damping=0.1,
                lower=np.full((2, 1), -1.0 if finite else -np.inf),
                upper=np.full((2, 1), 1.0 if finite else np.inf),
            )
            results = []
            errors = []
            for fn in [common.solve_clarabel_qp_step, proxy.solve_clarabel_qp_step]:
                try:
                    results.append(fn(**kw))
                except Exception as exc:
                    errors.append((type(exc), str(exc)))
            if finite:
                self.assertEqual(len(errors), 2)
                self.assertEqual(errors[0], errors[1])
            else:
                self.assertEqual(len(results), 2)
                assert_array_equal(results[0], results[1], "broadcasted clip")

    def test_int32_capacity_falls_back_to_reference(self):
        from native_exact import constraints
        from unittest.mock import patch
        from types import SimpleNamespace

        args = (
            np.array([-1.0]),
            np.array([1.0]),
            np.empty((0, 1)),
            np.empty(0),
            np.empty(0, dtype=bool),
            [],
        )
        with patch.object(constraints, "CSC_INDEX_LIMIT", 1):
            result = constraints.assemble(*args)
        assert_pack_equal(reference_pack(*args), result)
