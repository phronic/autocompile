import unittest

import torch

import autocompile
from autocompile.competition import _mismatch, skip_reason
from autocompile.ir import Program, Tensor


class ValidationTest(unittest.TestCase):
    def test_incompatible_policies_rejected_before_compilation(self):
        for options in (dict(autotune=False), dict(strict=True)):
            with self.assertRaisesRegex(ValueError, 'competitive'):
                autocompile.compile(torch.sin, competitive=True, **options)

    def test_matching_values_do_not_excuse_lost_aliases(self):
        x = torch.arange(12).reshape(3, 4)
        r = x.clone()
        a = x.clone()
        reference = (r, r[:, 1:], x.view_as(x))
        self.assertIsNone(_mismatch(reference, (a, a[:, 1:], x.view_as(x)), (x,)))
        # Same values, offsets, strides, and dtypes, but the second result no
        # longer observes writes to the first; the last no longer aliases x.
        for wrong in ((a, a.clone()[:, 1:], x.view_as(x)),
                      (a, a[:, 1:], x.clone()), (a, a[:, 1:], x)):
            self.assertIn("alias", _mismatch(reference, wrong, (x,)))

    def test_numerics_and_strides(self):
        r = torch.tensor([float("nan"), 0., 1., float("inf")])
        self.assertIsNone(_mismatch((r,), [r.clone()], ()))
        for i in (0, 1, 3):
            a = r.clone()
            a[i] = -1
            self.assertIn("values", _mismatch((r,), (a,), ()))
        n = torch.tensor([2**60])
        self.assertIn("values", _mismatch((n,), (n + 1,), ()))
        m = torch.ones(4, 4)
        self.assertIn("stride", _mismatch((m,), (m.t(),), ()))
        self.assertIn("dtype", _mismatch((m,), (m.half(),), ()))

    def test_collective_and_unrecognized_effect_are_not_replayed(self):
        x = Tensor.new(torch.float32, (4,))
        for kind in ("all_reduce", "all_gather", "opaque_external_action"):
            p = Program(inputs=[x])
            p.emit(kind, Tensor.new(x.dtype, x.shape), x)
            self.assertIsNotNone(skip_reason(p))


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "ROCm required")
class CompetitionTest(unittest.TestCase):
    @torch.inference_mode()
    def test_compares_fused_and_fixed_native_plans_with_inductor(self):
        def graph(x, shift):
            z = x * 0.25 + shift
            return z, (z * z).mean(dim=1) + 0.125

        plans = []
        fast = autocompile.compile(graph, dynamic=False, report=plans.append)
        x = torch.arange(173 * 139, device='cuda', dtype=torch.float32).reshape(173, 139) % 17
        shift = torch.linspace(0., 1., 139, device='cuda')
        for _ in range(2):
            torch.testing.assert_close(fast(x, shift), graph(x, shift))
            x.neg_()
            shift.add_(0.25)
        plan, = plans
        self.assertEqual(set(plan.timings_us), {'hip', 'hip:baseline', 'inductor'}, plan.reason)
        self.assertTrue(all(t > 0 for t in plan.timings_us.values()))
        self.assertEqual(plan.winner, min(plan.timings_us, key=plan.timings_us.get))

    @torch.inference_mode()
    def test_dynamic_shapes_select_once_and_keep_using_live_inputs(self):
        def f(x):
            return x.sin() + x

        plans = []
        compiled = autocompile.compile(f, competitive=True, dynamic=True, report=plans.append)
        for size, shift in ((37, 0), (53, 1), (37, 2), (53, 3)):
            x = torch.linspace(-1, 1, size, device="cuda") + shift
            torch.testing.assert_close(compiled(x), f(x))
        self.assertEqual(len(plans), 2)
        for plan in plans:
            self.assertTrue({"hip", "inductor"} <= plan.timings_us.keys(), plan.reason)
            self.assertEqual(plan.winner, min(plan.timings_us, key=plan.timings_us.get))
            self.assertEqual(plan.backend, "inductor" if plan.winner == "inductor" else "hip")

    @torch.inference_mode()
    def test_mutation_is_not_replayed(self):
        def f(x):
            x.add_(1)
            return x * 3

        plans = []
        compiled = autocompile.compile(f, competitive=True, report=plans.append)
        x = torch.zeros(8, device="cuda")
        for count in (1, 2):
            torch.testing.assert_close(compiled(x), torch.full_like(x, 3 * count))
            torch.testing.assert_close(x, torch.full_like(x, count))
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0].backend, "hip")
        self.assertIn("mutat", plans[0].reason)
        self.assertFalse(plans[0].timings_us)

    @torch.inference_mode()
    def test_capture_miss_defers_search_until_normal_execution(self):
        def f(x):
            return x.cos() + 1

        plans = []
        compiled = autocompile.compile(f, competitive=True, dynamic=True, report=plans.append)
        compiled(torch.zeros(37, device="cuda"))
        x = torch.ones(53, device="cuda")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = compiled(x)
        x.fill_(2.)
        graph.replay()
        torch.testing.assert_close(output, f(x))
        self.assertEqual(len(plans), 1)
        torch.testing.assert_close(compiled(x), f(x))
        self.assertEqual(len(plans), 2)
        self.assertIn(plans[-1].winner, plans[-1].timings_us)

    @torch.inference_mode()
    def test_selected_implementation_preserves_output_views(self):
        def f(x):
            y = x.cos()
            return y, y[:, 1::2], x[:, 2:]

        plans = []
        compiled = autocompile.compile(f, competitive=True, report=plans.append)
        for shift in (0, 2):
            x = torch.arange(24, device="cuda", dtype=torch.float32).view(3, 8) + shift
            y, odds, tail = compiled(x)
            torch.testing.assert_close((y, odds, tail), f(x), check_stride=True)
            odds.zero_()
            self.assertEqual(y[:, 1::2].count_nonzero().item(), 0)
            tail.fill_(-1)
            self.assertTrue(torch.equal(tail, x[:, 2:]))
        self.assertEqual(len(plans), 1)
        self.assertIn(plans[0].winner, plans[0].timings_us)
