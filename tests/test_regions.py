import unittest

import torch

import autocompile
from autocompile.ir import Expr, Program, Tensor
from autocompile.regions import discover


class RegionLegality(unittest.TestCase):
    def test_interleaved_domains_and_sliced_producer(self):
        # Joining the two reads of a requires moving across an unrelated op.
        # A reduction of a *slice* cannot compute/store the entire live a.
        p = Program()
        x, v = (Tensor.new(torch.float32, (n,)) for n in (4100, 1999))
        p.inputs = [x, v]

        def unary(name, t):
            return p.emit('map', Tensor.new(t.dtype, t.shape), Expr(name, (t,), t.dtype))

        a = unary('neg', x)
        independent = unary('sin', v)
        left, right = unary('relu', a), unary('cos', a)
        part = a.view((2050,), (2,))
        total = p.emit('sum', Tensor.new(x.dtype, ()), part, axis=0)
        p.outputs = (left, right, part, independent, total)
        discover(p)
        group, = (op for op in p.ops if op.kind == 'region')
        self.assertEqual(group.args, (x,))
        self.assertEqual(set(group.outputs), {a, left, right})
        self.assertEqual(p.ops[-1].args, (part,))
        self.assertEqual(sum(step.out == a for step in group.attrs['steps']), 1)

    def test_intervening_consumer_is_not_reordered_before_its_producer(self):
        p = Program()
        x = Tensor.new(torch.float32, (2048,))
        p.inputs = [x]
        a = p.emit('map', Tensor.new(x.dtype, x.shape), Expr('neg', (x,), x.dtype))
        view = a.view((1024,), (2,))
        b = p.emit('map', Tensor.new(x.dtype, view.shape), Expr('abs', (view,), x.dtype))
        c = p.emit('map', Tensor.new(x.dtype, x.shape), Expr('add', (a, x), x.dtype))
        p.outputs = (b, c)
        discover(p)
        self.assertEqual(p.ops[0].args, (x,))
        self.assertEqual(set(p.ops[0].outputs), {a, c})
        self.assertEqual(p.ops[1].args[0].args, (view,))


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), 'ROCm required')
class NativeRegions(unittest.TestCase):
    @torch.inference_mode()
    def test_diamond_shared_rounded_intermediate_and_returned_view(self):
        def run(x, bias):
            a = (x + bias).bfloat16()
            b = a + 0.013
            c = a * 1.015625
            return a, a[1::3, :], b - c, b.float()

        x = torch.linspace(-3, 3, 67 * 53, device='cuda').reshape(67, 53).t()
        bias = torch.linspace(-0.1, 0.1, 134, device='cuda')[1::2]
        plans = []
        fast = autocompile.compile(run, strict=True, autotune=False, report=plans.append)
        actual = fast(x, bias)
        torch.testing.assert_close(actual, run(x, bias), rtol=0, atol=0, check_stride=True)
        self.assertEqual(len(plans[0].kernels), 1)
        actual[1].fill_(7)
        self.assertTrue(torch.all(actual[0][1::3, :] == 7).item())

    @torch.inference_mode()
    def test_sum_and_mean_with_permuted_contributions_and_live_outputs(self):
        def graph(reduce):
            def run(x, bias, shift):
                a = (x + bias).half()
                z = a.t()
                reduced = reduce(z, dim=0, keepdim=True)
                return reduced, reduced.float() - shift, a, z[:, 1::3]
            return run

        # Distinct row/column sizes and strides, plus an odd reduction width.
        # Exact binary fractions keep both sum orders representable in float.
        base = torch.arange(67 * 1051, device='cuda', dtype=torch.float32).reshape(67, 1051)
        x = ((base % 157) / 32).t()
        bias = (torch.arange(67, device='cuda', dtype=torch.float32) - 33) / 1024
        shift = ((base[0] % 17) / 16).half()
        for kind in (torch.sum, torch.mean):
            run = graph(kind)
            plans = []
            fast = autocompile.compile(run, strict=True, autotune=False, report=plans.append)
            got = fast(x, bias, shift)
            torch.testing.assert_close(got, run(x, bias, shift), atol=0, rtol=0, check_stride=True)
            self.assertEqual(len(plans[0].kernels), 1)
            got[-1].zero_()
            self.assertEqual(torch.count_nonzero(got[2][1::3]).item(), 0)

    @torch.inference_mode()
    def test_fold_visits_only_slice_of_private_producer(self):
        def run(x):
            z = x * 3 + 1
            return z[1::3, 2::4].sum(0)

        base = torch.arange(137 * 97, dtype=torch.float32, device='cuda').reshape(137, 97)
        x = (base % 59).t()
        plans = []
        fast = autocompile.compile(run, strict=True, autotune=False, report=plans.append)
        torch.testing.assert_close(fast(x), run(x), rtol=0, atol=0)
        self.assertEqual(len(plans[0].kernels), 1)

    @torch.inference_mode()
    def test_old_value_survives_mutation_of_aliased_input(self):
        def run(x):
            y = x.view(64, 43)
            a = y + 0.25
            before = a * y
            x.add_(2)
            return before, a - y, a, x[::3]

        x = torch.linspace(-1, 1, 64 * 43, device='cuda')
        ref = x.clone()
        fast = autocompile.compile(run, strict=True, autotune=False)
        actual = fast(x)
        torch.testing.assert_close(actual, run(ref), rtol=0, atol=0)
        torch.testing.assert_close(x, ref, rtol=0, atol=0)
        actual[-1].fill_(-4)
        self.assertTrue(torch.all(x[::3] == -4).item())
