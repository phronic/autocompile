import unittest

import torch

import autocompile


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), 'ROCm required')
class SearchTest(unittest.TestCase):
    @torch.inference_mode()
    def test_broadcast_matrix_panels_tail_tiles_and_live_operands(self):
        def f(left, right):
            return left @ right

        # Non-unit K stride on the left, transposed panels on the right,
        # broadcast across different batch axes. No BLAS projection match.
        a = torch.arange(2 * 53 * 47, dtype=torch.float32, device='cuda').reshape(2, 1, 53, 47)
        b = torch.arange(3 * 61 * 53, dtype=torch.float32, device='cuda').reshape(1, 3, 61, 53)
        inputs = ((a % 17 - 8).transpose(-1, -2), (b % 11 - 5).transpose(-1, -2))
        reports = []
        run = autocompile.compile(f, strict=True, dynamic=False, report=reports.append)
        for _ in range(2):
            torch.testing.assert_close(run(*inputs), f(*inputs), rtol=0, atol=0, check_stride=True)
            inputs[0][1].neg_()
            inputs[1][:, 0].add_(1)
        plan, = reports
        self.assertTrue(any('search/matmul' in s for s in plan.schedules))

    @torch.inference_mode()
    def test_nonleading_contiguous_axis_and_strided_reduction(self):
        def f(x, bias):
            y = (x + bias) * 0.5
            return y, y.sum(dim=0) + 2, y.mean(dim=1)

        reports = []
        run = autocompile.compile(f, strict=True, dynamic=True, report=reports.append)
        for n in (67, 131, 67):
            base = torch.arange(257 * n, dtype=torch.float32, device='cuda').reshape(257, n)
            args = ((base % 17).t(), torch.arange(257, dtype=base.dtype, device='cuda') % 23)
            torch.testing.assert_close(run(*args), f(*args), check_stride=True)
        self.assertTrue(any('search/fold' in s for plan in reports for s in plan.schedules))

    @torch.inference_mode()
    def test_dynamic_reordering_and_capture_miss_never_repeat_a_write(self):
        def f(x, y, counter):
            counter.add_(1)
            return (x * y + 0.5).cos()

        reports = []
        run = autocompile.compile(f, strict=True, dynamic=True, report=reports.append)
        counter = torch.zeros((), device='cuda', dtype=torch.int64)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            def args(n):
                values = torch.linspace(-1, 1, n * 103, device='cuda').reshape(n, 103)
                return values.t(), (values + 1).t()

            x, y = args(71)
            torch.testing.assert_close(run(x, y, counter), (x * y + 0.5).cos(), check_stride=True)
            old = reports[0].schedules
            self.assertTrue(old)
            x, y = args(257)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = run(x, y, counter)
            self.assertEqual(reports[0].schedules, old)
            for i in (2, 3):
                x.neg_()
                graph.replay()
                torch.testing.assert_close(result, (x * y + 0.5).cos(), check_stride=True)
                self.assertEqual(counter.item(), i)
            torch.testing.assert_close(run(x, y, counter), (x * y + 0.5).cos())
            self.assertEqual(counter.item(), 4)
            self.assertEqual(len(reports), 1)
            self.assertTrue(old.keys() < reports[0].schedules.keys())

    @torch.inference_mode()
    def test_packet_input_starts_unaligned_and_straddles_a_partial_block(self):
        def f(x):
            return x + 0.5

        x = torch.arange(65539, device='cuda').remainder(29).bfloat16()[1:]
        fn = autocompile.compile(f, strict=True, dynamic=False)
        for _ in range(2):
            torch.testing.assert_close(fn(x), f(x), rtol=0, atol=0)
            x.neg_()
