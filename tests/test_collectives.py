import tempfile
import time
import unittest
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.multiprocessing as mp

import autocompile
from autocompile.collectives import Communicators, lower_collective
from autocompile.ir import Program, Tensor, Unsupported
from autocompile.quantized import mxfp4_moe


def _pipeline(x):
    total = funcol.all_reduce(x, "sum", dist.group.WORLD)
    joined = funcol.all_reduce(total + x, "sum", dist.group.WORLD)
    gathered = funcol.all_gather_tensor(x.contiguous(), 0, dist.group.WORLD)
    return total, total[:, 1:], joined, x, gathered


def _mutating(x, observe):
    alias = x[:, 1:]
    # Rank zero discards the result. Rank one still needs its contribution.
    first = funcol.all_reduce(x + 10, "sum", dist.group.WORLD)
    dist.all_reduce(x)
    return (alias, first) if observe else (alias,)


def _check_pipeline(result, x, expected_x, rank):
    total, view, joined, original, gathered = result
    expected_sum = 2 * expected_x + (1 - 2 * rank)
    torch.testing.assert_close(x, expected_x)
    torch.testing.assert_close(total, expected_sum, check_stride=True)
    torch.testing.assert_close(view, expected_sum[:, 1:])
    torch.testing.assert_close(joined, 3 * expected_sum)
    torch.testing.assert_close(gathered, torch.cat([expected_x - rank, expected_x + 1 - rank]))
    assert torch._C._is_alias_of(total, view)
    assert torch._C._is_alias_of(x, original)
    assert not torch._C._is_alias_of(total, x)


@torch.inference_mode()
def _exercise(rank):
    pipeline = autocompile.compile(_pipeline, strict=True, autotune=False)
    # Exercise the actual input offset/strides, not just a contiguous workspace.
    backing = torch.zeros(4, 13, device="cuda")
    x = backing[:, 1:11:2]
    base = torch.arange(x.numel(), device="cuda", dtype=x.dtype).view_as(x) + rank
    x.copy_(base)
    first = pipeline(x)
    _check_pipeline(first, x, base, rank)

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            captured = pipeline(x)
        for offset in (11, -7):
            expected = base + offset
            x.copy_(expected)
            graph.replay()
            _check_pipeline(captured, x, expected, rank)
            # Captured work must not overwrite a previous invocation's outputs.
            torch.testing.assert_close(first[0], 2 * base + (1 - 2 * rank))
    finally:
        graph.reset()

    mutating = autocompile.compile(_mutating, strict=True, autotune=False)
    mutated = x.contiguous()
    for offset in (0, 3):
        mutated.copy_(base + offset)
        alias, *observed = mutating(mutated, rank == 1)
        want = 2 * (base + offset) + (1 - 2 * rank)
        if rank == 1:
            torch.testing.assert_close(observed[0], want + 20)
        torch.testing.assert_close(mutated, want)
        torch.testing.assert_close(alias, want[:, 1:])
        assert torch._C._is_alias_of(alias, mutated)

    # Each rank belongs to a different singleton. A fallback to WORLD would
    # double a rank-independent value or mix distinct rank-local values.
    groups = [dist.new_group([i], backend="nccl") for i in range(2)]
    group = groups[rank]
    try:
        name = group.group_name

        def named(t):
            reduced = torch.ops._c10d_functional.all_reduce.default(input=t, reduce_op="sum", group_name=name)
            return torch.ops._c10d_functional.wait_tensor.default(tensor=reduced)

        graph = torch.fx.Graph()
        arg = graph.placeholder("x")
        node = graph.call_function(torch.ops._c10d_functional.all_gather_into_tensor, (arg, 2, name))
        with unittest.TestCase().assertRaisesRegex(Unsupported, "group size"):
            lower_collective(Program(), node, (Tensor.new(x.dtype, x.shape), 2, name), {}, x.device)

        result = autocompile.compile(named, strict=True, autotune=False)(x)
        torch.testing.assert_close(result, x)
        assert not torch._C._is_alias_of(result, x)
    finally:
        dist.destroy_process_group(group)


@torch.inference_mode()
def _exercise_peers(rank):
    def residual(x, r, w):
        total = funcol.all_reduce(x, "sum", dist.group.WORLD)
        skip = total + r
        z = skip.float()
        return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)).bfloat16() * w, skip

    def relay(x):
        first = funcol.all_reduce(x, "sum", dist.group.WORLD)
        return first, funcol.all_reduce(first + x, "sum", dist.group.WORLD)

    reports = []
    fast = autocompile.compile(residual, strict=True, dynamic=False, local_tp=True, report=reports.append)
    short = autocompile.compile(relay, strict=True, dynamic=False, local_tp=True)
    raw = torch.arange(4096, device="cuda").remainder(23).view(1, -1).bfloat16()
    x = raw + rank
    w = torch.full_like(raw[0], .5)
    expected = fast(x, raw, w)
    assert "peer_sum+residual+rmsnorm" in reports[-1].kernels
    torch.testing.assert_close(expected[1], raw * 3 + 1, rtol=0, atol=0)
    batch = (raw + torch.arange(32, device="cuda")[:, None]).bfloat16()
    batched = batch + rank
    fast(batched, batch, w)
    # Interleave two widths on one group. Replays must not see an earlier
    # epoch's payload even when only a subset of lanes exchanged the last sum.
    a = x[:, 1:537]
    short(a)

    def projected(x, matrix, r, w):
        return residual(torch.nn.functional.linear(x, matrix), r, w)

    # Producer and receiver need not have the same FX graph. Exercise the
    # published-project wire format against the ordinary sum on the other rank.
    proj = autocompile.compile(projected, strict=True, dynamic=False, local_tp=True, report=reports.append)
    matrix = raw.new_zeros(4096 * 1024 + rank)[rank:].view(4096, 1024)
    columns = (torch.arange(4096, device="cuda") * 7 + 3) % 1024
    matrix.scatter_(1, columns[:, None], 1.)
    for _ in range(2):
        actual = proj(x[:, :1024], matrix, raw, w) if rank else fast(x[:, columns], raw, w)
        torch.testing.assert_close(actual[1], raw[:, columns] * 2 + 1 + raw, rtol=0, atol=0)
    proj(x[:, :1024], matrix, raw, w)
    assert "project+peer_sum+residual+rmsnorm" in reports[-1].kernels
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            small, cascade = short(a)
            batch_out, batch_skip = fast(batched, batch, w)
            y, skip = fast(x, raw, w)
            _, projected_skip = proj(x[:, :1024], matrix, raw, w)
        for offset in (4, -1, 7, 3, 0):
            x.copy_(raw + rank + offset)
            batched.copy_(batch + rank + offset)
            graph.replay()
            torch.testing.assert_close(batch_skip, batch * 3 + 1 + 2 * offset, atol=0, rtol=0)
            ref = batch_skip.float()
            torch.testing.assert_close(batch_out, (ref * torch.rsqrt(ref.square().mean(-1, True) + 1e-6)).bfloat16() * w)
            want = raw * 2 + 1 + 2 * offset
            torch.testing.assert_close(small, want[:, 1:537], atol=0, rtol=0)
            torch.testing.assert_close(cascade, 3 * want[:, 1:537], atol=0, rtol=0)
            torch.testing.assert_close(skip, want + raw, atol=0, rtol=0)
            torch.testing.assert_close(projected_skip, want[:, columns] + raw, atol=0, rtol=0)
            r = skip.float()
            torch.testing.assert_close(y, (r * torch.rsqrt(r.square().mean(-1, True) + 1e-6)).bfloat16() * w)
    finally:
        graph.reset()


@torch.inference_mode()
def _exercise_expert_packets(rank):
    def block(x, router, bias, gu, gs, down, ds, residual, weight):
        branch = mxfp4_moe(x, router, bias, gu, gs, down, ds, 8)
        total = funcol.all_reduce(branch, "sum", dist.group.WORLD)
        y = residual + total
        z = y.float()
        return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)).bfloat16() * weight, y

    # Exact, rank-dependent routes and channel-varying signed nibbles catch
    # stale or transposed mailbox entries even when RMSNorm hides their scale.
    e, h, i = 16, 2048, 64
    x = torch.zeros(1, h, device="cuda", dtype=torch.bfloat16)
    x[0, 0], x[0, -1] = rank + 1, .5
    router = x.new_zeros((e, h))
    bias = torch.arange(e, device="cuda", dtype=torch.float32)
    gu = torch.zeros(e*i*h + rank, device="cuda", dtype=torch.uint8)[rank:].view(e, 2*i, h//2)
    gu[:, :i, 0], gu[:, i:, 0] = 2, 4
    gu[:, :i, -1], gu[:, i:, -1] = 0x20, 0xA0
    down = gu.new_zeros((e, h, i//2))
    down[:, :, 0] = (torch.arange(h, device="cuda") % 7 + 1 + (bias[:, None] >= 8) * 8).byte()
    args = (x, router, bias, gu, gu.new_full((e, 2*i, h//32), 127),
            down, gu.new_full((e, h, i//32), 127), x.new_full((1, h), .5), x.new_ones(h))
    reports = []
    run = autocompile.compile(block, strict=True, dynamic=False, local_tp=True, report=reports.append)
    torch.testing.assert_close(run(*args), block(*args))
    assert "mxfp4+moe+peer_sum+residual+rmsnorm" in reports[-1].kernels
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            captured = run(*args)
        for _ in range(3):
            bias.neg_()
            x[0, 0].add_(1)
            graph.replay()
            torch.testing.assert_close(captured, block(*args))
    finally:
        graph.reset()


def _worker(rank, rendezvous):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60), device_id=torch.device("cuda", rank))
    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            _exercise(rank)
            if (torch.cuda.get_device_properties(rank).gcnArchName.startswith("gfx942")
                    and torch.cuda.can_device_access_peer(0, 1) and torch.cuda.can_device_access_peer(1, 0)):
                _exercise_peers(rank)
                _exercise_expert_packets(rank)
    finally:
        dist.destroy_process_group()


class ValidationTest(unittest.TestCase):
    def test_invalid_collectives_are_not_reinterpreted(self):
        graph = torch.fx.Graph()
        arg = graph.placeholder("x")
        node = graph.call_function(torch.ops._c10d_functional.all_reduce, (arg, "max", "missing.group"))
        p = Program()
        x = Tensor.new(torch.float32, (2,))
        with self.assertRaisesRegex(Unsupported, "sum"):
            lower_collective(p, node, (x, "max", "missing.group"), {}, torch.device("cpu"))
        lower_collective(p, node, (x, "sum", "missing.group"), {}, torch.device("cpu"))
        with self.assertRaisesRegex(Unsupported, "missing.group"):
            Communicators(["missing.group"], torch.device("cpu"))
        wait = graph.call_function(torch.ops._c10d_functional.wait_tensor, (arg,))
        with self.assertRaisesRegex(Unsupported, "external"):
            lower_collective(p, wait, (x,), {}, torch.device("cpu"))


@unittest.skipUnless(torch.version.hip and dist.is_nccl_available() and torch.cuda.device_count() >= 2,
                     "requires two ROCm devices and RCCL")
class HipCollectiveTest(unittest.TestCase):
    def test_strict_world_sum_aliases_effects_and_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "store").as_uri()
            ctx = mp.spawn(_worker, args=(rendezvous,), nprocs=2, join=False)
            try:
                deadline = time.monotonic() + 180
                while not ctx.join(timeout=max(0, deadline - time.monotonic())):
                    if time.monotonic() >= deadline:
                        self.fail("timed out waiting for two-rank collective test")
            finally:
                for process in ctx.processes:
                    if process.is_alive():
                        process.kill()
                for process in ctx.processes:
                    process.join()


if __name__ == "__main__":
    unittest.main()
