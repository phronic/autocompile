"""Shared warm generation and forward-only timing for the two model runners."""

import statistics
import time

import torch
import torch.distributed as dist


def batch_arguments(parser):
    parser.add_argument('--prompt', action='append', help='repeat for distinct equal-length requests; one prompt broadcasts')
    parser.add_argument('--batch-size', type=int, nargs='+', help='measure each size using the first N requests')
    parser.add_argument('--record-trials', action='store_true',
                        help='save every token trajectory and report drift from warmup instead of aborting on drift')
    args = parser.parse_args()
    args.prompt = args.prompt or ['The capital of France is']
    args.batch_size = args.batch_size or [len(args.prompt)]
    if min(*args.batch_size, args.steps, args.trials) < 1:
        parser.error('batch sizes, steps and trials must be positive')
    if len(args.prompt) not in (1, max(args.batch_size)):
        parser.error('supply one --prompt or one per request in the largest batch')
    return args


def prompt_rows(encoded, batch, capacity, steps):
    rows = encoded * batch if len(encoded) == 1 else encoded[:batch]
    length = len(rows[0])
    if not length or length + steps > capacity or any(len(row) != length for row in rows):
        raise ValueError('need nonempty, equal-length prompts and capacity >= prompt length + steps')
    return rows


class Trajectories:
    """Keep the strict warmup check unless every trajectory is being saved."""

    def __init__(self, record_trials):
        self.warmup = None
        self.trials = [] if record_trials else None
        self.drift = []

    def collect(self, history, trial):
        rows = history.T.tolist()
        if trial == 0:
            self.warmup = rows
            return
        for request, (old, new) in enumerate(zip(self.warmup, rows, strict=True)):
            if old != new:
                i = next(i for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b)
                if self.trials is None:
                    raise RuntimeError(f'trial {trial}, request {request}, token {i}: {old[i]} vs {new[i]}')
                self.drift.append(dict(trial=trial, request=request, token=i, warmup=old[i], observed=new[i]))
        if self.trials is not None:
            self.trials.append(rows)

    def result(self, decode):
        rows = self.warmup if self.trials is None else self.trials[0]
        texts = [decode(row) for row in rows]
        data = dict(ids=rows[0], text=texts[0]) if len(rows) == 1 else dict(ids=rows, text=texts)
        if self.trials is not None:
            data.update(warmup_ids=self.warmup, trial_ids=self.trials, drift=self.drift)
        return data


class Timings:
    """Measure prompt through first token, remaining decode, and their total.

    Record each duration before aggregating ranks, so generation latency is
    a median of actual requests, not a sum of independent phase medians.
    """

    def __init__(self, steps, replay_timer, batch_size):
        self.steps = steps
        self.batch_size = batch_size
        self.replay_timer = replay_timer
        self.trials = []

    def begin(self):
        self.start = time.perf_counter()

    def first_token(self):
        self.first = time.perf_counter()

    def finish(self, device, trial):
        end = time.perf_counter()
        if self.replay_timer:
            times = [self.replay_timer.seconds()]
        else:
            times = [end - self.first, self.first - self.start, end - self.start]
        if not trial:
            return
        if dist.is_initialized() and dist.get_world_size() > 1:
            data = torch.tensor(times, device=device, dtype=torch.float64)
            dist.all_reduce(data, op=dist.ReduceOp.MAX)
            times = data.tolist()
        self.trials.append(times)

    def summary(self):
        decode, *phases = zip(*self.trials)
        seconds = statistics.median(decode)
        ms = 1000 * seconds / self.steps
        if self.replay_timer:
            return dict(forward_ms=ms, batch_size=self.batch_size, durations_s=decode)
        prompt, total = phases
        return dict(decode_tokens_s=self.steps * self.batch_size / seconds, ms_per_token=ms,
                    batch_size=self.batch_size, durations_s=decode,
                    prefill_ms=1000 * statistics.median(prompt), generation_ms=1000 * statistics.median(total),
                    prefill_s=prompt, generation_s=total)


class ReplayTimer:
    def __init__(self, replay, steps):
        self.replay = replay
        self.events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                       for _ in range(steps)]
        self.index = 0
        # Allocate events outside the measured interval.
        for start, stop in self.events:
            start.record()
            stop.record()

    def __call__(self, *args, **kwargs):
        if self.index == len(self.events):
            raise RuntimeError('more than one forward graph replay per token')
        start, stop = self.events[self.index]
        self.index += 1
        start.record()
        result = self.replay(*args, **kwargs)
        stop.record()
        return result

    def seconds(self):
        # The caller synchronizes the stream after the last token.
        if self.index != len(self.events):
            raise RuntimeError(f'expected {len(self.events)} graph replays, measured {self.index}')
        self.index = 0
        ms = sum(start.elapsed_time(stop) for start, stop in self.events)
        if not ms > 0:
            raise RuntimeError('invalid forward timing')
        return ms * .001
