"""Single-producer v3 rollout pipeline. At most one batch may be ahead."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass
import time

import numpy as np
import torch

from headless import rollout


@dataclass
class Collected:
    batch: object
    episodes: list
    released: tuple
    teacher: object
    environment: dict
    counters: tuple
    starts: int
    live: int
    done: bool
    version: int
    timings: dict


class Pipeline:
    """The actor alone owns simulator state, seed starts and outcome traces.

    The learner consumes detached batches and commits only the accompanying
    journal prefix, even if the actor has advanced into the next rollout.
    """

    def __init__(self, env, actor, teacher, horizon, seed, asynchronous=True, *, reward=None):
        self.env, self.actor, self.teacher = env, actor, teacher
        self.horizon, self.seed = horizon, seed
        self.asynchronous = asynchronous
        self.reward = reward
        self.future = None

    def __enter__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rollout')
        return self

    def __exit__(self, *exc):
        self.executor.shutdown(wait=True)

    def _collect(self, update, version):
        env, teacher = self.env, self.teacher
        started = time.perf_counter()
        if self.asynchronous:
            # GraphActor samples on the CPU. Do not reseed the learner's GPU.
            torch.random.default_generator.manual_seed(self.seed + update)
        else:
            torch.manual_seed(self.seed + update)
        teacher.search_seconds = 0.
        before = getattr(self.actor, 'fallbacks', 0)
        batch, episodes = rollout(env, self.actor, self.horizon, 0, lambda: env.done,
                                  search_teacher=teacher, reward=self.reward, record_outcomes=True)
        sampled = time.perf_counter()
        released = env.label(batch, episodes)
        counters = []
        for attr in ('counts', 'delayed_counts'):
            rows = [getattr(trace, attr) for trace in env.traces]
            counters.append(dict(zip(env.traces[0].targets, np.sum(rows, axis=0).tolist(), strict=True)))
            for row in rows:
                row.fill(0)
        # Only teach() uses this copy. Its examples must never alias the next batch.
        demonstrations = copy(teacher)
        teacher.examples = []
        if getattr(teacher, 'practice', None) is not None:
            practice, meta = teacher.practice.collect(teacher.planner, episodes, update)
            demonstrations.examples.extend(practice)
            demonstrations.practice_meta = meta
            demonstrations.practice_state = teacher.practice.snapshot()
        state = env.snapshot()
        timings = dict(rollout=sampled-started, search=teacher.search_seconds,
                       labels=time.perf_counter()-sampled, actor_fallbacks=getattr(self.actor, 'fallbacks', 0)-before)
        return Collected(batch, episodes, released, demonstrations, state, tuple(counters),
                         env.history.total_records, int(env.live.sum()), env.done, version, timings)

    def next(self, trainer, stopping, *, before_evaluation=None):
        update = trainer.total_updates
        if self.future is None:
            if self.asynchronous and self.actor.version != update:
                self.actor.sync(trainer)
            result = self._collect(update, update)
        else:
            result = self.future.result()
            self.future = None
        if update - result.version not in (0, 1):
            raise RuntimeError('Stale rollout snapshot')
        # Complete graph warmup before concurrency. CUDA capture cannot run
        # while unrelated kernels are being issued on another thread.
        if (self.asynchronous and not result.done and not stopping()
                and not (before_evaluation and before_evaluation(result))
                and getattr(trainer, '_gradient_graph', None) is not None):
            self.actor.sync(trainer)
            self.future = self.executor.submit(self._collect, update + 1, update)
        return result
