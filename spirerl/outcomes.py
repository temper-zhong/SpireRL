"""Delayed labels for one ordered lane of games. Missing targets are -1."""
import numpy as np
import torch
from torch.nn import functional as F


TARGETS = ('win', 'act2', 'act3', 'combat_win', 'remaining_floors', 'post_combat_hp')
WEIGHTS = (.25, .05, .05, .05, .10, .10)
MILESTONES = (1, 3, 6)
V4_TARGETS = TARGETS + tuple(f'advance_{distance}' for distance in MILESTONES)
V5_TARGETS = V4_TARGETS + ('turn_safe', 'finish_turn', 'next_fight', 'reach_boss')


def spire_labels(obs, settlement, labels, turn_column, boss_room):
    """Resolve V5 targets from observed transitions only. No lookahead in policy inputs."""
    hp, after, escape, terminal, truncated = settlement.T
    combat = obs[:, 7] == 1
    closed = combat & ((after == 0) | (terminal == 1))
    new_turn = np.r_[combat[1:] & (obs[1:, turn_column] != obs[:-1, turn_column]), False]
    resolved = np.flatnonzero(combat & (closed | new_turn))
    # Each decision shares the first observed end of its own turn.
    if len(resolved):
        i = np.flatnonzero(combat & (np.arange(len(obs)) <= resolved[-1]))
        end = resolved[np.searchsorted(resolved, i)]
        valid = (escape[end] == 0) & (truncated[end] == 0)
        i, end = i[valid], end[valid]
        labels[i, 9] = (hp[end] >= obs[i, 0] / np.maximum(obs[i, 1], 1)) & (
            (terminal[end] == 0) | (labels[end, 3] == 1))
        labels[i, 10] = closed[end] & (labels[end, 3] == 1)
    # Only decisions outside combat predict the next fight. An escape never
    # inherits the result of a subsequent encounter.
    ends = np.flatnonzero(closed)
    if len(ends):
        i = np.flatnonzero(~combat & (np.arange(len(obs)) < ends[-1]))
        labels[i, 11] = labels[ends[np.searchsorted(ends, i)], 3]
    boss = combat & (obs[:, 8] == boss_room)
    for act in np.unique(obs[:, 4]):
        same = obs[:, 4] == act
        seen = np.flatnonzero(same & boss)
        if len(seen):
            labels[same & (np.arange(len(obs)) < seen[0]), 12] = 1.
        elif terminal[-1] and obs[-1, 4] == act:
            labels[same, 12] = 0.


def outcome_labels(observations, settlement, episode=None, *, milestones=False, spire=None):
    """Resolve only observed outcomes, never inferring a defeat from a cut."""
    hp, after_combat, escaped, terminal, truncated = settlement.T
    if (terminal[:-1].any() or truncated[:-1].any()
            or bool(terminal[-1] or truncated[-1]) != (episode is not None)):
        raise ValueError('Labels require exactly one unbroken episode or prefix')
    names = V5_TARGETS if spire else V4_TARGETS if milestones else TARGETS
    labels = np.full((len(observations), len(names)), -1., dtype=np.float32)
    if milestones or spire:
        # A milestone already observed remains true even on a cut or time limit.
        last = episode['floor'] if episode else observations[-1, 3]
        reached = last - observations[:, 3:4] >= np.asarray(MILESTONES)
        labels[:, 6:9] = np.where(reached, 1., 0. if terminal[-1] else -1.)
    if episode is not None:
        if bool(truncated[-1]) != bool(episode['truncated']) or bool(terminal[-1]) == bool(truncated[-1]):
            raise ValueError('Inconsistent terminal state')
        if terminal[-1]:
            labels[:, 0] = float(episode['won'])
            labels[:, 4] = np.clip((episode['floor'] - observations[:, 3]) / 50., 0, 1)
        for act in (2, 3):
            # Once the act is reached this ceases to be a prediction task.
            reached = episode['act'] >= act
            if reached or terminal[-1]:
                labels[observations[:, 4] < act, act - 1] = float(reached)

    combat = observations[:, 7] == 1
    start = None
    for i in np.flatnonzero(combat):
        if start is None or not combat[i - 1]:
            start = i
        if not after_combat[i] or terminal[i]:
            if not escaped[i]:
                labels[start:i+1, 3] = float(episode['won'] if terminal[i] else hp[i] > 0)
                labels[start:i+1, 5] = np.clip(hp[i], 0., 1.)
            start = None
    if spire:
        spire_labels(observations, settlement, labels, *spire)
    return labels


class OutcomeTrace:
    """Keep unresolved states across PPO updates. Release each label once."""

    def __init__(self, *, milestones=False, spire=None):
        self.spire = spire
        self.targets = V5_TARGETS if spire else V4_TARGETS if milestones else TARGETS
        self.pending = []
        self.counts = np.zeros(len(self.targets), dtype=np.int64)
        self.delayed_counts = np.zeros_like(self.counts)

    def append(self, batch, episode=None):
        # A lane has one native slot and stops at the first real ending.
        previous = sum(len(b) for b in self.pending)
        self.pending.append(batch)
        observations = np.concatenate([b.observations for b in self.pending])
        settlements = np.concatenate([b.settlement for b in self.pending])
        labels = outcome_labels(observations, settlements, episode, milestones=self.targets == V4_TARGETS,
                                spire=self.spire)
        # Do not replay combat outcomes already supervised in previous chunks.
        pos = 0
        for old in self.pending[:-1]:
            part = labels[pos:pos + len(old)]
            part[old.aux_targets >= 0] = -1.
            ready = part >= 0
            old.aux_targets[ready] = part[ready]
            pos += len(old)
        batch.aux_targets = labels[previous:].copy()
        self.counts += (labels >= 0).sum(axis=0)
        self.delayed_counts += (labels[:previous] >= 0).sum(axis=0)
        if episode is not None:
            self.pending.clear()
        released = (labels[:previous] >= 0).any(axis=1)
        return observations[:previous][released], labels[:previous][released]


def auxiliary_loss(predictions, labels, weights=None):
    valid = labels >= 0
    targets = labels.clamp_min(0)
    binary = F.binary_cross_entropy_with_logits(predictions[:, :4], targets[:, :4], reduction='none')
    regression = (predictions[:, 4:6].sigmoid() - targets[:, 4:6]).square()
    errors = torch.cat((binary, regression), dim=1)
    if labels.shape[1] in (len(V4_TARGETS), len(V5_TARGETS)):
        advances = F.binary_cross_entropy_with_logits(predictions[:, 6:], targets[:, 6:], reduction='none')
        errors = torch.cat((errors, advances), dim=1)
        # Give rare positive runs extra weight without treating unlabeled examples as losses.
        positives = targets.sum(0)
        negatives = valid.sum(0) - positives
        ratio = (negatives / positives.clamp_min(1)).sqrt().clamp(1, 12)
        ratio = torch.cat([ratio[:4], torch.ones_like(ratio[4:6]), ratio[6:]])
        errors = errors * torch.where(targets == 1, ratio, 1.)
    means = (errors * valid).sum(0) / valid.sum(0).clamp_min(1)
    return (means * (predictions.new_tensor(WEIGHTS) if weights is None else weights)).sum()


class DelayedGraph:
    """Accumulate encoder/auxiliary gradients, never PPO or critic gradients."""

    def __init__(self, trainer):
        self.size = trainer.batch_size
        self.inputs = torch.zeros(self.size, trainer.observation_size, device=trainer.device)
        self.targets = torch.zeros(self.size, len(trainer.value_head.weights), device=trainer.device)
        self.weight = torch.ones((), device=trainer.device)
        self.graph = torch.cuda.CUDAGraph()
        self.parameters = [*trainer.shared.parameters(), *trainer.value_head.auxiliary.parameters()]

        def backward():
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=trainer.bf16, cache_enabled=False):
                h = trainer.shared(self.inputs, capacity=trainer.graph_tokens)
                predicted = trainer.value_head.auxiliary(h.state)
            loss = auxiliary_loss(predicted.float(), self.targets, trainer.value_head.weights) * self.weight
            loss.backward()
            return loss.detach()

        # Reserve .grad before capture so backward adds to the same buffers.
        # Warmup never steps Adam. Reset them once per group, not per replay.
        stream = torch.cuda.Stream(device=trainer.device)
        stream.wait_stream(torch.cuda.current_stream(trainer.device))
        trainer.optimizer.zero_grad(set_to_none=True)
        with torch.cuda.stream(stream):
            backward()
            self.gradients = [p.grad for p in self.parameters]
            with torch.cuda.graph(self.graph, stream=stream):
                self.loss = backward()
        stream.synchronize()
        trainer.optimizer.zero_grad(set_to_none=True)

    def run(self, trainer, obs, targets):
        for p, grad in zip(self.parameters, self.gradients, strict=True):
            p.grad = grad
        torch._foreach_zero_(self.gradients)
        total = self.targets.new_zeros(())
        for start in range(0, len(obs), self.size):
            rows = obs[start:start+self.size]
            count = len(rows)
            self.inputs[:count].copy_(rows)
            self.targets[:count].copy_(targets[start:start+count])
            if count < self.size:
                # Unused rows have no valid targets and cannot affect losses.
                self.targets[count:].fill_(-1)
            self.weight.fill_(count / len(obs))
            self.graph.replay()
            total.add_(self.loss.detach())
        torch.nn.utils.clip_grad_norm_(self.parameters, trainer.max_grad_norm, error_if_nonfinite=True)
        trainer.optimizer.step()
        return total.item()


def train_delayed(trainer, released):
    """Only the encoder and auxiliary predictions can learn from older samples."""
    obs, labels = released
    if not len(obs):
        return 0.
    trainer.optimizer.zero_grad(set_to_none=True)
    graph = getattr(trainer, 'delayed_graph', None)
    if graph is not None and trainer.shared.fits(obs, trainer.graph_tokens):
        return graph.run(trainer, torch.as_tensor(obs, device=trainer.device),
                         torch.as_tensor(labels, device=trainer.device))
    total = 0.
    for i in range(0, len(obs), trainer.batch_size):
        target = torch.as_tensor(labels[i:i+trainer.batch_size], device=trainer.device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=getattr(trainer, 'bf16', False)):
            features = trainer.features(obs[i:i+trainer.batch_size])
            prediction = trainer.value_head.auxiliary(features.state)
        loss = auxiliary_loss(prediction.float(), target, trainer.value_head.weights) * (len(target) / len(obs))
        loss.backward()
        total += loss.detach()
    parameters = [*trainer.shared.parameters(), *trainer.value_head.auxiliary.parameters()]
    torch.nn.utils.clip_grad_norm_(parameters, trainer.max_grad_norm, error_if_nonfinite=True)
    trainer.optimizer.step()
    return total.item()
