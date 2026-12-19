"""PPO for validated headless rollouts, with one metrics transfer per epoch."""

import numpy as np
import torch


METRICS = ('pg_loss', 'vf_loss', 'entropy', 'normalized_entropy', 'approx_kl',
           'clip_fraction', 'mean_chosen_action_prob')


def validate_rollout(batch):
    for name in ('observations', 'rewards', 'log_probs', 'values'):
        if not np.isfinite(getattr(batch, name)).all():
            raise RuntimeError(f'Non-finite PPO batch: {name}')


def split_advantages(rewards, values, dones, in_combat, gamma, combat_lambda, strategic_lambda):
    """Use one strategic GAE step per out-of-combat decision, including the intervening fight.

    Rollout cuts and truncations have their bootstrap folded into the last reward.
    Inside a fight only the next state's value crosses the combat boundary.
    """
    if not 0 <= strategic_lambda <= 1:
        raise ValueError('strategic_lambda must be between 0 and 1')
    combat = np.asarray(in_combat, dtype=bool)
    if combat.shape != rewards.shape or not dones[-1]:
        raise ValueError('Split GAE requires one combat flag per step and a closed rollout')
    result = np.empty_like(rewards)
    next_v = fight = strategic = 0.0
    next_combat = False
    for i in reversed(range(len(rewards))):
        if dones[i]:
            next_v = fight = strategic = 0.0
            next_combat = False
        delta = rewards[i] + gamma * next_v - values[i]
        # Summing discounted TD residuals cancels intermediate combat values.
        # Apply lambda only when the next decision is itself strategic.
        strategic = delta + gamma * (1.0 if next_combat else strategic_lambda) * strategic
        fight = delta + gamma * combat_lambda * fight if combat[i] else 0.0
        result[i] = fight if combat[i] else strategic
        next_v, next_combat = values[i], combat[i]
    return result


def _prepare(trainer, batch, *, strategic_lambda=None):
    # Submit the largest transfer first. CPU validation and GAE only read the
    # source. The learner's stream orders all consumers after this transfer.
    host = np.asarray(batch.observations, dtype=np.float32)
    obs = torch.from_numpy(host).to(trainer.device, non_blocking=True)
    validate_rollout(batch)
    actions = np.asarray(batch.actions, dtype=np.int64)
    masks = np.asarray(batch.action_masks, dtype=bool)
    n = len(batch)
    if (masks.shape != (n, trainer.n_actions) or actions.shape != (n,)
            or (actions < 0).any() or (actions >= trainer.n_actions).any()
            or not masks[np.arange(n), actions].all()):
        raise RuntimeError('Illegal action in PPO batch')

    # Match PPOTrainer's float32 GAE and the slot boundaries set by rollout().
    rewards = np.asarray(batch.rewards, dtype=np.float32)
    dones = np.asarray(batch.dones, dtype=np.float32)
    values = np.asarray(batch.values, dtype=np.float32)
    if strategic_lambda is not None:
        advantages = split_advantages(rewards, values, dones, batch.in_combat,
                                      trainer.gamma, trainer.gae_lambda, strategic_lambda)
    else:
        advantages = np.empty_like(rewards)
        last = 0.0
        for i in reversed(range(n)):
            next_value = values[i + 1] if i + 1 < n else 0.0
            delta = rewards[i] + trainer.gamma * next_value * (1 - dones[i]) - values[i]
            last = delta + trainer.gamma * trainer.gae_lambda * (1 - dones[i]) * last
            advantages[i] = last
    returns = advantages + values
    variance = float(np.var(returns))
    mean, std = advantages.mean(), advantages.std()
    stats = {
        'mean_advantage': float(mean), 'std_advantage': float(std),
        'explained_variance': float(1 - np.var(returns - values) / variance) if variance > 1e-8 else float('nan'),
    }
    data = (actions, np.asarray(batch.log_probs, dtype=np.float32),
            (advantages - mean) / (std + 1e-8), returns, masks)
    if hasattr(batch, 'aux_targets'):
        from spirerl.outcomes import TARGETS
        targets = np.asarray(batch.aux_targets, dtype=np.float32)
        width = len(getattr(getattr(trainer, 'value_head', None), 'weights', TARGETS))
        if (targets.shape != (n, width) or not np.isfinite(targets).all()
                or ((targets != -1) & ((targets < 0) | (targets > 1))).any()):
            raise ValueError('Invalid auxiliary targets')
        data += (targets,)
    tensors = tuple(torch.from_numpy(x).to(trainer.device, non_blocking=True) for x in data)
    return (obs, *tensors), stats


def _gradients(trainer, parameters, obs, actions, old_lp, advantages, returns, masks, targets=None, *,
               track_kl=False, capacity=None):
    mixed = getattr(trainer, 'bf16', False)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed, cache_enabled=False):
        features = trainer.shared(obs) if capacity is None else trainer.shared(obs, capacity=capacity)
        logits = trainer.policy_head(features)
        values = trainer.value_head(features).squeeze(-1)
        if targets is not None:
            predictions = trainer.value_head.auxiliary(features.state)
    # Keep ratios, value targets, KL, and masked losses in full precision.
    logits = logits.float().masked_fill(~masks, -1e8)
    values = values.float()
    # Actions were checked against their masks on the host. Distribution
    # validation here would synchronize the CUDA stream for each minibatch.
    distribution = torch.distributions.Categorical(logits=logits, validate_args=False)
    new_lp = distribution.log_prob(actions)
    entropies = distribution.entropy()
    entropy = entropies.mean()
    ratio = (new_lp - old_lp).exp()
    clipped = ratio.clamp(1 - trainer.clip_range, 1 + trainer.clip_range)
    pg = torch.max(-advantages * ratio, -advantages * clipped).mean()
    vf = ((values - returns) ** 2).mean()
    loss = pg + trainer.vf_coef * vf - trainer.ent_coef * entropy
    if hasattr(trainer.shared, 'action_loss'):
        loss = loss + trainer.shared.action_loss(obs, features, masks, distribution.probs)
    if targets is not None:
        from spirerl.outcomes import auxiliary_loss
        aux = auxiliary_loss(predictions.float(), targets, trainer.value_head.weights)
        loss = loss + aux
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, trainer.max_grad_norm)

    with torch.no_grad():
        counts = masks.sum(dim=1)
        legal = counts.clamp(min=2).float()
        metrics = (pg, vf, entropy, (entropies / legal.log()).mean(), (old_lp - new_lp).mean(),
                   ((ratio - 1).abs() > trainer.clip_range).float().mean(), new_lp.exp().mean())
        if targets is not None:
            metrics += (aux,)
        if track_kl:
            # Nonnegative sampled KL, excluding forced moves and search interventions.
            log_ratio = new_lp - old_lp
            kl = (log_ratio.expm1() - log_ratio).clamp_min(0)
            metrics += (kl.masked_fill(counts <= 1, 0).sum(), (counts > 1).sum())
        return torch.stack(metrics)


class _GradientGraph:
    """Reuse a fixed-size forward/backward without capturing Adam or its learning rate."""

    def __init__(self, trainer, parameters, data, key, track_kl, capacity):
        self.key = key
        self.data = data
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=trainer.device)
        stream.wait_stream(torch.cuda.current_stream(trainer.device))
        with torch.cuda.stream(stream):
            # Initialize kernels on the capture stream. No optimizer step during warmup.
            trainer.optimizer.zero_grad(set_to_none=True)
            _gradients(trainer, parameters, *self.data, track_kl=track_kl, capacity=capacity)
        torch.cuda.current_stream(trainer.device).wait_stream(stream)
        trainer.optimizer.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.graph, stream=stream):
            self.metrics = _gradients(trainer, parameters, *self.data, track_kl=track_kl, capacity=capacity)
        self.grads = [p.grad for p in parameters]

    def gather(self, data, indices):
        # The graph reads fixed addresses. Gather directly into those buffers
        # rather than allocating six temporary tensors and copying them again.
        for dest, src in zip(self.data, data, strict=True):
            torch.index_select(src, 0, indices, out=dest)

    def run(self, parameters):
        # Distillation and partial minibatches can replace the grad tensors.
        for p, grad in zip(parameters, self.grads, strict=True):
            p.grad = grad
        self.graph.replay()
        return self.metrics.clone()


def _minibatch(trainer, parameters, data, indices, *, track_kl=False, capacity=None):
    if (getattr(trainer, 'cuda_graph_ppo', False) and trainer.device.type == 'cuda'
            and (not hasattr(trainer.value_head, 'auxiliary') or capacity is not None)
            and len(indices) == trainer.batch_size):
        key = (trainer.batch_size, trainer.clip_range, trainer.vf_coef, trainer.ent_coef, trainer.max_grad_norm,
               track_kl, capacity, getattr(trainer, 'bf16', False), len(data))
        graph = getattr(trainer, '_gradient_graph', None)
        if graph is None or graph.key != key:
            initial = tuple(x.index_select(0, indices) for x in data)
            graph = trainer._gradient_graph = _GradientGraph(trainer, parameters, initial, key, track_kl, capacity)
        else:
            graph.gather(data, indices)
        metrics = graph.run(parameters)
    else:
        trainer.optimizer.zero_grad(set_to_none=True)
        metrics = _gradients(trainer, parameters, *(x[indices] for x in data), track_kl=track_kl, capacity=capacity)
    trainer.optimizer.step()
    return metrics


def update_rollout(trainer, batch, *, strategic_lambda=None, kl_lr_target=None):
    """Plain PPO only. Keep the reference behavior-cloning path in PPOTrainer."""
    if len(batch) < 2 and not (len(batch) == 1 and hasattr(batch, 'aux_targets')):
        return {}
    if kl_lr_target is not None and not (np.isfinite(kl_lr_target) and kl_lr_target > 0):
        raise ValueError('kl_lr_target must be finite and positive')
    data, stats = _prepare(trainer, batch, strategic_lambda=strategic_lambda)
    rates = [group['lr'] for group in trainer.optimizer.param_groups]
    try:
        return _optimize(trainer, batch, data, stats, rates, kl_lr_target)
    finally:
        if kl_lr_target is not None:
            for group, rate in zip(trainer.optimizer.param_groups, rates, strict=True):
                group['lr'] = rate


def _optimize(trainer, batch, data, stats, rates, kl_lr_target):
    parameters = [p for m in (trainer.shared, trainer.policy_head, trainer.value_head) for p in m.parameters()]
    names = METRICS + (('aux_loss',) if hasattr(batch, 'aux_targets') else ())
    totals = dict.fromkeys(names, 0.0)
    batches = early_stop = 0
    scale = 1.0
    track_kl = kl_lr_target is not None
    capacity = getattr(trainer, 'graph_tokens', None)
    if capacity and not trainer.shared.fits(batch.observations, capacity):
        capacity = None
    graph_batches = 0
    if track_kl:
        stats.update(peak_choice_kl=0.0, min_lr_scale=1.0)
    def windows():
        # A one-epoch learner still needs a chance to damp the step size
        # before the end of a rollout. Never shuffle or repeat a window.
        interval = getattr(trainer, 'kl_window', len(batch)) if track_kl else len(batch)
        for _ in range(trainer.n_epochs):
            order = torch.as_tensor(np.random.permutation(len(batch)), dtype=torch.long)
            yield from order.to(trainer.device, non_blocking=True).split(interval)

    for order in windows():
        if track_kl:
            for group, rate in zip(trainer.optimizer.param_groups, rates, strict=True):
                group['lr'] = rate * scale
            stats['min_lr_scale'] = scale
        metrics = [_minibatch(trainer, parameters, data, idx, track_kl=track_kl, capacity=capacity)
                   for idx in order.split(trainer.batch_size)]
        if capacity and getattr(trainer, 'cuda_graph_ppo', False):
            graph_batches += len(order) // trainer.batch_size
        rows = torch.stack(metrics).cpu().numpy()
        if not np.isfinite(rows).all():
            raise RuntimeError('Non-finite PPO minibatch metrics')
        epoch_kl = 0.0
        # Preserve the reference Python float accumulation order, including the tail batch.
        for row in rows[:, :len(names)].tolist():
            for name, value in zip(names, row, strict=True):
                totals[name] += value
            epoch_kl += row[METRICS.index('approx_kl')]
        batches += len(rows)
        epoch_kl /= len(rows)
        if track_kl:
            # Act on the next window, keeping one host transfer per window.
            summed, count = rows[:, -2:].sum(axis=0, dtype=np.float64)
            epoch_kl = float(summed / max(1, count))
            stats['peak_choice_kl'] = max(stats['peak_choice_kl'], epoch_kl)
            scale = min(scale, kl_lr_target / max(kl_lr_target, epoch_kl))
        if trainer.target_kl and trainer.target_kl > 0 and epoch_kl > trainer.target_kl:
            early_stop = 1
            break

    trainer.total_updates += 1
    if not batches:
        return {}
    stats.update({name: total / batches for name, total in totals.items()})
    if hasattr(batch, 'aux_targets'):
        stats.update(optimizer_steps=batches, graph_batches=graph_batches)
    return dict(stats, invalid_action_count=0, bc_loss=0.0, bc_coef=trainer.bc_coef,
                ent_coef=trainer.ent_coef, lr=rates[0], early_stop=early_stop)
