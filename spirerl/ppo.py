"""PPO for validated headless rollouts, with one metrics transfer per epoch."""

import numpy as np
import torch


METRICS = ('pg_loss', 'vf_loss', 'entropy', 'normalized_entropy', 'approx_kl',
           'clip_fraction', 'mean_chosen_action_prob')


def validate_rollout(batch):
    for name in ('observations', 'rewards', 'log_probs', 'values'):
        if not np.isfinite(getattr(batch, name)).all():
            raise RuntimeError(f'Non-finite PPO batch: {name}')


def _prepare(trainer, batch):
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
    tensors = tuple(torch.from_numpy(x).to(trainer.device, non_blocking=True) for x in data)
    return (obs, *tensors), stats


def _gradients(trainer, parameters, obs, actions, old_lp, advantages, returns, masks):
    features = trainer.shared(obs)
    logits = trainer.policy_head(features).masked_fill(~masks, -1e8)
    # Actions were checked against their masks on the host. Distribution
    # validation here would synchronize the CUDA stream for each minibatch.
    distribution = torch.distributions.Categorical(logits=logits, validate_args=False)
    new_lp = distribution.log_prob(actions)
    entropies = distribution.entropy()
    entropy = entropies.mean()
    values = trainer.value_head(features).squeeze(-1)
    ratio = (new_lp - old_lp).exp()
    clipped = ratio.clamp(1 - trainer.clip_range, 1 + trainer.clip_range)
    pg = torch.max(-advantages * ratio, -advantages * clipped).mean()
    vf = ((values - returns) ** 2).mean()
    loss = pg + trainer.vf_coef * vf - trainer.ent_coef * entropy
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, trainer.max_grad_norm)

    with torch.no_grad():
        legal = masks.sum(dim=1).clamp(min=2).float()
        return torch.stack((pg, vf, entropy, (entropies / legal.log()).mean(), (old_lp - new_lp).mean(),
                            ((ratio - 1).abs() > trainer.clip_range).float().mean(), new_lp.exp().mean()))


class _GradientGraph:
    """Reuse a fixed-size forward/backward without capturing Adam or its learning rate."""

    def __init__(self, trainer, parameters, data, key):
        self.key = key
        self.data = data
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=trainer.device)
        stream.wait_stream(torch.cuda.current_stream(trainer.device))
        with torch.cuda.stream(stream):
            # Initialize kernels on the capture stream. No optimizer step during warmup.
            trainer.optimizer.zero_grad(set_to_none=True)
            _gradients(trainer, parameters, *self.data)
        torch.cuda.current_stream(trainer.device).wait_stream(stream)
        trainer.optimizer.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.graph, stream=stream):
            self.metrics = _gradients(trainer, parameters, *self.data)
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


def _minibatch(trainer, parameters, data, indices):
    if (getattr(trainer, 'cuda_graph_ppo', False) and trainer.device.type == 'cuda'
            and len(indices) == trainer.batch_size):
        key = (trainer.batch_size, trainer.clip_range, trainer.vf_coef, trainer.ent_coef, trainer.max_grad_norm)
        graph = getattr(trainer, '_gradient_graph', None)
        if graph is None or graph.key != key:
            initial = tuple(x.index_select(0, indices) for x in data)
            graph = trainer._gradient_graph = _GradientGraph(trainer, parameters, initial, key)
        else:
            graph.gather(data, indices)
        metrics = graph.run(parameters)
    else:
        trainer.optimizer.zero_grad(set_to_none=True)
        metrics = _gradients(trainer, parameters, *(x[indices] for x in data))
    trainer.optimizer.step()
    return metrics


def update_rollout(trainer, batch):
    """Plain PPO only. Keep the reference behavior-cloning path in PPOTrainer."""
    if len(batch) < 2:
        return {}
    data, stats = _prepare(trainer, batch)
    parameters = [p for m in (trainer.shared, trainer.policy_head, trainer.value_head) for p in m.parameters()]
    totals = dict.fromkeys(METRICS, 0.0)
    batches = early_stop = 0
    for _ in range(trainer.n_epochs):
        # Keep the seeded NumPy shuffle and upload indices only once per epoch.
        order = torch.as_tensor(np.random.permutation(len(batch)), dtype=torch.long)
        order = order.to(trainer.device, non_blocking=True)
        metrics = [_minibatch(trainer, parameters, data, idx) for idx in order.split(trainer.batch_size)]
        rows = torch.stack(metrics).cpu().numpy()
        if not np.isfinite(rows).all():
            raise RuntimeError('Non-finite PPO minibatch metrics')
        epoch_kl = 0.0
        # Preserve the reference Python float accumulation order, including the tail batch.
        for row in rows.tolist():
            for name, value in zip(METRICS, row, strict=True):
                totals[name] += value
            epoch_kl += row[METRICS.index('approx_kl')]
        batches += len(rows)
        if trainer.target_kl and trainer.target_kl > 0 and epoch_kl / len(rows) > trainer.target_kl:
            early_stop = 1
            break

    trainer.total_updates += 1
    if not batches:
        return {}
    stats.update({name: total / batches for name, total in totals.items()})
    return dict(stats, invalid_action_count=0, bc_loss=0.0, bc_coef=trainer.bc_coef,
                ent_coef=trainer.ent_coef, lr=trainer.get_lr(), early_stop=early_stop)
