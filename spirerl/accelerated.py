"""V3 CUDA learner settings and an independent batched inference snapshot."""
from copy import deepcopy

import torch


def configure(trainer, batch_size=128, capacity=144):
    """Apply only to the long V3 run, after restoring the optimizer."""
    if trainer.device.type != 'cuda' or not torch.cuda.is_bf16_supported():
        raise ValueError('V3 acceleration requires a BF16-capable CUDA device')
    if batch_size not in (64, 128, 256):
        raise ValueError('Unexpected V3 minibatch size')
    trainer.batch_size = batch_size
    trainer.n_epochs = 1
    trainer.kl_window = 512
    trainer.bf16 = True
    trainer.cuda_graph_ppo = True
    trainer.graph_tokens = capacity


class GraphActor:
    """One forward pass and one device-to-host copy for both heads.

    Sampling and the search planner consume CPU tensors. The graph and its
    immutable model copy run on a separate stream from the learner.
    """

    device = torch.device('cpu')

    def __init__(self, trainer, slots, observations):
        self.n_actions = trainer.n_actions
        self.gamma = trainer.gamma
        self.encode = trainer.encode
        self.version = trainer.total_updates
        self.capacity = trainer.graph_tokens
        self.calls = self.fallbacks = 0
        self.stream = torch.cuda.Stream(device=trainer.device, priority=-1)
        # Dropout is zero. Keep the same attention kernel as the learner.
        self.modules = [deepcopy(m).requires_grad_(False).train() for m in
                        (trainer.shared, trainer.policy_head, trainer.value_head)]
        self.shared, self.actor, self.critic = self.modules
        self.input = torch.zeros((slots, observations.shape[1]), dtype=torch.float32, device=trainer.device)
        if self.shared.fits(observations, self.capacity):
            self.input[:len(observations)].copy_(torch.from_numpy(observations))
        self.graph = torch.cuda.CUDAGraph()
        self.stream.wait_stream(torch.cuda.current_stream(trainer.device))
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            for _ in range(3):
                self._heads(self.input, self.capacity)
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.output = self._heads(self.input, self.capacity)
        self.stream.synchronize()

    def _heads(self, inputs, capacity):
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            features = self.shared(inputs, capacity=capacity)
            return torch.cat((self.actor(features), self.critic(features)), 1).float()

    @torch.no_grad()
    def sync(self, trainer):
        # Called only after the preceding actor future has finished. Copy on
        # the learner stream, before any new optimizer work can change weights.
        for dest, src in zip(self.modules, (trainer.shared, trainer.policy_head, trainer.value_head), strict=True):
            torch._foreach_copy_(list(dest.parameters()), list(src.parameters()))
        self.stream.wait_stream(torch.cuda.current_stream(trainer.device))
        self.version = trainer.total_updates

    @torch.inference_mode()
    def features(self, observations):
        self.calls += 1
        host = torch.as_tensor(observations, dtype=torch.float32)
        n = len(host)
        with torch.cuda.stream(self.stream):
            if n > len(self.input) or not self.shared.fits(observations, self.capacity):
                self.fallbacks += 1
                return self._heads(host.to(self.input.device), None).cpu()
            # Short search batches may leave unused rows. Attention is
            # independent across batch rows and those outputs are discarded.
            self.input[:n].copy_(host)
            self.graph.replay()
            return self.output[:n].cpu()

    @staticmethod
    def policy_head(outputs):
        return outputs[:, :-1]

    @staticmethod
    def value_head(outputs):
        return outputs[:, -1:]
