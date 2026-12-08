"""Offline USV policies, including TD3-AWR and Cos-IQL (2025 adaptations)."""

from copy import deepcopy
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
import torch.nn.functional as F

from usv_data import STATE_DIM

ALGORITHMS = ("td3bc", "iql", "awac", "td3awr", "cosiql")

RECENT_DEFAULTS = {
    "td3awr": dict(actor_bc=.1, critic_bc=.01, awr_temperature=3., value_expectile=.7),
    "cosiql": dict(behavior_steps=20000, tau_min=.001, tau_max=.999),
}


def algorithm_config(algorithm, overrides=None):
    config = dict(RECENT_DEFAULTS.get(algorithm, {}))
    overrides = overrides or {}
    if set(overrides) - set(config):
        raise ValueError(f"Unsupported configuration for {algorithm}: {set(overrides) - set(config)}")
    config.update(overrides)
    if any(not np.isfinite(v) for v in config.values()):
        raise ValueError("Algorithm parameters must be finite")
    if algorithm == "td3awr" and (config["actor_bc"] < 0 or config["critic_bc"] < 0
                                 or config["awr_temperature"] <= 0
                                 or not 0 < config["value_expectile"] < 1):
        raise ValueError("Invalid TD3-AWR coefficients, temperature or expectile")
    if algorithm == "cosiql" and (not isinstance(config["behavior_steps"], int)
                                 or config["behavior_steps"] < 1
                                 or not 0 < config["tau_min"] < config["tau_max"] < 1):
        raise ValueError("Cos-IQL requires positive behavior_steps and 0 < tau_min < tau_max < 1")
    return config


@torch.no_grad()
def cosine_expectile(log_pi, log_behavior, low=.001, high=.999):
    """Cos-IQL Eq.12: cosine of densities, not cosine of actions/log densities."""
    # Independent rescaling cancels in the cosine. Float64 preserves tiny overlap.
    p = (log_pi.double() - log_pi.double().max()).exp()
    b = (log_behavior.double() - log_behavior.double().max()).exp()
    return ((p * b).sum() / (p.norm() * b.norm())).clamp(low, high).to(log_pi.dtype)


def td3awr_actor_loss(q, prediction, action, q_data, value, config):
    weights = ((q_data - value).detach() * config["awr_temperature"]).clamp(max=np.log(100.)).exp()
    scale = q.detach().abs().mean().clamp(min=1e-6).reciprocal()
    bc = (prediction - action).square().sum(-1)
    return -scale * q.mean() + config["actor_bc"] * (weights * bc).mean()


def td3awr_continuation(q, next_action, data_action, valid, coefficient):
    penalty = (next_action - data_action).square().sum(-1)
    return q - coefficient * valid * penalty


class History(NamedTuple):
    observations: torch.Tensor
    previous_actions: torch.Tensor
    last: torch.Tensor


def gather_history(data, anchor, burn_in, next_step):
    end = anchor + next_step
    start = np.maximum(data["episode_start"][anchor], end - burn_in)
    last = end - start
    index = np.minimum(start[:, None] + np.arange(burn_in + 1), anchor[:, None])
    observations = data["state"][index]
    actions = data["previous_action"][index]
    if next_step:
        rows = np.arange(len(anchor))
        observations[rows, last] = data["next_state"][anchor]
        actions[rows, last] = data["action"][anchor]
    return observations, actions, last


def synthetic_batch_size(batch_size, mix):
    if not 0. <= mix <= 1.:
        raise ValueError("Expected a synthetic fraction in [0, 1]")
    if mix in (0., 1.):
        return int(mix) * batch_size
    if batch_size < 2:
        raise ValueError("A partial mix requires both real and synthetic rows in each batch")
    return min(batch_size - 1, max(1, round(batch_size * mix)))


def sample_batch(real, synthetic, batch_size, mix, rng, device, burn_in=0):
    generated = synthetic_batch_size(batch_size, mix)
    sources = []
    for data, count, name in ((real, batch_size - generated, "real"), (synthetic, generated, "synthetic")):
        if count:
            if data is None:
                raise ValueError(f"A {name} dataset is required for {count} rows per batch")
            sources.append((data, rng.integers(len(data["state"]), size=count)))

    def tensor(parts, dtype=torch.float32):
        return torch.as_tensor(np.concatenate(parts), dtype=dtype, device=device)

    batch = {key: tensor([data[key][ids] for data, ids in sources])
             for key in ("action", "reward", "terminal", "next_action", "next_action_valid")}
    for key, next_step in (("state", False), ("next_state", True)):
        if burn_in:
            histories = [gather_history(data, ids, burn_in, next_step) for data, ids in sources]
            obs, actions, last = zip(*histories)
            batch[key] = History(tensor(obs), tensor(actions), tensor(last, torch.long))
        else:
            batch[key] = tensor([data[key][ids] for data, ids in sources])
    return batch


def network(in_dim, width, out_dim, layer_norm=False):
    if not layer_norm:
        return nn.Sequential(nn.Linear(in_dim, width), nn.ReLU(),
                             nn.Linear(width, width), nn.ReLU(), nn.Linear(width, out_dim))
    return nn.Sequential(nn.Linear(in_dim, width), nn.ReLU(), nn.LayerNorm(width),
                         nn.Linear(width, width), nn.ReLU(), nn.LayerNorm(width), nn.Linear(width, out_dim))


class USVRepresentation(nn.Module):
    """Adapt the collector's box attention, visual fusion and previous-action GRU."""

    output_dim = 64

    def __init__(self):
        super().__init__()
        self.box_attention = nn.MultiheadAttention(6, 1, batch_first=True)
        self.segmentation = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
                                          nn.Flatten(), nn.Linear(16 * 6 * 6, 16), nn.ReLU())
        self.vision = nn.Sequential(nn.Linear(64 + 16, 16), nn.ReLU())
        self.fusion = nn.Sequential(nn.Linear(6 + 16 + 7, 64), nn.ReLU())
        self.gru = nn.GRU(64 + 2, self.output_dim, batch_first=True)

    def forward(self, history):
        state, previous_action, last = history
        bbox, vector, camera, seg = state.flatten(0, 1).split((36, 7, 64, 108), dim=-1)
        boxes = bbox.reshape(-1, 6, 6)
        valid = boxes[..., :2].amax(-1) > .5
        keys = valid.clone()
        keys[:, 0] |= ~valid.any(-1)
        attended, _ = self.box_attention(boxes, boxes, boxes, key_padding_mask=~keys,
                                         need_weights=False)
        box_feature = (attended * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp(min=1)
        image = self.vision(torch.cat((camera, self.segmentation(seg.reshape(-1, 3, 6, 6))), -1))
        features = self.fusion(torch.cat((box_feature, image, vector), -1))
        sequence, _ = self.gru(torch.cat((features.reshape(*state.shape[:2], -1), previous_action), -1))
        return sequence[torch.arange(len(state), device=state.device), last]


class Actor(nn.Module):
    def __init__(self, state_dim, width, stochastic, recurrent, layer_norm=False):
        super().__init__()
        self.rep = USVRepresentation() if recurrent else nn.Identity()
        self.net = network(self.rep.output_dim if recurrent else state_dim, width, 2, layer_norm)
        if stochastic:
            self.log_std = nn.Parameter(torch.zeros(2))

    def forward(self, state):
        return self.net(self.rep(state)).tanh()

    def distribution(self, state):
        return Normal(self.net(self.rep(state)), self.log_std.clamp(-5, 2).exp())

    def log_prob(self, state, action):
        action = action.clamp(-.99999, .99999)
        return (self.distribution(state).log_prob(action.atanh())
                - torch.log1p(-action.square())).sum(-1)


class TwinQ(nn.Module):
    def __init__(self, state_dim, width, recurrent, layer_norm=False):
        super().__init__()
        self.rep = USVRepresentation() if recurrent else nn.Identity()
        state_dim = self.rep.output_dim if recurrent else state_dim
        self.q1 = network(state_dim + 2, width, 1, layer_norm)
        self.q2 = network(state_dim + 2, width, 1, layer_norm)

    def forward(self, state, action):
        state_features = self.rep(state).expand(*action.shape[:-1], -1)
        features = torch.cat((state_features, action), dim=-1)
        return self.q1(features).squeeze(-1), self.q2(features).squeeze(-1)

    def minimum(self, state, action):
        return torch.minimum(*self(state, action))


def optimize(optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def frozen_target(source):
    target = deepcopy(source).requires_grad_(False)
    if isinstance(target.rep, USVRepresentation):
        target.rep.gru.flatten_parameters()
    return target


@torch.no_grad()
def polyak(target, current, tau=.005):
    for dst, src in zip(target.parameters(), current.parameters()):
        dst.lerp_(src, tau)


class OfflineAgent:
    def __init__(self, state_dim, algorithm, device, width=None, gamma=.99, lr=3e-4, recurrent=False,
                 config=None):
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm {algorithm}")
        self.algorithm, self.device, self.gamma = algorithm, device, gamma
        self.config = algorithm_config(algorithm, config)
        if recurrent and state_dim != STATE_DIM:
            raise ValueError("USV recurrent policies require the shared four-sensor state")
        width = width or (128 if recurrent else 256)
        layer_norm = algorithm == "td3awr"
        self.actor = Actor(state_dim, width, stochastic=algorithm not in ("td3bc", "td3awr"),
                           recurrent=recurrent, layer_norm=layer_norm).to(device)
        self.critic = TwinQ(state_dim, width, recurrent, layer_norm).to(device)
        self.target = frozen_target(self.critic)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.step = 0
        if algorithm in ("td3bc", "td3awr"):
            self.target_actor = frozen_target(self.actor)
        if algorithm in ("iql", "td3awr", "cosiql"):
            self.value = (nn.Sequential(USVRepresentation(), network(64, width, 1, layer_norm))
                          if recurrent else network(state_dim, width, 1, layer_norm)).to(device)
            self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=lr)
        if algorithm == "cosiql":
            self.behavior = deepcopy(self.actor)
            if recurrent:
                self.behavior.rep.gru.flatten_parameters()
            self.behavior_optimizer = torch.optim.Adam(self.behavior.parameters(), lr=lr)
            self.behavior_ready = False

    def pretrain_behavior(self, batch):
        if self.algorithm != "cosiql" or self.behavior_ready:
            raise ValueError("Behavior pretraining is only available before Cos-IQL updates")
        loss = -self.behavior.log_prob(batch["state"], batch["action"]).mean()
        optimize(self.behavior_optimizer, loss)
        return loss.item()

    def finish_behavior_pretraining(self):
        self.behavior_optimizer.zero_grad(set_to_none=True)
        self.behavior.requires_grad_(False)
        self.behavior_ready = True

    @torch.no_grad()
    def action(self, state):
        if not isinstance(state, History):
            state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        return self.actor(state).cpu().numpy()

    def update(self, batch, report=True):
        if self.algorithm == "td3awr":
            return self._update_td3awr(batch, report)
        if self.algorithm == "cosiql" and not self.behavior_ready:
            raise ValueError("Cos-IQL must pretrain and freeze its behavior policy before RL")
        state, action, reward, next_state, terminal = (batch[k] for k in
                                                        ("state", "action", "reward", "next_state", "terminal"))
        self.step += 1
        logs = {}
        if self.algorithm in ("iql", "cosiql"):
            with torch.no_grad():
                q_data = self.target.minimum(state, action)
            advantage = q_data - self.value(state).squeeze(-1)
            if self.algorithm == "cosiql":
                tau = cosine_expectile(self.actor.log_prob(state, action),
                                       self.behavior.log_prob(state, action),
                                       self.config["tau_min"], self.config["tau_max"])
                expectile_weight = torch.where(advantage > 0, tau, 1-tau)
                if report:
                    logs["expectile"] = tau.item()
            else:
                expectile_weight = torch.where(advantage > 0, .7, .3)
            value_loss = (expectile_weight * advantage.square()).mean()
            optimize(self.value_optimizer, value_loss)
            if report:
                logs["value_loss"] = value_loss.item()
        with torch.no_grad():
            if self.algorithm in ("iql", "cosiql"):
                continuation = self.value(next_state).squeeze(-1)
            elif self.algorithm == "awac":
                next_action = self.actor.distribution(next_state).sample().tanh()
                continuation = self.target.minimum(next_state, next_action)
            else:
                noise = (.2 * torch.randn_like(action)).clamp(-.5, .5)
                next_action = (self.target_actor(next_state) + noise).clamp(-1, 1)
                continuation = self.target.minimum(next_state, next_action)
            target = reward + self.gamma * (1 - terminal) * continuation
        q1, q2 = self.critic(state, action)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        optimize(self.critic_optimizer, critic_loss)
        if report:
            logs["critic_loss"] = critic_loss.item()

        if self.algorithm == "td3bc":
            if self.step % 2 == 0:
                prediction = self.actor(state)
                self.critic.requires_grad_(False)
                q1, _ = self.critic(state, prediction)
                scale = 2.5 / q1.detach().abs().mean().clamp(min=1e-6)
                actor_loss = -scale * q1.mean() + F.mse_loss(prediction, action)
                optimize(self.actor_optimizer, actor_loss)
                self.critic.requires_grad_(True)
                polyak(self.target_actor, self.actor)
                polyak(self.target, self.critic)
                if report:
                    logs["actor_loss"] = actor_loss.item()
        else:
            with torch.no_grad():
                if self.algorithm in ("iql", "cosiql"):
                    weights = (3 * advantage).clamp(max=np.log(100.)).exp()
                else:
                    policy_actions = self.actor.distribution(state).sample((4,)).tanh()
                    value = self.critic.minimum(state, policy_actions).mean(0)
                    advantage = self.critic.minimum(state, action) - value
                    weights = (advantage / 1.0).clamp(max=np.log(100.)).exp()
            actor_loss = -(weights * self.actor.log_prob(state, action)).mean()
            optimize(self.actor_optimizer, actor_loss)
            polyak(self.target, self.critic)
            if report:
                logs["actor_loss"] = actor_loss.item()
        return logs

    def _update_td3awr(self, batch, report):
        """ReBRAC critic + normalized Q/advantage-weighted deterministic actor.

        USV budget is counted in critic updates. Actor, V and targets update every
        two critic steps; this scheduling differs from Unifloral's actor-first loop.
        """
        state, action = batch["state"], batch["action"]
        cfg = self.config
        self.step += 1
        with torch.no_grad():
            noise = (.2 * torch.randn_like(action)).clamp(-.5, .5)
            next_action = (self.target_actor(batch["next_state"]) + noise).clamp(-1, 1)
            continuation = self.target.minimum(batch["next_state"], next_action)
            continuation = td3awr_continuation(continuation, next_action, batch["next_action"],
                                               batch["next_action_valid"], cfg["critic_bc"])
            target = batch["reward"] + self.gamma * (1-batch["terminal"]) * continuation
        q1, q2 = self.critic(state, action)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        optimize(self.critic_optimizer, critic_loss)
        logs = dict(critic_loss=critic_loss.item()) if report else {}
        if self.step % 2 == 0:
            with torch.no_grad():
                q_data = self.critic.minimum(state, action)
                value = self.value(state).squeeze(-1)
            self.critic.requires_grad_(False)
            try:
                prediction = self.actor(state)
                q = self.critic.minimum(state, prediction)
                actor_loss = td3awr_actor_loss(q, prediction, action, q_data, value, cfg)
                optimize(self.actor_optimizer, actor_loss)
            finally:
                self.critic.requires_grad_(True)
            advantage = q_data - self.value(state).squeeze(-1)
            weight = torch.where(advantage > 0, cfg["value_expectile"], 1-cfg["value_expectile"])
            value_loss = (weight * advantage.square()).mean()
            optimize(self.value_optimizer, value_loss)
            polyak(self.target_actor, self.actor)
            polyak(self.target, self.critic)
            if report:
                logs.update(actor_loss=actor_loss.item(), value_loss=value_loss.item())
        return logs
