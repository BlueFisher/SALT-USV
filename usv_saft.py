"""SAFT trajectory embeddings, semantic alignment, teacher forcing, and rollout."""

import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from usv_data import CONTINUE, START, TRUNCATED, Episode, load_qwen

PROMPT = (
    "Model an unmanned surface vessel searching for a life ring while avoiding obstacles. "
    "Observations include object boxes, vessel velocity, relative heading and displacement, "
    "camera features and spatial segmentation features. Each feedback token contains the "
    "previous reward and episode status with the current observation. Predict steering and "
    "normalized throttle from feedback, then reward, status and next observation from the action. "
    "Touching the target yields +10, collisions yield -1, and each step incurs a time penalty."
)
LORA_TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def mlp(in_dim, hidden, out_dim):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))


class LoRALinear(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        base = self.base(x)
        adapted = F.linear(F.linear(F.dropout(x, .1, self.training).float(), self.lora_a),
                           self.lora_b)
        return base + (2 * adapted).to(base.dtype)


class TrajectoryModel(nn.Module):
    def __init__(self, backbone, prompt_ids, state_dim, max_steps, rank=16):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        if rank:
            for parent in tuple(backbone.modules()):
                for name, child in tuple(parent.named_children()):
                    if name in LORA_TARGETS and isinstance(child, nn.Linear):
                        setattr(parent, name, LoRALinear(child, rank))
        self.register_buffer("prompt_ids", prompt_ids, persistent=False)
        h = backbone.config.hidden_size
        width = min(h, 512)
        self.state_encoder = nn.Linear(state_dim, h)
        self.reward_encoder = nn.Linear(1, h)
        self.status_encoder = nn.Embedding(4, h)
        self.action_encoder = mlp(2, width, h)
        self.fusion = mlp(3 * h, width, h)
        self.type_embedding = nn.Embedding(2, h)
        self.step_embedding = nn.Embedding(max_steps, h)
        self.action_head = mlp(h, width, 2)
        self.feedback_decoder = mlp(h, width, 3 * width)
        self.state_head = nn.Linear(width, state_dim)
        self.reward_head = nn.Linear(width, 1)
        self.status_head = nn.Linear(width, 3)
        nn.init.normal_(self.type_embedding.weight, std=.02)
        nn.init.normal_(self.step_embedding.weight, std=.02)

    def encode_feedback(self, state, reward, status):
        return self.fusion(torch.cat((self.state_encoder(state),
                                     self.reward_encoder(reward.unsqueeze(-1)),
                                     self.status_encoder(status)), dim=-1))

    def token(self, embedding, step, kind):
        embedding = embedding + self.step_embedding(step) + self.type_embedding.weight[kind]
        return embedding.to(self.backbone.get_input_embeddings().weight.dtype)

    def prompt(self, batch_size):
        return self.backbone.get_input_embeddings()(self.prompt_ids).expand(batch_size, -1, -1)

    def decode_feedback(self, hidden, state):
        reward, status, delta = self.feedback_decoder(hidden.float()).chunk(3, dim=-1)
        return self.reward_head(reward).squeeze(-1), self.status_head(status), state + self.state_head(delta)

    def forward(self, batch):
        state, action, step = (batch[k] for k in ("state", "action", "step"))
        feedback = self.encode_feedback(state, batch["prev_reward"], batch["prev_status"])
        rds = self.token(feedback, step, 0)
        actions = self.token(self.action_encoder(action), step, 1)
        prompt = self.prompt(len(state))
        inputs = torch.cat((prompt, torch.stack((rds, actions), dim=2).flatten(1, 2)), dim=1)
        valid = torch.cat((torch.ones(prompt.shape[:2], dtype=torch.bool, device=state.device),
                           batch["valid"].repeat_interleave(2, dim=1)), dim=1)
        h = self.backbone(inputs_embeds=inputs, attention_mask=valid, use_cache=False).last_hidden_state
        h = h[:, prompt.shape[1]:]
        return self.action_head(h[:, ::2].float()).tanh(), *self.decode_feedback(h[:, 1::2], state)

    def loss(self, batch, class_weights):
        action, reward, status, state = self(batch)
        mask = batch["mask"]
        losses = {
            "action": F.mse_loss(action[mask], batch["action"][mask]),
            "reward": F.mse_loss(reward[mask], batch["reward"][mask]),
            "status": F.cross_entropy(status[mask], batch["status"][mask], weight=class_weights),
            "state": F.mse_loss(state[mask], batch["next_state"][mask]),
        }
        return losses["action"] + .3 * losses["reward"] + .5 * losses["status"] + losses["state"], losses


def load_model(model_dir, device, state_dim, max_steps, rank, *, training=False):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = load_qwen(model_dir, device, training=training)
    ids = tokenizer(PROMPT, add_special_tokens=False, return_tensors="pt").input_ids[0]
    model = TrajectoryModel(model.model.language_model, ids, state_dim, max_steps, rank).to(device)
    return model, tokenizer


def scale_episode(ep, stats, reward_mean, reward_std):
    return Episode((ep.state - stats["state_mean"]) / stats["state_std"],
                   ep.action, (ep.reward - reward_mean) / reward_std, ep.status)


def batch_windows(chunks, device):
    b = len(chunks)
    n = max(end - start for _, start, end, _ in chunks)
    dim = chunks[0][0].state.shape[-1]
    fields = {key: np.zeros(shape, dtype=dtype) for key, shape, dtype in (
        ("state", (b, n, dim), np.float32), ("next_state", (b, n, dim), np.float32),
        ("action", (b, n, 2), np.float32), ("reward", (b, n), np.float32),
        ("status", (b, n), np.int64), ("prev_reward", (b, n), np.float32),
        ("prev_status", (b, n), np.int64), ("step", (b, n), np.int64),
        ("valid", (b, n), np.bool_), ("mask", (b, n), np.bool_),
    )}
    for i, (ep, start, end, overlap) in enumerate(chunks):
        size = end - start
        for key in ("state", "action", "reward", "status"):
            fields[key][i, :size] = getattr(ep, key)[start:end]
        fields["next_state"][i, :size] = ep.state[start + 1:end + 1]
        fields["step"][i, :size] = np.arange(start, end)
        fields["valid"][i, :size] = True
        fields["mask"][i, overlap:size] = True
        first = int(start == 0)
        fields["prev_status"][i, :first] = START
        fields["prev_status"][i, first:size] = ep.status[max(0, start - 1):end - 1]
        fields["prev_reward"][i, first:size] = ep.reward[max(0, start - 1):end - 1]
    return {key: torch.as_tensor(value, device=device) for key, value in fields.items()}


def descriptions(ep, t):
    state = ep.state[t]
    boxes = state[:36].reshape(6, 6)
    targets = boxes[boxes[:, 0] > .5]
    target = "No target detected."
    if len(targets):
        box = max(targets, key=lambda row: row[4] * row[5])
        side = ("left", "center", "right")[min(2, int(3 * box[2]))]
        size = "large" if box[4] * box[5] >= .02 else "small"
        target = f"A {size} target appears on the {side} of the image."
    speed = np.linalg.norm(state[36:39])
    motion = "nearly stationary" if speed < .5 else "moving slowly" if speed < 2 else "moving quickly"
    obstacles = int((boxes[:, 1] > .5).sum())
    history = "Initial observation." if t == 0 else "The previous action incurred a search time penalty."
    steer, throttle = ep.action[t]
    steering = "near neutral" if abs(steer) < .1 else "positive" if steer > 0 else "negative"
    effort = "low" if throttle < -1 / 3 else "high" if throttle > 1 / 3 else "moderate"
    return (f"{history} {target} There are {obstacles} visible obstacles. The vessel is {motion}.",
            f"Steering is {steering} with {effort} throttle.")


def alignment_loss(model, tokenizer, raw, scaled, indices):
    device = model.prompt_ids.device
    selected = [(scaled[i], t) for i, t in indices]
    state = torch.as_tensor(np.stack([ep.state[t] for ep, t in selected]), device=device)
    reward = torch.tensor([ep.reward[t - 1] if t else 0 for ep, t in selected],
                          dtype=torch.float32, device=device)
    status = torch.tensor([ep.status[t - 1] if t else START for ep, t in selected], device=device)
    action = torch.as_tensor(np.stack([ep.action[t] for ep, t in selected]), device=device)
    rds_text, action_text = zip(*(descriptions(raw[i], t) for i, t in indices))
    with torch.no_grad():
        text = tokenizer(list(rds_text + action_text), padding=True, add_special_tokens=False,
                         return_tensors="pt").to(device)
        valid = text.attention_mask.unsqueeze(-1)
        tokens = model.backbone.get_input_embeddings()(text.input_ids).float()
        targets = (tokens * valid).sum(1) / valid.sum(1)
    embeddings = torch.cat((model.encode_feedback(state, reward, status), model.action_encoder(action)))
    return (1 - F.cosine_similarity(embeddings, targets)).mean() * 2


@torch.inference_mode()
def rollout(model, initial, horizon, reward_mean, reward_std, state_min, state_max, *, progress=None):
    if not 0 < horizon <= model.step_embedding.num_embeddings:
        raise ValueError("Rollout horizon must fit the step table")
    device = model.prompt_ids.device
    state = torch.as_tensor(initial, dtype=torch.float32, device=device).reshape(1, 1, -1)
    reward = torch.zeros((1, 1), device=device)
    status = torch.full((1, 1), START, device=device)
    lo = torch.as_tensor(state_min, dtype=torch.float32, device=device)
    hi = torch.as_tensor(state_max, dtype=torch.float32, device=device)
    cache = model.backbone(inputs_embeds=model.prompt(1), use_cache=True).past_key_values
    states, actions, rewards, statuses = [initial], [], [], []
    for t in range(horizon):
        step = torch.full_like(status, t)
        token = model.token(model.encode_feedback(state, reward, status), step, 0)
        out = model.backbone(inputs_embeds=token, past_key_values=cache, use_cache=True)
        action = model.action_head(out.last_hidden_state.float()).tanh()
        token = model.token(model.action_encoder(action), step, 1)
        out = model.backbone(inputs_embeds=token, past_key_values=out.past_key_values, use_cache=True)
        cache = out.past_key_values
        reward, logits, state = model.decode_feedback(out.last_hidden_state, state)
        state = state.clamp(min=lo, max=hi)
        status = logits.argmax(-1)
        actions.append(action[0, 0].cpu().numpy())
        states.append(state[0, 0].cpu().numpy())
        rewards.append(reward.item() * reward_std + reward_mean)
        statuses.append(status.item())
        if progress is not None:
            progress(t + 1, horizon)
        if statuses[-1] != CONTINUE:
            break
    capped = statuses[-1] == CONTINUE
    if capped:
        statuses[-1] = TRUNCATED
    episode = Episode(np.asarray(states, dtype=np.float32), np.asarray(actions, dtype=np.float32),
                      np.asarray(rewards, dtype=np.float32), np.asarray(statuses, dtype=np.int64))
    return episode, capped
