import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


class InputUpdater(nn.Module):
    def __init__(self, width, eps, residual=False, init_gate=0.05):
        super().__init__()
        self.embedding_norm = nn.RMSNorm(width, eps=eps)
        self.hidden_norm = nn.RMSNorm(width, eps=eps)
        self.fuse = nn.Linear(2 * width, width, bias=False)
        self.input_norm = nn.RMSNorm(width, eps=eps)
        self.gate = nn.Linear(width, width, bias=False)
        self.up = nn.Linear(width, width, bias=False)
        self.down = nn.Linear(width, width, bias=False)
        self.output_norm = nn.RMSNorm(width, eps=eps)
        self.mix = nn.Parameter(torch.full((width,), float(init_gate))) if residual else None

    def forward(self, embedding, hidden):
        combined = self.fuse(torch.cat((self.embedding_norm(embedding), self.hidden_norm(hidden)), dim=-1))
        x = self.input_norm(combined)
        delta = self.output_norm(self.down(F.silu(self.gate(x)) * self.up(x)))
        if self.mix is not None:
            return embedding + self.mix * delta
        return delta


def decoder_layer(layer, hidden, rotary, mask, preceding=None, shared_kv=None):
    attn = layer.self_attn
    norm = layer.input_layernorm(hidden)
    head_shape = (*norm.shape[:-1], -1, attn.head_dim)
    query = attn.q_norm(attn.q_proj(norm).view(head_shape)).transpose(1, 2)
    if shared_kv is None:
        key = attn.k_norm(attn.k_proj(norm).view(head_shape)).transpose(1, 2)
        value = attn.v_proj(norm).view(head_shape).transpose(1, 2)
        query, key = apply_rotary_pos_emb(query, key, *rotary)
        if preceding is not None:
            key = torch.cat((preceding[0], key), dim=-2)
            value = torch.cat((preceding[1], value), dim=-2)
    else:
        query, _ = apply_rotary_pos_emb(query, query, *rotary)
        key, value = shared_kv
    groups = query.size(1) // key.size(1)
    context = F.scaled_dot_product_attention(
        query, key.repeat_interleave(groups, dim=1), value.repeat_interleave(groups, dim=1),
        attn_mask=mask, scale=attn.scaling,
    )
    hidden = hidden + attn.o_proj(context.transpose(1, 2).reshape(*norm.shape[:-1], -1))
    hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    return hidden, key, value


class FixedDepthQwen(nn.Module):
    """Shared Qwen3 layers with base-stream KV and current-token recurrence."""

    def __init__(self, backbone, loop, devices, recompute=True, residual_updater=False, init_gate=0.05,
                 loop_start=0, no_double_self=False, readout="avg", keep_layers=None, kv_map=None):
        super().__init__()
        self.backbone = backbone
        config = backbone.config
        if config.model_type != "qwen3" or getattr(config, "use_sliding_window", False):
            raise ValueError("Expected a full-attention Qwen3 checkpoint")
        model = backbone.model
        if keep_layers is not None:
            model.layers = nn.ModuleList([model.layers[i] for i in keep_layers])
            config.num_hidden_layers = len(model.layers)
        n_layers = len(model.layers)
        if not 0 <= loop_start < n_layers:
            raise ValueError(f"Expected 0 <= loop_start < {n_layers}, got {loop_start}")
        if kv_map is None:
            kv_map = list(range(n_layers))
        if len(kv_map) != n_layers:
            raise ValueError(f"Expected kv_map length {n_layers}, got {len(kv_map)}")
        slot_by_owner = {}
        self.kv_owners = []
        self.kv_slots = []
        for idx, src in enumerate(kv_map):
            if src < 0 or src > idx or kv_map[src] != src:
                raise ValueError(f"Invalid kv_map entry {idx}->{src}")
            if src == idx:
                slot_by_owner[idx] = len(slot_by_owner)
                self.kv_owners.append(True)
            else:
                self.kv_owners.append(False)
            self.kv_slots.append(slot_by_owner[src])
        self.kv_map = list(kv_map)
        self.recompute = recompute
        self.loop_start = int(loop_start)
        self.no_double_self = bool(no_double_self)
        self.readout = readout
        self.device = torch.device(devices[0])
        self.layer_devices = []
        # Embedding and LM head may share a single parameter.
        model.embed_tokens.to(self.device)
        model.rotary_emb.to(self.device)
        model.norm.to(self.device)
        backbone.lm_head.to(self.device)
        for index, layer in enumerate(model.layers):
            device = torch.device(devices[index * len(devices) // n_layers])
            self.layer_devices.append(device)
            layer.to(device)
        self.updater = None
        if loop:
            self.updater = InputUpdater(
                config.hidden_size, config.rms_norm_eps, residual=residual_updater, init_gate=init_gate,
            ).to(
                device=self.device, dtype=model.embed_tokens.weight.dtype,
            )

    @property
    def head(self):
        return self.backbone.lm_head

    def states(self, ids, depth=None, past=None, attention_mask=None):
        depth = (2 if self.updater is not None else 1) if depth is None else depth
        if depth not in (1, 2) or (depth == 2 and self.updater is None):
            raise ValueError("This checkpoint does not support the requested depth")
        model = self.backbone.model
        embedding = model.embed_tokens(ids.to(self.device))
        batch, length = ids.size(0), ids.size(1)
        offset = 0 if past is None else past[0][0].size(-2)
        if attention_mask is None:
            positions = torch.arange(offset, offset + length, device=self.device).unsqueeze(0)
            key_pos = torch.arange(offset + length, device=self.device)[None, :]
            causal = key_pos <= positions[0, :, None]
            rec_base = (key_pos < positions[0, :, None]) if self.no_double_self else causal
            recurrent = torch.cat((rec_base, torch.eye(length, dtype=torch.bool, device=self.device)), dim=-1)
        else:
            mask_dev = attention_mask.to(device=self.device, dtype=torch.bool)
            positions = (mask_dev.long().cumsum(dim=-1) - 1).clamp(min=0)[:, offset:]
            q_grid = torch.arange(offset, offset + length, device=self.device)[:, None]
            k_grid = torch.arange(offset + length, device=self.device)[None, :]
            causal_2d = k_grid <= q_grid
            rec_2d = (k_grid < q_grid) if self.no_double_self else causal_2d
            key_valid = mask_dev[:, None, None, :]
            q_valid = mask_dev[:, None, offset:, None]
            # Keep left-pad queries attending to causal pad keys so SDPA never
            # receives an all-masked row whose NaN K/V would poison later tokens.
            causal = (causal_2d[None, None, :, :] & key_valid) | (~q_valid & causal_2d[None, None, :, :])
            rec_base = (rec_2d[None, None, :, :] & key_valid) | (~q_valid & causal_2d[None, None, :, :])
            eye = torch.eye(length, dtype=torch.bool, device=self.device)[None, None, :, :].expand(batch, -1, -1, -1)
            recurrent = torch.cat((rec_base, eye), dim=-1)
        rotary = model.rotary_emb(embedding, positions)
        tables = {d: (tuple(x.to(d) for x in rotary), causal.to(d), recurrent.to(d)) for d in set(self.layer_devices)}
        base = []
        hidden = embedding
        entry = embedding
        for index, (layer, device) in enumerate(zip(model.layers, self.layer_devices)):
            if index == self.loop_start:
                entry = hidden
            rope, mask, _ = tables[device]
            slot = self.kv_slots[index]
            if self.kv_owners[index]:
                prefix = None if past is None else past[slot]
                hidden, key, value = self._layer(layer, hidden.to(device), rope, mask, prefix, None)
                base.append((key, value))
            else:
                sk, sv = base[slot]
                hidden, _, _ = self._layer(layer, hidden.to(device), rope, mask, None, (sk.to(device), sv.to(device)))
        first = model.norm(hidden.to(self.device))
        if depth == 1:
            return (first,), base
        hidden = self.updater(entry.to(self.device), first)
        pass2_kv = {}
        for index in range(self.loop_start, len(model.layers)):
            layer, device = model.layers[index], self.layer_devices[index]
            rope, causal_mask, rec_mask = tables[device]
            slot = self.kv_slots[index]
            if self.kv_owners[index]:
                prefix = base[slot]
                hidden, k2, v2 = self._layer(layer, hidden.to(device), rope, rec_mask, prefix, None)
                pass2_kv[slot] = (k2, v2)
            elif slot in pass2_kv:
                sk, sv = pass2_kv[slot]
                hidden, _, _ = self._layer(layer, hidden.to(device), rope, rec_mask, None, (sk.to(device), sv.to(device)))
            else:
                sk, sv = base[slot]
                hidden, _, _ = self._layer(layer, hidden.to(device), rope, causal_mask, None, (sk.to(device), sv.to(device)))
        return (first, model.norm(hidden.to(self.device))), base

    def _layer(self, layer, hidden, rotary, mask, prefix, shared_kv=None):
        if self.training and self.recompute and torch.is_grad_enabled():
            return checkpoint(decoder_layer, layer, hidden, rotary, mask, prefix, shared_kv, use_reentrant=False)
        return decoder_layer(layer, hidden, rotary, mask, prefix, shared_kv)


def load_student(name, revision, dtype, devices, loop, residual_updater=False, init_gate=0.05,
                 loop_start=0, no_double_self=False, readout="avg", keep_layers=None, kv_map=None):
    backbone = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype)
    return FixedDepthQwen(
        backbone, loop, devices, residual_updater=residual_updater, init_gate=init_gate,
        loop_start=loop_start, no_double_self=no_double_self, readout=readout,
        keep_layers=keep_layers, kv_map=kv_map,
    )


def log_probabilities(head, states, valid, readout="avg"):
    if readout == "last" and len(states) > 1:
        states = (states[-1],)
    logits = [head(state).float().masked_fill(~valid, -torch.inf) for state in states]
    log_probs = [F.log_softmax(x, dim=-1) for x in logits]
    if len(log_probs) == 1:
        return log_probs[0]
    # Use finite operands on invalid vocabulary rows. logaddexp(-inf, -inf)
    # would otherwise produce undefined gradients even when the row is masked.
    first, second = (x.masked_fill(~valid, 0) for x in log_probs)
    return (torch.logaddexp(first, second) - math.log(2)).masked_fill(~valid, -torch.inf)


@torch.no_grad()
def generate(student, prompt, valid, eos, limit, temperature=1.0, depth=None):
    input_ids = torch.tensor([prompt], device=student.device)
    cache = None
    answer = []
    readout = getattr(student, "readout", "avg")
    for _ in range(limit):
        states, cache = student.states(input_ids, depth=depth, past=cache)
        log_probs = log_probabilities(student.head, tuple(x[:, -1] for x in states), valid, readout=readout)
        if temperature == 0:
            input_ids = log_probs.argmax(dim=-1, keepdim=True)
        else:
            input_ids = torch.multinomial((log_probs / temperature).softmax(dim=-1), 1)
        token = input_ids.item()
        answer.append(token)
        if token in eos:
            break
    return answer


@torch.no_grad()
def generate_batch(student, prompts, valid, eos, limit, temperature=1.0, depth=None, pad_id=0):
    if len(prompts) == 1:
        return [generate(student, prompts[0], valid, eos, limit, temperature, depth)]
    width = max(len(p) for p in prompts)
    input_ids = torch.tensor(
        [[pad_id] * (width - len(p)) + list(p) for p in prompts],
        dtype=torch.long, device=student.device,
    )
    mask = torch.tensor(
        [[0] * (width - len(p)) + [1] * len(p) for p in prompts],
        dtype=torch.bool, device=student.device,
    )
    cache = None
    answers = [[] for _ in prompts]
    active = list(range(len(prompts)))
    readout = getattr(student, "readout", "avg")
    for _ in range(limit):
        states, cache = student.states(input_ids, depth=depth, past=cache, attention_mask=mask)
        log_probs = log_probabilities(student.head, tuple(x[:, -1] for x in states), valid, readout=readout)
        if temperature == 0:
            next_tokens = log_probs.argmax(dim=-1)
        else:
            next_tokens = torch.multinomial((log_probs / temperature).softmax(dim=-1), 1).squeeze(-1)
        keep = []
        for local_i, tok in enumerate(next_tokens.tolist()):
            answers[active[local_i]].append(tok)
            if tok not in eos:
                keep.append(local_i)
        if not keep:
            break
        if len(keep) < len(active):
            idx = torch.tensor(keep, dtype=torch.long, device=student.device)
            idx_by_dev = {}
            new_cache = []
            for key, value in cache:
                sel = idx_by_dev.setdefault(key.device, idx.to(key.device))
                new_cache.append((key.index_select(0, sel), value.index_select(0, sel)))
            cache = new_cache
            next_tokens = next_tokens.index_select(0, idx)
            mask = mask.index_select(0, idx)
            active = [active[k] for k in keep]
        input_ids = next_tokens.unsqueeze(-1)
        mask = torch.cat((mask, torch.ones((len(active), 1), dtype=torch.bool, device=student.device)), dim=-1)
    return answers
