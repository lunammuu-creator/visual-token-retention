"""Torch reference runner for the 36-layer Qwen3-VL-8B decoder (Transformers 4.57.6).

Batch size one, a single unpadded video, SDPA and greedy decoding. One encoded
video may be reused across prompts. No changes to Transformers source are needed.
"""

from dataclasses import dataclass

import torch
from torch import Tensor
from transformers import DynamicCache
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, repeat_kv

from .cache import PrefixKV
from .schedules import SCHEDULES, widths
from .selection import Selection, coverage_select

GENERIC_PROMPT = (
    "Describe the main events, people, objects, actions, settings, and visible text in this video."
)


@dataclass(frozen=True)
class Video:
    features: Tensor
    taps: tuple[Tensor, ...]
    grid_thw: Tensor
    grid: tuple[int, int, int]  # merged spatial dimensions


@dataclass
class State:
    logits: Tensor
    cache: DynamicCache | PrefixKV
    next_position: Tensor
    selection: Selection | None


@dataclass(frozen=True)
class SharedPrefix:
    ids: Tensor
    grid_thw: Tensor
    cache: PrefixKV
    selection: Selection | None

    @property
    def slab_bytes(self):
        return self.cache.slab_bytes


def suffix_scores(layer, hidden, rotary, suffix, slots):
    """Mean attention to each video key, normalized over all causally valid keys."""
    a = layer.self_attn
    x = layer.input_layernorm(hidden)
    q = a.q_norm(a.q_proj(x[:, -suffix:]).view(1, suffix, -1, a.head_dim)).transpose(1, 2)
    k = a.k_norm(a.k_proj(x).view(1, x.shape[1], -1, a.head_dim)).transpose(1, 2)
    cos, sin = rotary
    q, _ = apply_rotary_pos_emb(q, q, cos[:, -suffix:], sin[:, -suffix:])
    _, k = apply_rotary_pos_emb(k, k, cos, sin)
    logits = (
        q.float() @ repeat_kv(k, a.num_key_value_groups).float().transpose(-1, -2)
    ) * a.scaling
    seq = torch.arange(x.shape[1], device=x.device)
    future = seq[None, :] > seq[-suffix:, None]
    return logits.masked_fill(future, -torch.inf).softmax(-1)[..., slots].mean((0, 1, 2))


def _gather(hidden, rotary, source, target):
    # Both lists contain original logical slots. Only the physical offsets change.
    idx = torch.searchsorted(source, target)
    return hidden.index_select(1, idx), tuple(t.index_select(1, idx) for t in rotary)


def _validate(selection, grid, device):
    if selection.grid != grid:
        raise ValueError("mask and video grid mismatch")
    t, h, w = grid
    for x in (selection.wide, selection.anchors):
        if x is None:
            continue
        if x.device != device or x.dtype != torch.long or x.ndim != 1 or x.numel() == 0:
            raise ValueError("expected a nonempty vector of long offsets on the model device")
        if x[0] < 0 or x[-1] >= t * h * w or not (x[1:] > x[:-1]).all():
            raise ValueError("offsets must be sorted, unique and in range")
    if selection.anchors is not None and not torch.isin(selection.anchors, selection.wide).all():
        raise ValueError("the wide selection must contain every anchor")


class RetentionRunner:
    def __init__(self, model, *, budget=196, regions=None):
        self.model = model
        self.base = model.model
        self.text = self.base.language_model
        self.device = self.text.embed_tokens.weight.device
        self.budget = budget
        self.regions = regions
        if (
            model.training
            or len(self.text.layers) != 36
            or self.text.config._attn_implementation != "sdpa"
        ):
            raise ValueError("requires a 36-layer Qwen3-VL model in eval mode with SDPA")

    @torch.inference_mode()
    def encode(self, pixels: Tensor, grid_thw: Tensor) -> Video:
        if tuple(grid_thw.shape) != (1, 3):
            raise ValueError("expected exactly one video")
        t, h, w = grid_thw[0].tolist()
        merge = self.base.config.vision_config.spatial_merge_size
        if min(t, h, w) <= 0 or h % merge or w % merge:
            raise ValueError("invalid pre-merge video grid")
        grid_thw = grid_thw.to(self.device)
        (features,), taps = self.base.get_video_features(pixels.to(self.device), grid_thw)
        if len(taps) != 3:
            raise ValueError("the first three layers require three DeepStack features")
        return Video(features, tuple(taps), grid_thw, (t, h // merge, w // merge))

    def _positions(self, ids, grid):
        pos, delta = self.base.get_rope_index(
            ids, video_grid_thw=grid, attention_mask=torch.ones_like(ids)
        )
        return pos, ids.shape[1] + delta

    def _run(self, x, rot, cache, start, end, taps=(), slots=None):
        physical = torch.arange(x.shape[1], device=x.device)
        for i in range(start, end):
            x = self.text.layers[i](
                x,
                attention_mask=None,
                position_embeddings=rot,
                past_key_values=cache,
                use_cache=True,
                cache_position=physical,
            )
            if i < len(taps):
                injected = x.index_select(1, slots) + taps[i].unsqueeze(0)
                x = x.index_copy(1, slots, injected)
        return x

    def _logits(self, x):
        return self.model.lm_head(self.text.norm(x[:, -1:])).float()

    def _early(self, video, ids, arm, selection):
        if arm not in SCHEDULES or (arm == "native" and selection is not None):
            raise ValueError("choose a valid arm and do not supply a mask for native")
        if ids.ndim != 2 or ids.shape[0] != 1 or (ids == self.model.config.image_token_id).any():
            raise ValueError("expected one video prompt without padding or images")
        visual = ids[0] == self.model.config.video_token_id
        slots = visual.nonzero().flatten()
        text = (~visual).nonzero().flatten()
        if (
            slots.numel() != len(video.features)
            or not slots.numel()
            or slots[-1] == ids.shape[1] - 1
        ):
            raise ValueError("video placeholders must match the grid and precede a text suffix")
        pos, next_pos = self._positions(ids, video.grid_thw)
        x = self.text.embed_tokens(ids).index_copy(1, slots, video.features.unsqueeze(0))
        rot = self.text.rotary_emb(x, pos)
        cache = DynamicCache(config=self.text.config)
        x = self._run(x, rot, cache, 0, 3, video.taps, slots)
        if selection is not None:
            _validate(selection, video.grid, self.device)
        elif arm != "native":
            suffix = min(64, ids.shape[1] - 1 - int(slots[-1]))
            scores = suffix_scores(self.text.layers[3], x, rot, suffix, slots)
            t, h, w = video.grid
            selection = coverage_select(
                scores.view(t, h * w), h, w, budget=self.budget, regions=self.regions
            )
        return x, rot, cache, selection, slots, text, next_pos

    def _later(self, x, rot, cache, selection, slots, text, arm):
        source = torch.arange(x.shape[1], device=self.device)
        if arm == "native":
            return self._run(x, rot, cache, 3, 36)
        start = 3
        for stop, kind in SCHEDULES[arm][1:]:
            if kind == "none":
                target = text
            else:
                chosen = getattr(selection, kind)
                if chosen is None:
                    raise ValueError(f"{arm} requires regional anchors")
                target = torch.cat((text, slots[chosen])).sort().values
            x, rot = _gather(x, rot, source, target)
            x = self._run(x, rot, cache, start, stop)
            source, start = target, stop
        return x

    @torch.inference_mode()
    def select(self, video: Video, ids: Tensor) -> Selection:
        """Compute a transferable mask with just the first three decoder layers."""
        return self._early(video, ids.to(self.device), "D", None)[3]

    @torch.inference_mode()
    def prefill(
        self, video: Video, ids: Tensor, arm="D", selection: Selection | None = None
    ) -> State:
        """Use the target prompt for scoring unless given a mask from the same video."""
        x, rot, cache, sel, slots, text, pos = self._early(
            video, ids.to(self.device), arm, selection
        )
        x = self._later(x, rot, cache, sel, slots, text, arm)
        return State(self._logits(x), cache, pos, sel)

    @torch.inference_mode()
    def build_prefix(
        self, video: Video, selector_ids: Tensor, arm="D", *, tail=256
    ) -> SharedPrefix:
        """Score with a generic prompt, then exclude its entire suffix from stored KV."""
        ids = selector_ids.to(self.device)
        x, rot, early, sel, slots, text, _ = self._early(video, ids, arm, None)
        ends = (ids[0] == self.model.config.vision_end_token_id).nonzero().flatten()
        if not ends.numel() or ends[-1] <= slots[-1] or ends[-1] >= ids.shape[1] - 1:
            raise ValueError("expected a prompt ending after the last vision_end marker")
        boundary = int(ends[-1]) + 1
        text = text[text < boundary]
        counts = (
            widths(arm, len(slots), len(sel.wide), len(sel.anchors))
            if sel
            else widths("native", len(slots))
        )
        cfg = self.text.config
        cache = PrefixKV(
            [w + len(text) for w in counts],
            tail,
            cfg.num_key_value_heads,
            cfg.head_dim,
            device=self.device,
            dtype=x.dtype,
        )
        for i in range(3):
            layer = early.layers[i]
            cache.update(layer.keys[:, :, :boundary], layer.values[:, :, :boundary], i)
        self._later(
            x[:, :boundary], tuple(t[:, :boundary] for t in rot), cache, sel, slots, text, arm
        )
        cache.seal()
        return SharedPrefix(ids[:, :boundary].clone(), video.grid_thw, cache, sel)

    @torch.inference_mode()
    def resume(self, prefix: SharedPrefix, suffix_ids: Tensor) -> State:
        """Append one independent question. Calling again invalidates the previous tail."""
        cache = prefix.cache
        if (
            suffix_ids.ndim != 2
            or suffix_ids.shape[0] != 1
            or not 0 < suffix_ids.shape[1] <= cache.tail
        ):
            raise ValueError("expected one nonempty question within the KV tail capacity")
        suffix_ids = suffix_ids.to(self.device)
        if any(
            (suffix_ids == i).any()
            for i in (self.model.config.video_token_id, self.model.config.image_token_id)
        ):
            raise ValueError("the question suffix may not contain additional media")
        ids = torch.cat((prefix.ids, suffix_ids), dim=1)
        positions, next_pos = self._positions(ids, prefix.grid_thw)
        x = self.text.embed_tokens(suffix_ids)
        n = x.shape[1]
        rot = self.text.rotary_emb(x, positions[:, :, -n:])
        cache.reset()
        # The full prefix is visible. Within the new tail only previous and current
        # positions are visible. Physical prefix lengths differ across layers.
        masks = {}
        for i, layer in enumerate(self.text.layers):
            length = cache.bounds[i]
            if length not in masks:
                q = torch.arange(n, device=self.device)[:, None] + length
                k = torch.arange(n + length, device=self.device)[None, :]
                masks[length] = (k <= q)[None, None]
            x = layer(
                x,
                attention_mask=masks[length],
                position_embeddings=rot,
                past_key_values=cache,
                use_cache=True,
            )
        return State(self._logits(x), cache, next_pos, prefix.selection)

    @torch.inference_mode()
    def generate(self, state: State, max_new_tokens: int = 8) -> list[int]:
        """Greedy generation. Consumes the supplied prefill state and mutates its KV."""
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        cache = state.cache
        if (
            isinstance(cache, PrefixKV)
            and cache.counts[0] - cache.bounds[0] + max_new_tokens - 1 > cache.tail
        ):
            raise ValueError("question and answer exceed the reserved tail capacity")
        eos = self.model.generation_config.eos_token_id
        stops = set(eos if isinstance(eos, (list, tuple)) else [eos])
        tokens = []
        logits = state.logits
        for step in range(max_new_tokens):
            token = logits[0, 0].argmax()
            tokens.append(int(token))
            if tokens[-1] in stops or step + 1 == max_new_tokens:
                break
            x = self.text.embed_tokens(token.reshape(1, 1))
            logical = (state.next_position + step).unsqueeze(0).expand(3, -1, -1)
            rot = self.text.rotary_emb(x, logical)
            x = self._run(x, rot, cache, 0, 36)
            logits = self._logits(x)
        return tokens
