"""ViT CUDA Graphs and preallocated decoder KV from the GB10 B/D run.

Only the vision tower is captured. Graph outputs alias static storage until
the next replay of that grid. The runner consumes them serially.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision

MAX_NEW = 8
UNITS = 16


def vision_block(block, x, cos, sin):
    """Run the native block with temporal units as a batch of independent grids."""
    attn = block.attn
    batch, length, hidden = x.shape
    qkv = attn.qkv(block.norm1(x)).view(batch, length, 3, attn.num_heads, attn.head_dim)
    q, k, v = qkv.unbind(2)
    q, k = apply_rotary_pos_emb_vision(
        q.reshape(batch * length, attn.num_heads, -1),
        k.reshape(batch * length, attn.num_heads, -1),
        cos.flatten(0, 1),
        sin.flatten(0, 1),
    )
    q = q.view(batch, length, attn.num_heads, -1).transpose(1, 2)
    k = k.view(batch, length, attn.num_heads, -1).transpose(1, 2)
    y = F.scaled_dot_product_attention(q, k, v.transpose(1, 2), scale=attn.scaling)
    x = x + attn.proj(y.transpose(1, 2).reshape(batch, length, hidden))
    return x + block.mlp(block.norm2(x))


@dataclass
class VisionState:
    final: torch.Tensor
    deepstack: list[torch.Tensor]
    exact: torch.Tensor
    grid: tuple[int, int]


def encode_video(vision, pixels, grid, mode):
    """Eager control. Only the dense path is used for warm-up here."""
    time, height, width = grid[0].tolist()
    if mode != "native" or time != 16 or height % 2 or width % 2 or vision.spatial_merge_size != 2:
        raise ValueError("Expected dense 32-frame input with a 2x2 merger")
    x = vision.patch_embed(pixels) + vision.fast_pos_embed_interpolate(grid)
    x = x.reshape(time, height * width, -1)
    rope = vision.rot_pos_emb(grid).reshape(time, height * width, -1)
    rope = torch.cat((rope, rope), dim=-1)
    cos, sin = rope.cos(), rope.sin()
    visual_taps = dict(zip(vision.deepstack_visual_indexes, vision.deepstack_merger_list))
    for block in vision.blocks[:2]:
        x = vision_block(block, x, cos, sin)
    units = torch.arange(time, device=x.device)
    x, cos, sin = x[units], cos[units], sin[units]
    taps = []
    for i, block in enumerate(vision.blocks[2:], 2):
        x = vision_block(block, x, cos, sin)
        if i in visual_taps:
            taps.append(visual_taps[i](x.flatten(0, 1)).reshape(time, height * width // 4, -1))
    out = vision.merger(x.flatten(0, 1)).reshape(time, height * width // 4, -1)
    return VisionState(out, taps, units, (height // 2, width // 2))


class FixedKVArena:
    """Single-request two-bin storage. Padding is never attended. No K/V is reused across questions."""

    def __init__(self, model, text_limit):
        self.pools = {}
        cap = ((text_limit + MAX_NEW + 127) // 128) * 128
        config = model.model.language_model.config
        assert config.num_key_value_heads == 8 and config.head_dim == 128
        for width in (1568, 4704):
            self.pools[width] = torch.empty(
                (33, 2, 1, 8, width + cap, 128), dtype=model.dtype, device=model.device
            )

    def start(self, prefix, width):
        return KVSession(prefix, self.pools[width])


class KVSession:
    def __init__(self, base, buf):
        self.buf = buf
        self.base = base
        self.counts = [0] * 36

    def update(self, k, v, layer_idx, cache_kwargs=None):
        if layer_idx < 3:
            return self.base.update(k, v, layer_idx, cache_kwargs)
        start = self.counts[layer_idx]
        end = start + k.shape[-2]
        K, V = self.buf[layer_idx - 3].unbind(0)
        assert end <= K.shape[-2]
        K[:, :, start:end, :].copy_(k)
        V[:, :, start:end, :].copy_(v)
        self.counts[layer_idx] = end
        return K[:, :, :end, :], V[:, :, :end, :]

    def get_seq_length(self, layer_idx=0):
        return self.base.get_seq_length(layer_idx) if layer_idx < 3 else self.counts[layer_idx]


class VisionPlan:
    """Capture ViT per input grid, not per video. CUDA replay always receives fresh pixels."""

    def __init__(self, vision, pixels, grid):
        self.grid = tuple(grid[0].tolist())
        t, h, w = self.grid
        assert t == 16 and h % 2 == 0 and w % 2 == 0
        self.vision = vision
        self.merged = (h // 2, w // 2)
        self.static = torch.empty_like(pixels)
        self.static.copy_(pixels)
        self.pos = vision.fast_pos_embed_interpolate(grid)
        rope = vision.rot_pos_emb(grid).reshape(t, h * w, -1)
        rope = torch.cat((rope, rope), dim=-1)
        self.cos, self.sin = rope.cos(), rope.sin()
        self.taps = dict(zip(vision.deepstack_visual_indexes, vision.deepstack_merger_list))
        self.exact = torch.arange(t, device=pixels.device)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self.compute()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        self.graph = None
        self.error = None
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=side):
                self.out = self.compute()
            self.graph = g
        except RuntimeError as ex:
            self.error = str(ex)[:450]
            print("CUDA graph unavailable; position-cache execution", self.error, flush=True)

    def compute(self):
        t, h, w = self.grid
        x = (self.vision.patch_embed(self.static) + self.pos).reshape(t, h * w, -1)
        taps = []
        for i, block in enumerate(self.vision.blocks):
            x = vision_block(block, x, self.cos, self.sin)
            if i in self.taps:
                taps.append(self.taps[i](x.flatten(0, 1)).reshape(t, h * w // 4, -1))
        v = self.vision.merger(x.flatten(0, 1)).reshape(t, h * w // 4, -1)
        return VisionState(v, taps, self.exact, self.merged)

    def run(self, pixels):
        self.static.copy_(pixels)
        if self.graph is not None:
            self.graph.replay()
            return self.out
        return self.compute()


class Optimizer:
    def __init__(self, model, max_text):
        self.vision = model.model.visual
        self.plans = {}
        self.arena = FixedKVArena(model, max_text)

    def warm(self, pixels, grid):
        key = tuple(grid[0].tolist())
        if key in self.plans:
            return
        plan = VisionPlan(self.vision, pixels, grid)
        # Perturb the input to guard against accidentally reusing captured pixels.
        x = pixels.roll(1, dims=0)
        ground = encode_video(self.vision, x, grid, "native")
        real = plan.run(x)
        assert len(real.deepstack) == len(ground.deepstack) == 3
        assert all(
            torch.equal(a, b)
            for a, b in zip([real.final, *real.deepstack], [ground.final, *ground.deepstack])
        )
        self.plans[key] = plan

    def encode(self, pixels, grid):
        p = self.plans.get(tuple(grid[0].tolist()))
        if p is None:
            return encode_video(self.vision, pixels, grid, "native"), "eager"
        return p.run(pixels), ("graph" if p.graph is not None else "position_cache")


def create_optimizer(model):
    """Match the original arena allocations, including the two unused legacy pools."""
    opt = Optimizer(model, 1024)
    pool = opt.arena.pools[1568]
    opt.arena.pools[3136] = pool.new_empty((*pool.shape[:-2], pool.shape[-2] + 3136 - 1568, 128))
    return opt
