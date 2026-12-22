"""The historical B/D request path. Preserve all synchronization boundaries."""

import hashlib
import time
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, repeat_kv

from .execution import MAX_NEW, UNITS
from .probe import evidence, route, vector
from .probe import score as probe_score

FRAMES = 32
MIN_VISUAL_PER_UNIT = 392
MIN_PIXELS = FRAMES * MIN_VISUAL_PER_UNIT * 32**2
PREFIX_DEPTH = 3
DEEP_VISUAL = 1568
ANCHORS_PER_UNIT = 98
PER_UNIT = 98
TIME_UNITS = 16
LOW = 1568
PLAN = {"B": (3136, 1568), "D": (3136, 0)}


def widths(arm):
    a, b = PLAN[arm]
    return [a] * 21 + [b] * 12


class TemporalSelection:
    """Cached tile indices used by both arms."""

    def __init__(self, height, width, device):
        self.height, self.width = height, width
        self.count = height * width
        if self.count < MIN_VISUAL_PER_UNIT:
            raise ValueError(
                f"Video grid {height}x{width} is too small for the 3,136 candidate policy"
            )
        grid = torch.arange(self.count).reshape(height, width)
        rows, columns = (7, 14) if width >= height else (14, 7)
        tiles = [
            tile.flatten()
            for band in grid.tensor_split(rows, 0)
            for tile in band.tensor_split(columns, 1)
        ]
        if min(len(tile) for tile in tiles) < 2:
            # Very narrow grids still get contiguous local regions with two
            # or more positions. Use serpentine order to keep row boundaries local.
            grid[1::2] = grid[1::2].flip(1)
            tiles = list(grid.flatten().tensor_split(ANCHORS_PER_UNIT))
        length = max(len(tile) for tile in tiles)
        self.tiles = torch.stack(
            [F.pad(tile, (0, length - len(tile)), value=int(tile[0])) for tile in tiles]
        ).to(device)
        self.valid = (
            torch.arange(length, device=device)[None]
            < torch.tensor([len(tile) for tile in tiles], device=device)[:, None]
        )
        prior = self.valid.float() / self.valid.sum(1, keepdim=True)
        self.coef = torch.eye(length, device=device)[None] - prior[:, None, :]
        self.indices = torch.arange(self.count, device=device)
        self.times = torch.arange(UNITS, device=device)
        self.offset = self.times[:, None] * self.count
        self.nearby = (self.times[None] - self.times[:, None]).abs() <= 1


def query_relevance(layer, hidden, rotary, suffix, video_slots):
    attn = layer.self_attn
    x = layer.input_layernorm(hidden)
    q = attn.q_norm(attn.q_proj(x[:, -suffix:]).view(1, suffix, -1, attn.head_dim)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(x).view(1, x.shape[1], -1, attn.head_dim)).transpose(1, 2)
    cos, sin = rotary
    # Apply the same interleaved M-RoPE as the native layer; pad query positions
    # by using their own rotary slice while keeping keys at every prompt position.
    q, _ = apply_rotary_pos_emb(q, q, cos[:, -suffix:], sin[:, -suffix:])
    _, k = apply_rotary_pos_emb(k, k, cos, sin)
    k = repeat_kv(k, attn.num_key_value_groups)
    logits = (q.float() @ k.float().transpose(-1, -2)) * attn.scaling
    sequence = torch.arange(x.shape[1], device=x.device)
    causal = sequence[None, :] <= sequence[-suffix:, None]
    return logits.masked_fill(~causal, -torch.inf).softmax(-1)[..., video_slots].mean((0, 1, 2))


@dataclass
class PromptState:
    hidden: torch.Tensor
    positions: torch.Tensor
    deepstack: list[torch.Tensor]
    sequence: torch.Tensor
    video_slots: torch.Tensor
    text_slots: torch.Tensor
    suffix: int
    next_position: torch.Tensor
    prefix: torch.Tensor | None
    keep: torch.Tensor | None
    selector: TemporalSelection | None


class Routed:
    """Full video and all DeepStack features through L3. No MLP skipping."""

    def __init__(self, model):
        self.model = model
        self.base = model.model
        self.text = self.base.language_model
        self.selectors = {}

    def build_prompt(self, inputs, bank, mode):
        ids = inputs.input_ids
        visual = (ids[0] == self.model.config.video_token_id).nonzero().squeeze(1)
        text = (ids[0] != self.model.config.video_token_id).nonzero().squeeze(1)
        positions, delta = self.base.get_rope_index(
            ids, video_grid_thw=inputs.video_grid_thw, attention_mask=inputs.attention_mask
        )
        suffix = min(64, ids.shape[1] - 1 - int(visual[-1]))
        if visual.numel() != bank.final.shape[0] * bank.final.shape[1] or suffix < 1:
            raise ValueError("Expected a single video followed by a nonempty text suffix")
        device = bank.final.device
        video_slots, text_slots = visual.to(device), text.to(device)
        pos = positions.to(device)
        features = bank.final.flatten(0, 1)
        taps = [tap.flatten(0, 1) for tap in bank.deepstack]
        selector = prefix = keep = None
        sequence = torch.cat((text_slots, video_slots)).sort().values
        hidden = self.text.embed_tokens(ids.to(device).index_select(1, sequence))
        hidden = hidden.index_copy(
            1, torch.searchsorted(sequence, video_slots), features.unsqueeze(0)
        )
        prompt = PromptState(
            hidden,
            pos.index_select(-1, sequence),
            taps,
            sequence,
            video_slots,
            text_slots,
            suffix,
            (ids.shape[1] + delta).to(device),
            prefix,
            keep,
            selector,
        )

        if bank.grid not in self.selectors:
            self.selectors[bank.grid] = TemporalSelection(*bank.grid, bank.final.device)
        prompt.selector = self.selectors[bank.grid]
        self.prefix_count = prompt.video_slots.numel()
        return prompt

    def run_layers(
        self,
        hidden,
        rotary,
        physical,
        cache,
        layers,
        deepstack=(),
        visual_slots=None,
        text_slots=None,
    ):
        for index in layers:
            layer = self.text.layers[index]
            hidden = layer(
                hidden,
                attention_mask=None,
                position_embeddings=rotary,
                past_key_values=cache,
                use_cache=True,
                cache_position=physical,
            )
            if index < len(deepstack):
                injected = hidden.index_select(1, visual_slots) + deepstack[index].unsqueeze(0)
                hidden = hidden.index_copy(1, visual_slots, injected)
        if layers == range(PREFIX_DEPTH):
            self.checkpoint = (hidden, rotary, physical)
        return hidden

    def logits(self, hidden):
        return self.model.lm_head(self.text.norm(hidden[:, -1:])).float()

    def prefix(self, p):
        cache = DynamicCache(config=self.text.config)
        slots = torch.searchsorted(p.sequence, p.video_slots)
        rot = self.text.rotary_emb(p.hidden, p.positions)
        phys = torch.arange(p.hidden.shape[1], device=p.hidden.device)
        h = self.run_layers(p.hidden, rot, phys, cache, range(3), p.deepstack, slots)
        sel = p.selector
        scores = query_relevance(self.text.layers[3], h, rot, p.suffix, slots)
        self.routing_scores = scores
        grid = scores.view(UNITS, sel.count)
        winner = grid[:, sel.tiles].masked_fill(~sel.valid, -torch.inf).argmax(-1)
        chosen = sel.tiles[None].expand(UNITS, -1, -1).gather(2, winner[..., None]).squeeze(-1)
        keep = (chosen + sel.offset).flatten().sort().values
        assert keep.numel() == DEEP_VISUAL
        feats = evidence(h, slots, sel, scores, chosen, keep)
        return cache, keep, feats

    def compact(self, p, keep):
        h, rot, _ = self.checkpoint
        idx = torch.cat((p.text_slots, p.video_slots[keep])).sort().values
        # DeepStack used the dense grid, i.e. p.sequence is the identity.
        assert (
            p.sequence.numel() == p.hidden.shape[1]
            and p.sequence.numel() == p.video_slots.numel() + p.text_slots.numel()
        )
        return (
            h.index_select(1, idx),
            tuple(x.index_select(1, idx) for x in rot),
            torch.arange(len(idx), device=h.device),
        )

    def read_state(self, h, p):
        # No extra decoder layers or lookahead. Four-row logit lens, last token
        # and mean suffix state. Signals for every depth use the same dimensions.
        tail = h[0, -p.suffix :]
        z = torch.stack(
            (
                tail[-1].float(),
                tail[:-20].float().mean(0) if len(tail) > 20 else tail.float().mean(0),
            )
        )
        head = F.linear(self.text.norm(h[:, -1:]), self.model.lm_head.weight[32:36])
        return z.half().cpu().numpy(), head[0, 0].float().tolist()


def prepare(processor, frames, metadata, row):
    candidates = "\n".join(f"{letter}. {option}" for letter, option in zip("ABCD", row["options"]))
    question = (
        f"{row['question']}\n{candidates}\nAnswer with only the option letter (A, B, C, or D)."
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": row["video"]},
                {"type": "text", "text": question},
            ],
        }
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    video_size = dict(processor.video_processor.size, shortest_edge=MIN_PIXELS)
    return processor(
        text=prompt,
        videos=[frames],
        video_metadata=[metadata],
        do_sample_frames=False,
        size=video_size,
        return_tensors="pt",
    )


def stamp():
    torch.cuda.synchronize()
    return perf_counter()


def select(eng, p, anchors, arm):
    """One best token per tile, plus the next 98 best non-anchors per time unit for high queries."""
    assert anchors.numel() == LOW
    assert arm in PLAN
    sel = p.selector
    matrix = eng.routing_scores.view(TIME_UNITS, sel.count)
    local = anchors.view(TIME_UNITS, PER_UNIT) - sel.offset
    order = matrix.scatter(1, local, -torch.inf).argsort(dim=1, descending=True, stable=True)
    extra = (order[:, :PER_UNIT] + sel.offset).flatten()
    return torch.cat((anchors, extra)).sort().values


def narrow(h, rot, source, target):
    # Source and target are sorted slots in original prompt coordinates.
    idx = torch.searchsorted(source, target)
    return (
        h.index_select(1, idx),
        tuple(t.index_select(1, idx) for t in rot),
        torch.arange(idx.numel(), device=h.device),
    )


def deep(eng, p, base, keep, h, rot, phys, cache, arm):
    # Independent of the single-mask choice, only the second gather differs.
    h = eng.run_layers(h, rot, phys, cache, range(3, 24))
    wide = torch.cat((p.text_slots, p.video_slots[keep])).sort().values
    if arm == "B":
        target = torch.cat((p.text_slots, p.video_slots[base])).sort().values
    elif arm == "D":
        target = p.text_slots
    else:
        raise ValueError(arm)
    h, rot, phys = narrow(h, rot, wide, target)
    h = eng.run_layers(h, rot, phys, cache, range(24, 36))
    return eng.logits(h)


def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def generate(self, logits, cache, next_position, eos, max_new_tokens):
    ids = []
    for index in range(max_new_tokens):
        token = logits[0, 0].argmax()
        number = token.item()
        if index == 0:
            first_token = time.perf_counter()
        ids.append(number)
        if number in eos or index + 1 == max_new_tokens:
            break
        hidden = self.text.embed_tokens(token.view(1, 1))
        logical = (next_position + index).unsqueeze(0).expand(3, -1, -1)
        rotary = self.text.rotary_emb(hidden, logical)
        # DynamicCache appends to each layer independently, preserving the
        # different sequence lengths before and after the compression point.
        hidden = self.run_layers(hidden, rotary, None, cache, range(len(self.text.layers)))
        logits = self.logits(hidden)
    return ids, first_token


def request(eng, proc, opt, probe, cut, row, rgb, meta, arm):
    t = stamp()
    inp = prepare(proc, rgb, meta, row)
    px = inp.pixel_values_videos.to(device=eng.model.device, dtype=eng.model.dtype)
    t1 = stamp()
    bank, backend = opt.encode(px, inp.video_grid_thw)
    t2 = stamp()
    p = eng.build_prompt(inp, bank, "risk8")
    t3 = stamp()
    prefix, base, feats = eng.prefix(p)
    state, head = eng.read_state(eng.checkpoint[0], p)
    visual = p.video_slots.numel()
    text = p.text_slots.numel()
    feats.update(visual=visual, text=text, seconds=float(meta.total_num_frames) / float(meta.fps))
    score = float(probe_score(vector(feats, head, state), probe))
    high = route(row["id"], visual, score, cut) if str(visual) in cut else None
    t4 = stamp()
    grid = eng.routing_scores.view(16, p.selector.count)
    keep = select(eng, p, base, arm)
    n = keep.numel()
    h, rot, phys = eng.compact(p, keep)
    del eng.checkpoint, eng.routing_scores
    cache = opt.arena.start(prefix, n)
    t5 = stamp()
    logits = deep(eng, p, base, keep, h, rot, phys, cache, arm)
    t6 = stamp()
    counts = cache.counts[3:].copy()
    tokens, tfirst = generate(
        eng, logits, cache, p.next_position, eng.model.generation_config.eos_token_id, MAX_NEW
    )
    answer = proc.decode(tokens, skip_special_tokens=True).strip()
    t7 = stamp()
    assert counts == [w + text for w in widths(arm)]
    assert all(cache.get_seq_length(i) == visual + text + len(tokens) - 1 for i in range(3))
    assert cache.counts[3:] == [w + text + len(tokens) - 1 for w in widths(arm)]
    idx = keep.cpu().numpy()
    anchors = base.cpu().numpy()
    assert idx[0] >= 0 and idx[-1] < visual and np.all(np.diff(idx) > 0)
    assert np.isin(anchors, idx).all() and len(np.unique(anchors)) == 1568
    cnt = np.bincount(idx // p.selector.count, minlength=16).tolist()
    assert n == PLAN[arm][0]
    assert (
        cnt == [n // 16] * 16
        and np.bincount(anchors // p.selector.count, minlength=16).tolist() == [98] * 16
    )
    sc = grid.cpu().numpy()
    assert np.isfinite(sc).all() and sc.min() >= 0
    gridshape = inp.video_grid_thw[0].tolist()
    assert gridshape[0] == 16 and len(meta.frames_indices) == 32 and backend == "graph"
    return dict(
        id=row["id"],
        video_id=row["video_id"],
        arm=arm,
        backend=backend,
        score=score,
        would_route_high=high,
        visual=visual,
        text=text,
        width=n,
        counts=cnt,
        grid=gridshape,
        actual_deep_widths=[c - text for c in counts],
        scores_hash=sha(sc),
        audit=(sc, anchors, idx),
        input_hash=sha(inp.input_ids.cpu().numpy()),
        selected_sha256=sha(idx),
        anchors_hash=sha(anchors),
        answer=answer,
        tokens=tokens,
        first_abcd=logits[0, 0, 32:36].tolist(),
        preprocess_ms=1000 * (t1 - t),
        vit_ms=1000 * (t2 - t1),
        pack_ms=1000 * (t3 - t2),
        prefix_ms=1000 * (t4 - t3),
        allocation_compact_ms=1000 * (t5 - t4),
        deep_ms=1000 * (t6 - t5),
        prefill_ms=1000 * (t6 - t3),
        first_logits_ms=1000 * (t6 - t),
        ttft_ms=1000 * (tfirst - t),
        decode_ms=1000 * (t7 - t6),
        complete_ms=1000 * (t7 - t),
    )
