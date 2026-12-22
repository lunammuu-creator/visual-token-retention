"""Serial prefix reuse with different physical KV lengths across decoder layers."""

from collections import OrderedDict
from collections.abc import Callable, Sequence
from itertools import groupby
from typing import Generic, Protocol, TypeVar

import torch
from torch import Tensor


class PrefixKV:
    """Reserve a fixed prefix and a reusable question/answer tail at each layer.

    A reset changes visible lengths. Old tail bytes are never attended to.
    One instance is for a single video and one request at a time.
    """

    def __init__(
        self,
        bounds: Sequence[int],
        tail: int,
        heads: int,
        head_dim: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ):
        if not bounds or min(*bounds, tail, heads, head_dim) <= 0:
            raise ValueError("expected positive prefix lengths, capacity and head dimensions")
        self.bounds = tuple(bounds)
        self.tail = tail
        self.counts = [0] * len(bounds)
        self._sealed = False
        self._layers = []
        # One allocation per run of equal-length layers, no full-width padding.
        for length, group in groupby(bounds):
            depth = sum(1 for _ in group)
            slab = torch.empty(
                (depth, 2, 1, heads, length + tail, head_dim), device=device, dtype=dtype
            )
            self._layers.extend(layer.unbind(0) for layer in slab.unbind(0))
        self.slab_bytes = self.required_bytes(bounds, tail, heads, head_dim, dtype)

    @staticmethod
    def required_bytes(bounds, tail, heads, head_dim, dtype):
        return (sum(bounds) + len(bounds) * tail) * 2 * heads * head_dim * dtype.itemsize

    def get_seq_length(self, layer_idx=0):
        return self.counts[layer_idx]

    def update(self, key: Tensor, value: Tensor, layer_idx: int, cache_kwargs=None):
        start = self.counts[layer_idx]
        end = start + key.shape[-2]
        k, v = self._layers[layer_idx]
        if (self._sealed and start < self.bounds[layer_idx]) or end > k.shape[-2]:
            raise ValueError("cache write would overwrite the prefix or exceed tail capacity")
        if key.shape != value.shape or key.shape != k[:, :, start:end].shape:
            raise ValueError("invalid key or value shape")
        k[:, :, start:end].copy_(key)
        v[:, :, start:end].copy_(value)
        self.counts[layer_idx] = end
        return k[:, :, :end], v[:, :, :end]

    def seal(self):
        if self._sealed or tuple(self.counts) != self.bounds:
            raise RuntimeError("cache must contain exactly the complete video prefix")
        self._sealed = True

    def reset(self):
        if not self._sealed:
            raise RuntimeError("cannot reuse a prefix until all layers have been written")
        self.counts = list(self.bounds)


class _Sized(Protocol):
    slab_bytes: int


T = TypeVar("T", bound=_Sized)


class ByteLRU(Generic[T]):
    """Evict before allocation. The budget measures KV slabs, not total GPU memory."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.used = 0
        self._data: OrderedDict[str, T] = OrderedDict()

    def get(self, key: str) -> T | None:
        value = self._data.get(key)
        if value is not None:
            self._data.move_to_end(key)
        return value

    def admit(self, key: str, size: int, build: Callable[[], T]) -> list[str]:
        """Reserve space, build and insert one item. Return evicted keys in order."""
        if key in self._data:
            raise KeyError("duplicate key")
        if not 0 < size <= self.capacity:
            raise ValueError("entry cannot fit in the KV budget")
        evicted = []
        while self.used + size > self.capacity:
            old, item = self._data.popitem(last=False)
            self.used -= item.slab_bytes
            evicted.append(old)
            del item
        value = build()
        if value.slab_bytes != size:
            raise ValueError("allocated KV bytes differ from the reservation")
        self._data[key] = value
        self.used += size
        return evicted
