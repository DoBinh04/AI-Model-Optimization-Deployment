"""KVCacheManager kiểu PagedAttention (vLLM), mô phỏng bằng numpy.

- Bộ nhớ KV được chia thành `num_blocks` physical block, mỗi block chứa K/V của `block_size` token
  cho mọi layer/head:  kv_pool[num_blocks, 2(K/V), num_layers, block_size, num_kv_heads, head_dim]
- Mỗi sequence có một BlockTable (logical -> physical). Block được cấp phát *theo nhu cầu* khi sequence dài ra.
- Chia sẻ block giữa nhiều sequence bằng reference counting:
    * fork()           : parallel sampling / beam search — sequence con dùng chung toàn bộ block của cha.
    * prefix caching   : sequence mới có prefix (theo block đầy) trùng với block đã có -> dùng lại.
    * copy-on-write    : khi ghi vào block đang được chia sẻ (ref > 1) -> copy ra block riêng trước khi ghi.
"""
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from block_table import BlockTable


@dataclass(frozen=True)
class ModelConfig:
    name: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    dtype_bytes: int = 2  # fp16

    @property
    def bytes_per_token(self) -> int:
        # K và V, mỗi layer, mỗi head
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.dtype_bytes


# Dùng để quy đổi ra "GPU memory" thật (không cấp phát thật)
LLAMA2_7B = ModelConfig("Llama-2-7B", num_layers=32, num_kv_heads=32, head_dim=128)        # 512 KiB / token
LLAMA3_8B = ModelConfig("Llama-3-8B (GQA)", num_layers=32, num_kv_heads=8, head_dim=128)   # 128 KiB / token
# Dùng để cấp phát numpy thật (nhỏ cho nhẹ RAM) — logic giống hệt
TINY = ModelConfig("tiny-sim", num_layers=2, num_kv_heads=2, head_dim=8)


class OutOfBlocksError(RuntimeError):
    pass


class BlockAllocator:
    """Free list + reference count cho physical block."""

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self._free = deque(range(num_blocks))
        self.ref_count = np.zeros(num_blocks, dtype=np.int32)

    def allocate(self) -> int:
        if not self._free:
            raise OutOfBlocksError("hết physical block")
        b = self._free.popleft()
        assert self.ref_count[b] == 0
        self.ref_count[b] = 1
        return b

    def incref(self, b: int):
        assert self.ref_count[b] > 0, f"block {b} chưa được cấp phát"
        self.ref_count[b] += 1

    def decref(self, b: int) -> bool:
        """Giảm ref; trả True nếu block được trả về free list."""
        assert self.ref_count[b] > 0, f"double free block {b}"
        self.ref_count[b] -= 1
        if self.ref_count[b] == 0:
            self._free.append(b)
            return True
        return False

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_used(self) -> int:
        return self.num_blocks - len(self._free)


class KVCacheManager:
    def __init__(self, num_blocks: int, block_size: int = 16, model: ModelConfig = TINY,
                 account_model: Optional[ModelConfig] = None, enable_prefix_caching: bool = False,
                 materialize: bool = True, dtype=np.float16):
        """
        model         : cấu hình dùng để cấp phát numpy pool (nên nhỏ).
        account_model : cấu hình dùng để quy đổi số slot -> bytes "GPU" (vd LLAMA2_7B). Mặc định = model.
        materialize   : False -> không cấp phát numpy (chỉ mô phỏng logic, dùng cho thí nghiệm lớn).
        """
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.model = model
        self.account_model = account_model or model
        self.enable_prefix_caching = enable_prefix_caching
        self.allocator = BlockAllocator(num_blocks)
        self.kv = (np.zeros((num_blocks, 2, model.num_layers, block_size, model.num_kv_heads, model.head_dim),
                            dtype=dtype) if materialize else None)
        # số slot đã có dữ liệu trong mỗi physical block (để đo internal fragmentation)
        self.block_fill = np.zeros(num_blocks, dtype=np.int32)
        self.tables: Dict[int, BlockTable] = {}
        self.token_ids: Dict[int, List] = {}
        # prefix caching: hash(prefix tới hết block i) -> physical block
        self.prefix_cache: Dict[int, int] = {}
        self.block_hash: Dict[int, int] = {}
        self.counters = {"cow_copies": 0, "prefix_hit_blocks": 0, "blocks_allocated": 0}

    # ================================================================== helpers
    def _blocks_for(self, n_tokens: int) -> int:
        return -(-n_tokens // self.block_size)

    def _new_block(self) -> int:
        b = self.allocator.allocate()
        self.block_fill[b] = 0
        self.counters["blocks_allocated"] += 1
        return b

    def _release(self, b: int):
        if self.allocator.decref(b):
            self.block_fill[b] = 0
            h = self.block_hash.pop(b, None)
            if h is not None and self.prefix_cache.get(h) == b:
                del self.prefix_cache[h]

    def _full_block_hashes(self, token_ids: Sequence) -> List[int]:
        """Hash dạng chuỗi: h_i = hash(h_{i-1}, tokens của block i) -> 2 block chỉ trùng hash khi TOÀN BỘ prefix trùng."""
        hashes, h = [], None
        for i in range(len(token_ids) // self.block_size):
            h = hash((h, tuple(token_ids[i * self.block_size:(i + 1) * self.block_size])))
            hashes.append(h)
        return hashes

    # ================================================================== query
    @property
    def num_free_blocks(self) -> int:
        return self.allocator.num_free

    def can_allocate(self, num_tokens: int, watermark_blocks: int = 0) -> bool:
        return self._blocks_for(num_tokens) + watermark_blocks <= self.allocator.num_free

    def can_append(self, seq_id: int) -> bool:
        t = self.tables[seq_id]
        if t.num_tokens == t.capacity:
            return self.allocator.num_free >= 1
        last = t[len(t) - 1]
        return self.allocator.ref_count[last] == 1 or self.allocator.num_free >= 1  # CoW cần 1 block

    def num_tokens(self, seq_id: int) -> int:
        return self.tables[seq_id].num_tokens

    # ================================================================== allocate / append / free
    def allocate(self, seq_id: int, prompt_len: Optional[int] = None, token_ids: Optional[Sequence] = None) -> int:
        """Cấp block cho prompt. Trả về số token lấy được từ prefix cache (không cần prefill lại)."""
        if seq_id in self.tables:
            raise ValueError(f"seq {seq_id} đã tồn tại")
        if token_ids is None:
            assert prompt_len is not None
        n = len(token_ids) if token_ids is not None else prompt_len
        n_blocks = self._blocks_for(n)

        # 1) tìm các block đầy ở đầu prompt đã có trong prefix cache
        hashes = self._full_block_hashes(token_ids) if (self.enable_prefix_caching and token_ids is not None) else []
        reuse = []
        for h in hashes:
            b = self.prefix_cache.get(h)
            if b is None:
                break
            reuse.append(b)
        n_new = n_blocks - len(reuse)
        if n_new > self.allocator.num_free:  # kiểm tra trước để allocate là nguyên tử
            raise OutOfBlocksError(f"cần {n_new} block, còn {self.allocator.num_free}")

        table = BlockTable(self.block_size)
        for b in reuse:
            self.allocator.incref(b)
            table.append_block(b)
        self.counters["prefix_hit_blocks"] += len(reuse)
        for i in range(len(reuse), n_blocks):
            b = self._new_block()
            table.append_block(b)
            self.block_fill[b] = min(self.block_size, n - i * self.block_size)
            if i < len(hashes):  # block đầy -> đăng ký vào prefix cache
                self.prefix_cache[hashes[i]] = b
                self.block_hash[b] = hashes[i]
        table.num_tokens = n
        self.tables[seq_id] = table
        self.token_ids[seq_id] = list(token_ids) if token_ids is not None else [None] * n
        return len(reuse) * self.block_size

    def append_slot(self, seq_id: int, token_id=None) -> Tuple[int, int]:
        """Dành chỗ cho 1 token mới (decode step). Trả về (physical_block, offset) để ghi K/V."""
        t = self.tables[seq_id]
        pos = t.num_tokens
        if pos == t.capacity:
            t.append_block(self._new_block())          # block cũ đầy -> cấp block mới
        else:
            li = len(t) - 1
            last = t[li]
            if self.allocator.ref_count[last] > 1:     # block đang share -> copy-on-write
                new = self._new_block()
                if self.kv is not None:
                    self.kv[new] = self.kv[last]
                self.block_fill[new] = pos % self.block_size
                t.replace(li, new)
                self._release(last)
                self.counters["cow_copies"] += 1
        b, off = t.slot_of(pos)
        t.num_tokens += 1
        self.block_fill[b] = max(self.block_fill[b], off + 1)
        self.token_ids[seq_id].append(token_id)
        return b, off

    def fork(self, parent_id: int, child_id: int):
        """Sequence con dùng chung mọi block của cha (ref+1), copy-on-write khi ghi khác nhau."""
        if child_id in self.tables:
            raise ValueError(f"seq {child_id} đã tồn tại")
        t = self.tables[parent_id]
        for b in t.physical_blocks:
            self.allocator.incref(b)
        self.tables[child_id] = t.copy()
        self.token_ids[child_id] = list(self.token_ids[parent_id])

    def free(self, seq_id: int):
        t = self.tables.pop(seq_id)
        self.token_ids.pop(seq_id, None)
        for b in t.physical_blocks:
            self._release(b)

    # ================================================================== KV data
    def write_kv(self, seq_id: int, pos: int, k: np.ndarray, v: np.ndarray):
        """k, v: [num_layers, num_kv_heads, head_dim] của token thứ pos."""
        b, off = self.tables[seq_id].slot_of(pos)
        assert self.allocator.ref_count[b] == 1 or self.block_hash.get(b) is not None, \
            "ghi vào block đang share mà chưa copy-on-write"
        self.kv[b, 0, :, off] = k
        self.kv[b, 1, :, off] = v

    def write_prompt_kv(self, seq_id: int, K: np.ndarray, V: np.ndarray, start: int = 0):
        """K, V: [n, num_layers, num_kv_heads, head_dim] cho các token start..start+n-1 (vectorized)."""
        t = self.tables[seq_id]
        pos = np.arange(start, start + K.shape[0])
        blocks = np.asarray(t.physical_blocks)[pos // self.block_size]
        off = pos % self.block_size
        self.kv[blocks, 0, :, off] = K
        self.kv[blocks, 1, :, off] = V

    def gather_kv(self, seq_id: int) -> Tuple[np.ndarray, np.ndarray]:
        """Gom K/V rời rạc của sequence thành tensor liên tục [n, L, H, D] (cái mà attention kernel 'nhìn thấy')."""
        t = self.tables[seq_id]
        data = self.kv[np.asarray(t.physical_blocks)]                 # nb, 2, L, bs, H, D
        nb = data.shape[0]
        K = data[:, 0].transpose(0, 2, 1, 3, 4).reshape(nb * self.block_size, *data.shape[2:3], *data.shape[4:])
        V = data[:, 1].transpose(0, 2, 1, 3, 4).reshape(nb * self.block_size, *data.shape[2:3], *data.shape[4:])
        return K[:t.num_tokens], V[:t.num_tokens]

    # ================================================================== stats
    def usage(self) -> dict:
        used = self.allocator.num_used
        alloc_slots = used * self.block_size
        live = self.allocator.ref_count > 0
        filled = int(self.block_fill[live].sum())
        logical = sum(t.num_tokens for t in self.tables.values())
        bpt = self.account_model.bytes_per_token
        return {
            "num_seqs": len(self.tables),
            "used_blocks": used,
            "free_blocks": self.allocator.num_free,
            "allocated_slots": alloc_slots,
            "filled_slots": filled,                       # slot vật lý thực sự chứa KV (đếm 1 lần dù share)
            "logical_tokens": logical,                    # tổng độ dài các sequence (đếm trùng nếu share)
            "utilization": filled / alloc_slots if alloc_slots else 1.0,
            "sharing_factor": logical / filled if filled else 1.0,
            "allocated_bytes": alloc_slots * bpt,
            "capacity_bytes": self.num_blocks * self.block_size * bpt,
            **self.counters,
        }

    def check_invariants(self):
        """ref_count[b] == số lần b xuất hiện trong mọi block table; free list ∩ used = ∅."""
        cnt = np.zeros(self.num_blocks, dtype=np.int32)
        for t in self.tables.values():
            for b in t.physical_blocks:
                cnt[b] += 1
        assert np.array_equal(cnt, self.allocator.ref_count), "ref_count sai"
        free = set(self.allocator._free)
        assert len(free) == self.allocator.num_free, "free list có phần tử trùng"
        assert all(self.allocator.ref_count[b] == 0 for b in free), "block trong free list vẫn còn ref"
