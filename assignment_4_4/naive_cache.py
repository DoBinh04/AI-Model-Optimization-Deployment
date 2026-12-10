"""Baseline: naive pre-allocation (kiểu HF / FasterTransformer trước PagedAttention).

Mỗi request được cấp NGAY một vùng nhớ liên tục đủ cho `max_seq_len` token, bất kể nó thực sự dài bao nhiêu.
-> Lãng phí:
   * internal fragmentation / reservation: phần [độ dài thực, max_seq_len) không bao giờ (hoặc chưa) dùng.
   * external fragmentation: phần dư total_slots % max_seq_len không đủ cho một request.
   * không chia sẻ được: fork (parallel sampling) phải copy cả vùng.
"""
from collections import deque
from typing import Dict

import numpy as np

from kv_cache_manager import TINY, ModelConfig, OutOfBlocksError


class NaiveKVCache:
    def __init__(self, total_slots: int, max_seq_len: int = 2048, model: ModelConfig = TINY,
                 account_model: ModelConfig = None, materialize: bool = False, dtype=np.float16):
        self.total_slots = total_slots
        self.max_seq_len = max_seq_len
        self.num_regions = total_slots // max_seq_len
        self.account_model = account_model or model
        self._free = deque(range(self.num_regions))
        self.seqs: Dict[int, list] = {}   # seq_id -> [region, num_tokens]
        self.kv = (np.zeros((self.num_regions, 2, model.num_layers, max_seq_len, model.num_kv_heads, model.head_dim),
                            dtype=dtype) if materialize else None)

    def can_allocate(self, prompt_len: int) -> bool:
        return bool(self._free) and prompt_len <= self.max_seq_len

    def allocate(self, seq_id: int, prompt_len: int):
        if prompt_len > self.max_seq_len:
            raise ValueError("prompt dài hơn max_seq_len")
        if not self._free:
            raise OutOfBlocksError("hết vùng pre-allocated")
        self.seqs[seq_id] = [self._free.popleft(), prompt_len]

    def can_append(self, seq_id: int) -> bool:
        return self.seqs[seq_id][1] < self.max_seq_len

    def append_slot(self, seq_id: int):
        s = self.seqs[seq_id]
        if s[1] >= self.max_seq_len:
            raise OutOfBlocksError("vượt max_seq_len")
        s[1] += 1
        return s[0], s[1] - 1

    def fork(self, parent_id: int, child_id: int):
        """Không share được -> phải chiếm vùng mới và copy toàn bộ."""
        region, n = self.seqs[parent_id]
        if not self._free:
            raise OutOfBlocksError("hết vùng pre-allocated")
        new = self._free.popleft()
        if self.kv is not None:
            self.kv[new] = self.kv[region]
        self.seqs[child_id] = [new, n]

    def free(self, seq_id: int):
        region, _ = self.seqs.pop(seq_id)
        self._free.append(region)

    def usage(self) -> dict:
        used_regions = len(self.seqs)
        alloc = used_regions * self.max_seq_len
        filled = sum(n for _, n in self.seqs.values())
        bpt = self.account_model.bytes_per_token
        return {
            "num_seqs": used_regions,
            "allocated_slots": alloc,
            "filled_slots": filled,
            "logical_tokens": filled,
            "utilization": filled / alloc if alloc else 1.0,
            "allocated_bytes": alloc * bpt,
            "capacity_bytes": self.total_slots * bpt,
            "unusable_tail_slots": self.total_slots - self.num_regions * self.max_seq_len,
        }
