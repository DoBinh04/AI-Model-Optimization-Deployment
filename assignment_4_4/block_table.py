"""BlockTable: mapping logical_block -> physical_block của MỘT sequence (giống page table trong OS).

Token thứ `pos` của sequence nằm ở:
    logical block  = pos // block_size
    offset         = pos %  block_size
    physical block = table[logical block]
Các physical block không cần liên tiếp trong bộ nhớ -> không có external fragmentation.
"""
from typing import List, Tuple


class BlockTable:
    def __init__(self, block_size: int, blocks: List[int] = None, num_tokens: int = 0):
        self.block_size = block_size
        self._blocks: List[int] = list(blocks) if blocks else []
        self.num_tokens = num_tokens

    # ---------------------------------------------------------------- mapping
    def __len__(self):
        """Số logical block."""
        return len(self._blocks)

    def __getitem__(self, logical_idx: int) -> int:
        return self._blocks[logical_idx]

    def physical(self, logical_idx: int) -> int:
        return self._blocks[logical_idx]

    @property
    def physical_blocks(self) -> List[int]:
        return list(self._blocks)

    def append_block(self, physical_id: int):
        self._blocks.append(physical_id)

    def replace(self, logical_idx: int, physical_id: int):
        """Dùng cho copy-on-write: trỏ logical block sang physical block mới."""
        self._blocks[logical_idx] = physical_id

    def pop_block(self) -> int:
        return self._blocks.pop()

    # ---------------------------------------------------------------- slot helpers
    def slot_of(self, pos: int) -> Tuple[int, int]:
        """(physical_block, offset) của token thứ pos."""
        if not 0 <= pos < self.capacity:
            raise IndexError(f"pos {pos} ngoài capacity {self.capacity}")
        return self._blocks[pos // self.block_size], pos % self.block_size

    @property
    def capacity(self) -> int:
        return len(self._blocks) * self.block_size

    @property
    def free_slots_in_last_block(self) -> int:
        return self.capacity - self.num_tokens

    def blocks_needed_for(self, num_new_tokens: int) -> int:
        """Số block phải cấp thêm để chứa num_new_tokens token nữa."""
        need = self.num_tokens + num_new_tokens - self.capacity
        return max(0, -(-need // self.block_size))

    def copy(self) -> "BlockTable":
        return BlockTable(self.block_size, self._blocks, self.num_tokens)

    def __repr__(self):
        return f"BlockTable(tokens={self.num_tokens}, logical->physical={dict(enumerate(self._blocks))})"
