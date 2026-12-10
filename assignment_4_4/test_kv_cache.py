"""Unit test cho BlockTable / KVCacheManager:  python -m pytest -q test_kv_cache.py"""
import numpy as np
import pytest

from block_table import BlockTable
from kv_cache_manager import TINY, KVCacheManager, OutOfBlocksError
from naive_cache import NaiveKVCache

SHAPE = (TINY.num_layers, TINY.num_kv_heads, TINY.head_dim)


def rand(rng, n=None):
    s = SHAPE if n is None else (n, *SHAPE)
    return rng.standard_normal(s).astype(np.float16)


def test_block_table_mapping():
    t = BlockTable(4, blocks=[7, 2, 9], num_tokens=10)
    assert t.capacity == 12
    assert t.slot_of(0) == (7, 0)
    assert t.slot_of(5) == (2, 1)
    assert t.slot_of(9) == (9, 1)
    assert t.blocks_needed_for(2) == 0
    assert t.blocks_needed_for(3) == 1
    assert t.blocks_needed_for(7) == 2
    with pytest.raises(IndexError):
        t.slot_of(12)


def test_allocate_append_free_roundtrip():
    rng = np.random.default_rng(0)
    m = KVCacheManager(num_blocks=8, block_size=4)
    m.allocate(1, prompt_len=6)                       # 2 block
    assert m.usage()["used_blocks"] == 2
    K, V = rand(rng, 6), rand(rng, 6)
    m.write_prompt_kv(1, K, V)
    ks, vs = [K], [V]
    for _ in range(5):                                # 6 -> 11 token: cần block thứ 3
        m.append_slot(1)
        k, v = rand(rng), rand(rng)
        m.write_kv(1, m.num_tokens(1) - 1, k, v)
        ks.append(k[None])
        vs.append(v[None])
    assert m.usage()["used_blocks"] == 3
    Kg, Vg = m.gather_kv(1)
    assert np.array_equal(Kg, np.concatenate(ks)) and np.array_equal(Vg, np.concatenate(vs))
    m.check_invariants()
    m.free(1)
    assert m.num_free_blocks == 8
    m.check_invariants()


def test_out_of_blocks_is_atomic():
    m = KVCacheManager(num_blocks=3, block_size=4)
    m.allocate(1, prompt_len=8)
    with pytest.raises(OutOfBlocksError):
        m.allocate(2, prompt_len=8)                   # cần 2, còn 1 -> không được cấp gì
    assert m.num_free_blocks == 1 and 2 not in m.tables
    m.check_invariants()


def test_fork_shares_and_copy_on_write():
    rng = np.random.default_rng(1)
    m = KVCacheManager(num_blocks=16, block_size=4)
    m.allocate(0, prompt_len=6)                       # block đầy + block nửa
    K, V = rand(rng, 6), rand(rng, 6)
    m.write_prompt_kv(0, K, V)
    m.fork(0, 1)
    m.fork(0, 2)
    assert m.usage()["used_blocks"] == 2              # chưa copy gì
    assert all(m.allocator.ref_count[b] == 3 for b in m.tables[0].physical_blocks)

    new = {}
    for sid in (0, 1, 2):                             # mỗi nhánh sinh token khác nhau -> CoW block cuối
        m.append_slot(sid)
        k, v = rand(rng), rand(rng)
        m.write_kv(sid, 6, k, v)
        new[sid] = (k, v)
    # block đầu vẫn share, block cuối: 2 bản copy + bản gốc (do nhánh cuối dùng lại)
    assert m.tables[0][0] == m.tables[1][0] == m.tables[2][0]
    assert len({m.tables[s][1] for s in (0, 1, 2)}) == 3
    assert m.counters["cow_copies"] == 2
    for sid in (0, 1, 2):
        Kg, Vg = m.gather_kv(sid)
        assert np.array_equal(Kg[:6], K) and np.array_equal(Kg[6], new[sid][0])
        assert np.array_equal(Vg[6], new[sid][1])
    m.check_invariants()
    for sid in (0, 1, 2):
        m.free(sid)
    assert m.num_free_blocks == 16


def test_prefix_caching_reuses_full_blocks():
    m = KVCacheManager(num_blocks=32, block_size=4, enable_prefix_caching=True, materialize=False)
    sys_prompt = list(range(100, 112))                # 12 token = 3 block đầy
    hit_a = m.allocate(1, token_ids=sys_prompt + [1, 2])
    hit_b = m.allocate(2, token_ids=sys_prompt + [3, 4, 5])
    assert hit_a == 0 and hit_b == 12
    assert m.tables[1].physical_blocks[:3] == m.tables[2].physical_blocks[:3]
    assert m.tables[1][3] != m.tables[2][3]
    assert m.usage()["used_blocks"] == 5               # 3 share + 2 riêng
    # prefix khác ở block đầu -> không được dùng lại block sau (hash dạng chuỗi)
    hit_c = m.allocate(3, token_ids=[0] + sys_prompt[1:] + [9])
    assert hit_c == 0
    m.free(1)
    m.free(2)
    m.free(3)
    assert m.num_free_blocks == 32 and not m.prefix_cache
    m.check_invariants()


def test_naive_reserves_max_len():
    c = NaiveKVCache(total_slots=5000, max_seq_len=2048)
    assert c.num_regions == 2
    c.allocate(1, 100)
    c.allocate(2, 100)
    assert not c.can_allocate(100)
    u = c.usage()
    assert u["allocated_slots"] == 4096 and u["filled_slots"] == 200
