"""Shared rank-schedule helpers.

Groups SVD-patched linear layers into coarse blocks, parses schedule JSONs
({"t,b": rank} maps), and applies per-step / per-block rank settings to the
DynamicHybridLinear modules. FULL_RANK is a sentinel meaning "no truncation".
"""
import re
from collections import defaultdict

from sara.backbones import FULL_RANK
from sara.dynamic_linear import DynamicHybridLinear


def group_targets_by_block(all_targets, core):
    name_map = {}
    for name, mod in core.named_modules():
        if isinstance(mod, DynamicHybridLinear):
            name_map[id(mod)] = name
            mod._sara_name = name

    groups = defaultdict(list)
    # 7-block flat mapping (SDXL UNet): down=[0..2], mid=3, up=[4..6].
    # For DiT models, transformer_blocks.N keeps index N.
    pat = re.compile(
        r'(down_blocks|up_blocks|mid_block|transformer_blocks|'
        r'joint_transformer_blocks|single_transformer_blocks)\.?(\d+)?'
    )
    for m in all_targets:
        name = name_map.get(id(m), '')
        match = pat.search(name)
        if match is None: continue
        btype, idx = match.group(1), match.group(2)
        if btype == 'down_blocks' and idx is not None:
            b_id = int(idx)
        elif btype == 'up_blocks' and idx is not None:
            b_id = int(idx) + 4
        elif btype == 'mid_block':
            b_id = 3
        elif btype == 'single_transformer_blocks' and idx is not None:
            b_id = int(idx) + 100      # avoid collision with double-stream block indices
        elif idx is not None:
            b_id = int(idx)
        else:
            continue
        groups[b_id].append(m)

    return dict(sorted(groups.items()))


def apply_rank_map_step(rank_step, all_targets):
    """Step-only: same rank for all layers."""
    if rank_step >= FULL_RANK:
        for m in all_targets:
            m.use_full_weight = True
    else:
        for m in all_targets:
            rc = max(m.structural_min_rank, min(rank_step, m.max_rank_threshold))
            m._Vh_view = m.Vh_scaled[:rc, :]
            m._U_T_view = m.U_scaled_T[:rc, :]
            m.current_rank = rc
            m.use_full_weight = False


def apply_rank_map_block(rank_map_step, block_groups, all_targets):
    """Step+block: per-block rank."""
    for b_idx, mods in block_groups.items():
        r = rank_map_step.get(b_idx, FULL_RANK)
        for m in mods:
            if r >= FULL_RANK:
                m.use_full_weight = True
            else:
                rc = max(m.structural_min_rank, min(r, m.max_rank_threshold))
                m._Vh_view = m.Vh_scaled[:rc, :]
                m._U_T_view = m.U_scaled_T[:rc, :]
                m.current_rank = rc
                m.use_full_weight = False


def parse_rank_map(rank_map_dict, num_steps, block_indices):
    """{"t,b": rank} -> rank_map[t][b] = rank."""
    rm = {t: {} for t in range(num_steps)}
    for key, r in rank_map_dict.items():
        t, b = key.split(',')
        t = int(t); b = int(b)
        rm[t][b] = int(r)
    for t in range(num_steps):
        for b in block_indices:
            if b not in rm[t]:
                rm[t][b] = FULL_RANK
    return rm


def set_block_lr(all_targets, block_mods, rank):
    """Apply low-rank `rank` to the modules in block_mods; all others run full."""
    block_set = set(id(m) for m in block_mods)
    for m in all_targets:
        if id(m) in block_set:
            rc = max(m.structural_min_rank, min(rank, m.max_rank_threshold))
            m._Vh_view = m.Vh_scaled[:rc, :]
            m._U_T_view = m.U_scaled_T[:rc, :]
            m.current_rank = rc
            m.use_full_weight = False
        else:
            m.use_full_weight = True
