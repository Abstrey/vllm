# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.distributed as dist

from vllm.config import ParallelConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.fault_tolerance import ft_tp_barrier_required
from vllm.distributed.parallel_state import get_dp_group, get_tp_group, get_world_group
from vllm.v1.worker.dp_utils import should_skip_dp_coordination
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.ubatch_utils import check_ubatch_thresholds, get_num_ubatches


@dataclass(frozen=True, slots=True)
class DPSyncState:
    """What a `dispatch_cg_and_sync_dp` call agreed across DP ranks.

    Every field is identical on every rank, so callers can branch on them
    without disagreeing about whether to run a collective. Never add a per-rank
    value here.
    """

    # Per-rank token counts, for the forward context. All entries hold the
    # agreed padded count, unless `eager`, where nothing was padded.
    num_tokens_across_dp: torch.Tensor
    # Agreed uniform decode length. None means the ranks disagreed, which is an
    # answer, not "unknown".
    uniform_token_count: int | None
    # Agreed query-length bound. None disables varlen decode graphs.
    max_query_len: int | None
    # Whether the ranks agreed to run eager. A dispatch reusing this must run
    # eager too; no shape was agreed, so picking a graph per rank would diverge.
    eager: bool
    # Largest real request count scheduled on any rank before graph padding.
    num_reqs: int
    # Whether every rank's scheduler found that none of its requests can use this
    # step's drafts, so all ranks skip drafting together.
    skip_drafts: bool = False
    all_resident: bool = False
    # A different manager cannot reuse the target's graph availability proof.
    world_graph_consensus: bool = False


def _resident_graph_key(desc: BatchExecutionDescriptor) -> int:
    """Encode the exact supported FULL descriptor; zero vetoes resident replay."""
    if (
        desc.cg_mode != CUDAGraphMode.FULL
        or desc.num_tokens not in (6, 12, 18, 24, 30, 36, 42, 48)
        or desc.num_active_loras != 0
        or desc.num_ubatches != 1
        or desc.resident_only
    ):
        return 0
    key = desc.num_tokens
    for field in (desc.num_reqs, desc.uniform_token_count, desc.max_query_len):
        if field is not None and not 0 < field < 64:
            return 0
        key = (key << 6) | (field or 0)
    return key


def validate_resident_graph_config(
    enabled: bool, dp_size: int, tp_size: int, *, pp_size: int = 1,
    pcp_size: int = 1, fault_tolerance: bool = False, ubatching: bool = False,
) -> bool:
    """All workers join once at startup, including workers with the opt-in off.

    A mismatched opt-in must fail here, before it can change per-step collective
    participation. The resident twin only supports this frozen DP8/TP2 topology.
    """
    world = get_world_group()
    settings = [int(enabled), dp_size, tp_size, pp_size, pcp_size,
                int(fault_tolerance), int(ubatching), int(should_skip_dp_coordination())]
    vote = torch.tensor([settings, [-v for v in settings]], dtype=torch.int32)
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=world.cpu_group)
    lo, neg_hi = vote.tolist()
    if lo[0] != -neg_hi[0]:
        raise RuntimeError("dual33 opt-in differs across workers")
    supported = lo == [-v for v in neg_hi] and lo[1:] == [8, 2, 1, 1, 0, 0, 0] and world.world_size == 16
    if lo[0] and not supported:
        raise RuntimeError("dual33 requires consistent DP8/TP2, PP1/PCP1, no FT/DBO or skipped DP coordination")
    # The frozen ordinary B arm needs the same common mode/padding agreement.
    # Other opt-out topologies keep their existing dispatch behavior.
    return supported


def _world_dispatch_values(values: list[int]) -> torch.Tensor:
    world = get_world_group()
    votes = torch.zeros(len(values), world.world_size, dtype=torch.int32)
    votes[:, world.rank_in_group] = torch.tensor(values, dtype=torch.int32)
    dist.all_reduce(votes, op=dist.ReduceOp.SUM, group=world.cpu_group)
    return votes


def agree_resident_graph(
    manager: CudaGraphManager | None, desc: BatchExecutionDescriptor,
    dp_size: int, tp_size: int, *, sync: DPSyncState | None,
    local_ready: bool,
) -> tuple[BatchExecutionDescriptor, DPSyncState | None]:
    """Fixed two WORLD collectives after the per-lane DP collective.

    No rank branches on lane residency, graph availability or eager mode before
    joining. First agree requirements, then verify the exact available ordinary
    graph and its twin. A missing/different ordinary graph selects common eager
    padding; a missing twin or cold page selects the common ordinary FULL graph.
    """
    assert (dp_size, tp_size, get_world_group().world_size) == (8, 2, 16)
    uniform = sync.uniform_token_count if sync is not None else desc.uniform_token_count
    query = sync.max_query_len if sync is not None else desc.max_query_len
    needs = _world_dispatch_values([
        desc.cg_mode.value, desc.num_tokens, desc.num_reqs or 0, uniform or 0,
        query or 0, desc.num_active_loras, desc.num_ubatches,
        int(local_ready and sync is not None and sync.all_resident),
        int(sync is not None and sync.skip_drafts),
    ])
    width, requests = int(needs[1].max()), int(needs[2].max())
    uniform = int(needs[3, 0]) if bool(torch.all(needs[3] == needs[3, 0])) and needs[3, 0] > 0 else None
    query = int(needs[4].max()) if bool(torch.all(needs[4] > 0)) else None
    loras, ubatches = int(needs[5].max()), int(needs[6].max())
    full_allowed = bool(torch.all(needs[0] == CUDAGraphMode.FULL.value)) and bool(torch.all(needs[5] == loras)) and ubatches == 1
    eager = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE, num_tokens=width, num_reqs=requests,
        num_active_loras=desc.num_active_loras, num_ubatches=ubatches,
    )
    candidate = eager
    if full_allowed and manager is not None:
        candidate = manager.dispatch(requests, width, uniform, num_active_loras=loras, max_query_len=query)
    twin = replace(candidate, resident_only=True)
    full_available = (candidate.cg_mode == CUDAGraphMode.FULL and manager is not None
                      and candidate in manager.graphs and not candidate.resident_only)
    available = _world_dispatch_values([
        candidate.cg_mode.value, candidate.num_tokens, candidate.num_reqs or 0,
        candidate.uniform_token_count or 0, candidate.max_query_len or 0,
        candidate.num_active_loras, candidate.num_ubatches, int(full_available),
        int(full_available and _resident_graph_key(candidate) > 0 and twin in manager.graphs),
    ])
    exact = bool(torch.all(available[:7] == available[:7, :1]))
    run_full = full_allowed and exact and bool(torch.all(available[7] == 1))
    run_resident = run_full and bool(torch.all(needs[7] == 1)) and bool(torch.all(available[8] == 1))
    result = twin if run_resident else candidate if run_full else eager
    if width == 0:
        return result, None
    return result, DPSyncState(
        num_tokens_across_dp=torch.full((dp_size,), result.num_tokens, dtype=torch.int32),
        uniform_token_count=uniform, max_query_len=query,
        eager=not run_full, num_reqs=requests,
        skip_drafts=bool(torch.all(needs[8] == 1)),
        all_resident=bool(torch.all(needs[7] == 1)),
        world_graph_consensus=True,
    )


def sync_cudagraph_and_dp_padding(
    cudagraph_manager: CudaGraphManager | None,
    desired_batch_desc: BatchExecutionDescriptor,
    num_tokens: int,
    num_reqs: int,
    uniform_token_count: int | None,
    dp_size: int,
    dp_rank: int,
    max_query_len: int | None = None,
    num_active_loras: int = 0,
    parallel_config: ParallelConfig | None = None,
    allow_ubatching: bool = False,
    uniform_decode: bool = False,
    allow_skip_drafts: bool = False,
    allow_resident: bool = False,
) -> tuple[BatchExecutionDescriptor, DPSyncState | None]:
    """Coordinates the batch descriptor and DP padding across all ranks.

    Returns (synced_batch_desc, sync). `sync` is None when no rank has work.
    """
    assert dp_size > 1, "DP size must be greater than 1"
    tensor = torch.zeros(8, dp_size, dtype=torch.int32, device="cpu")
    tensor[0][dp_rank] = num_tokens
    tensor[1][dp_rank] = desired_batch_desc.cg_mode.value
    tensor[2][dp_rank] = uniform_token_count or 0  # (0 means None)
    tensor[3][dp_rank] = max_query_len or -1  # (-1 means None)
    tensor[4][dp_rank] = int(allow_ubatching)
    tensor[5][dp_rank] = num_reqs
    tensor[6][dp_rank] = int(allow_skip_drafts)
    coordinated = not should_skip_dp_coordination()
    tensor[7][dp_rank] = int(coordinated and allow_resident)
    if not coordinated:
        tensor[:] = tensor[:, dp_rank, None].clone()
    else:
        get_dp_group().cpu_all_reduce_(tensor)

    # Full width, dead slots included: returned in DPSyncState, whose
    # consumers index it by original dp_rank.
    num_tokens_across_dp_full = tensor[0]

    if parallel_config is not None and parallel_config.enable_fault_tolerance:
        # Per-step barrier over the TP cpu group: a faulted sibling stops
        # arriving, so survivors fail here on the host instead of leaving
        # an orphaned TP collective running on device.
        if ft_tp_barrier_required(parallel_config):
            dist.barrier(group=get_tp_group().cpu_group)

        if dead_dp_ranks := get_dp_group().dead_dp_ranks:
            # Drop the failed ranks' columns so the min / all(==1) agreements
            # below only see ranks that are still running.
            tensor = tensor[:, [r for r in range(dp_size) if r not in dead_dp_ranks]]

    # With dead DP ranks (FT), the dead ranks' columns were dropped above:
    # dim 1 (per-rank) of these rows covers live ranks only.
    num_tokens_across_dp = tensor[0]
    cg_mode_across_dp = tensor[1]
    uniform_token_counts_across_dp = tensor[2]
    max_query_lens_across_dp = tensor[3]
    allow_ubatching_across_dp = tensor[4]
    num_reqs_across_dp = tensor[5]
    allow_skip_drafts_across_dp = tensor[6]
    skip_drafts = bool(torch.all(allow_skip_drafts_across_dp == 1))

    # If ranks disagree on the uniform token count, or its 0 (means None) set to None
    synced_uniform_token_count: int | None = int(uniform_token_counts_across_dp[0])
    if synced_uniform_token_count == 0 or not torch.all(
        uniform_token_counts_across_dp == synced_uniform_token_count
    ):
        synced_uniform_token_count = None

    # Varlen decode graphs need the same query-length bound on every rank.
    synced_max_query_len: int | None = None
    if bool(torch.all(max_query_lens_across_dp != -1)):
        synced_max_query_len = int(max_query_lens_across_dp.max())

    if torch.all(num_tokens_across_dp == 0).item():
        synced_desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE, num_tokens=0, num_reqs=0
        )
        return synced_desc, None

    if torch.all(allow_ubatching_across_dp == 1):
        # This rank voted too, so its caller passed a config.
        assert parallel_config is not None
        # A uniform decode only if every rank runs the same uniform query
        # length, so every rank reaches the same answer here.
        uniform_decode_across_dp = uniform_decode and torch.all(
            uniform_token_counts_across_dp == (uniform_token_count or 0)
        )
        if check_ubatch_thresholds(
            parallel_config,
            # Thresholds only grow with the token count, so holding the smallest
            # rank to them holds every rank to them.
            int(num_tokens_across_dp.min()),
            uniform_decode=uniform_decode_across_dp,
        ):
            # Expert all-to-all requires every rank to split and pad equally.
            # Empty microbatches run as dummy batches.
            ubatch_num_tokens = int(num_tokens_across_dp.max())
            num_ubatches = get_num_ubatches(parallel_config)
            ubatch_desc = None
            if cudagraph_manager is not None:
                # Match a FULL microbatched CUDA graph, falling back to an eager
                # descriptor if no graph matches.
                ubatch_desc = cudagraph_manager.dispatch(
                    num_reqs,
                    ubatch_num_tokens,
                    synced_uniform_token_count,
                    num_active_loras=num_active_loras,
                    num_ubatches=num_ubatches,
                )
                if 2 * int(num_tokens_across_dp.min()) < ubatch_desc.num_tokens:
                    # If one rank has an empty second microbatch, run without
                    # CUDA graphs.
                    ubatch_desc = None
            if ubatch_desc is None:
                ubatch_desc = BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.NONE,
                    num_tokens=ubatch_num_tokens,
                    num_reqs=num_reqs,
                    num_ubatches=num_ubatches,
                )
            # Refresh the token count to include CUDA graph padding.
            ubatch_num_tokens = ubatch_desc.num_tokens
            return ubatch_desc, DPSyncState(
                num_tokens_across_dp=torch.full_like(
                    num_tokens_across_dp_full, ubatch_num_tokens
                ),
                uniform_token_count=synced_uniform_token_count,
                max_query_len=synced_max_query_len,
                eager=ubatch_desc.cg_mode == CUDAGraphMode.NONE,
                num_reqs=int(num_reqs_across_dp.max()),
                skip_drafts=skip_drafts,
            )

    synced_cg_mode = CUDAGraphMode(int(cg_mode_across_dp.min()))

    # If any rank wants to run eager, all ranks run eager
    if synced_cg_mode == CUDAGraphMode.NONE:
        return (
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=desired_batch_desc.num_active_loras,
            ),
            DPSyncState(
                num_tokens_across_dp=num_tokens_across_dp_full,
                uniform_token_count=synced_uniform_token_count,
                max_query_len=synced_max_query_len,
                eager=True,
                num_reqs=int(num_reqs_across_dp.max()),
                skip_drafts=skip_drafts,
            ),
        )

    assert cudagraph_manager is not None, (
        "cudagraph_manager should only be None during profile run, "
        "where synced_cg_mode must be NONE across all DP ranks"
    )
    synced_num_tokens = int(num_tokens_across_dp.max())

    # Dispatch for the final synced values, use num_reqs instead of synced_num_reqs
    # so we don't perform request padding for PIECEWISE graphs.
    # num_active_loras is per-rank and doesn't need cross-rank agreement.
    synced_desc = cudagraph_manager.dispatch(
        num_reqs,
        synced_num_tokens,
        synced_uniform_token_count,
        num_active_loras=num_active_loras,
        max_query_len=synced_max_query_len,
    )

    # Update num_tokens_across_dp to reflect padded size.
    num_tokens_across_dp_full[:] = synced_desc.num_tokens

    return synced_desc, DPSyncState(
        all_resident=bool(torch.all(tensor[7] == 1)),
        num_tokens_across_dp=num_tokens_across_dp_full,
        uniform_token_count=synced_uniform_token_count,
        max_query_len=synced_max_query_len,
        eager=False,
        num_reqs=int(num_reqs_across_dp.max()),
        skip_drafts=skip_drafts,
    )


def dispatch_cg_and_sync_dp(
    cudagraph_manager: CudaGraphManager | None,
    num_reqs: int,
    num_tokens: int,
    uniform_token_count: int | None,
    dp_size: int,
    dp_rank: int,
    max_query_len: int | None = None,
    need_eager: bool = False,
    num_active_loras: int = 0,
    parallel_config: ParallelConfig | None = None,
    allow_ubatching: bool = False,
    uniform_decode: bool = False,
    allow_skip_drafts: bool = False,
    allow_resident: bool = False,
    dp_sync_state: DPSyncState | None = None,
) -> tuple[BatchExecutionDescriptor, DPSyncState | None]:
    """Pick a cudagraph descriptor for this batch, agreeing it across DP ranks.

    Runs a collective when dp_size > 1 so every rank dispatches to the same
    shape. Pass `dp_sync_state` from a dispatch already made over this same batch (a
    drafter's prefill runs the target's batch shape) to reuse that agreement
    instead, with no collective.

    Args:
        cudagraph_manager: Manager to dispatch against. May be None only when
            `need_eager` is True (profile run).
        num_reqs: Requests in this rank's batch.
        num_tokens: Tokens in this rank's batch, already padded by the caller.
        uniform_token_count: Per-request token count if this rank's batch is a
            uniform decode, else None. `dp_sync_state.uniform_token_count` takes its
            place when a sync is reused, since that one is agreed across ranks.
        dp_size: Data-parallel world size. 1 skips all cross-rank work.
        dp_rank: This rank's index in the DP group.
        max_query_len: Upper bound on per-request query length, for selecting
            varlen decode graphs. None, as for a batch that is not decode-graph
            eligible, keeps the batch out of graphs that constrain it. Reusing a
            sync replaces this with `dp_sync_state.max_query_len`, including
            when it is None.
        need_eager: Force `CUDAGraphMode.NONE` instead of dispatching.
        num_active_loras: Active LoRA count for this rank. Does not need
            cross-rank agreement; it never changes a bucket's token count.
        parallel_config: Only needed for FT coordination and to decide whether
            to microbatch, so callers that do neither can leave it out.
        allow_ubatching: Whether this rank's batch may be split into
            microbatches. Agreed across ranks before it takes effect.
        uniform_decode: Whether this rank's batch is a uniform decode, used
            to pick the microbatching split.
        allow_skip_drafts: Whether this rank allows skipping drafts, because
            none of its requests can use this step's drafts. Agreed across ranks
            (all must allow it) into `DPSyncState.skip_drafts`.
        dp_sync_state: Agreement from a prior dispatch over this same batch, to reuse.
            Must come from a batch with this same padded `num_tokens` and the
            same `uniform_token_count`; `num_reqs` may differ, as neither
            depends on it. Passing a sync from a different batch is a caller
            error and trips an assert.

    Returns:
        (batch_desc, sync), where `sync` is this batch's agreement for a later
        dispatch to reuse. It is None when `dp_size` is 1 or no rank has work.

    """
    reuse_world = dp_sync_state is not None and dp_sync_state.world_graph_consensus
    reuse_eager = dp_sync_state is not None and (dp_sync_state.eager or reuse_world)

    if need_eager or reuse_eager:
        batch_desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=dp_sync_state.num_reqs if reuse_world else num_reqs,
            num_active_loras=num_active_loras,
        )
    else:
        assert cudagraph_manager is not None, (
            "cudagraph_manager should only be None during profile run, "
            "where need_eager must be True"
        )
        batch_desc = cudagraph_manager.dispatch(
            num_reqs,
            num_tokens,
            dp_sync_state.uniform_token_count if dp_sync_state else uniform_token_count,
            num_active_loras=num_active_loras,
            max_query_len=(
                dp_sync_state.max_query_len if dp_sync_state else max_query_len
            ),
        )

    if dp_size == 1:
        # all-reduce-overlap: the split is a local decision; a split step runs eager.
        if (
            allow_ubatching
            and parallel_config is not None
            and parallel_config.dbo_schedule == "all-reduce-overlap"
            and check_ubatch_thresholds(
                parallel_config, num_tokens, uniform_decode=uniform_decode
            )
        ):
            batch_desc = BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=num_active_loras,
                num_ubatches=get_num_ubatches(parallel_config),
            )
        return batch_desc, None

    if dp_sync_state is not None:
        assert dp_sync_state.num_tokens_across_dp[dp_rank] == num_tokens, (
            "reusing a DP sync taken over a different batch"
        )
        assert (
            dp_sync_state.uniform_token_count is None
            or uniform_token_count == dp_sync_state.uniform_token_count
        ), "reusing a DP sync taken over a different batch"
        if reuse_world:
            # Drafter capture inventories are not part of the target's WORLD
            # proof. Uniform eager preserves its padding without new collectives
            # or a rank-local graph/width decision. Scheduler protection stays.
            return batch_desc, replace(dp_sync_state, eager=True)
        if not dp_sync_state.eager and batch_desc.num_tokens != num_tokens:
            # Capture sizes can differ between managers, so this one may
            # pad further. Every rank pads alike, so report what will run.
            dp_sync_state = replace(
                dp_sync_state,
                num_tokens_across_dp=torch.full_like(
                    dp_sync_state.num_tokens_across_dp, batch_desc.num_tokens
                ),
            )
        return batch_desc, dp_sync_state

    return sync_cudagraph_and_dp_padding(
        cudagraph_manager,
        batch_desc,
        num_tokens,
        num_reqs,
        uniform_token_count,
        dp_size,
        dp_rank,
        max_query_len=max_query_len,
        parallel_config=parallel_config,
        num_active_loras=num_active_loras,
        allow_ubatching=allow_ubatching,
        uniform_decode=uniform_decode,
        allow_skip_drafts=allow_skip_drafts,
        allow_resident=allow_resident,
    )
