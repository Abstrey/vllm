# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
import time
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHashWithGroupId,
    get_block_hash,
    get_group_id,
    KVCacheBlock,
    KVCacheBlockCopy,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    HiSparseHotManager,
    HiSparseResidentManager,
    HiSparseSourceManager,
    SingleTypeKVCacheManager,
)
from vllm.v1.hisparse.types import (
    ACTIVE_TAIL_PAGES,
    SparseKVOffloadCommand,
    SparseKVPageTransfer,
    SparseKVResidencyUpdate,
    SparseKVRowMirror,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
)
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager


@dataclass(slots=True)
class _PendingPublication:
    request: Request
    num_computed_tokens: int
    num_pages: int
    retention_interval: int | None
    replay_boundaries: Sequence[int]
    detached_blocks: list[KVCacheBlock] | None = None
    num_cached_blocks: int = 0


@dataclass(slots=True)
class _HiSparseRequestState:
    """Residency bookkeeping for one request.

    A resident page moves through three states: dirty (only the GPU copy
    exists), clean (`valid_pages`: the host copy is complete) and unpinned
    (`unpinned_pages`: clean, and its allocation reference was released so
    the pool may reuse it). `pinned_clean` tracks clean pages still holding
    their reference, which only happens before the request can read from host.
    """

    valid_pages: set[int] = field(default_factory=set)
    ready_prefix_pages: int = 0
    pending_pages: dict[int, int] = field(default_factory=dict)
    publication: _PendingPublication | None = None
    copies_recorded_blocks: int = 0
    pinned_clean: set[int] = field(default_factory=set)
    unpinned_pages: set[int] = field(default_factory=set)
    # Prefix pages whose GPU copies are adopted after the admitting allocation.
    pages_to_adopt: int = 0
    # The worker holds this request's residency for every page below
    # synced_pages, except the stale pages changed since it was sent.
    synced_pages: int = 0
    stale_pages: set[int] = field(default_factory=set)


@dataclass(slots=True)
class _PendingSpill:
    transfer_id: int
    page: tuple[str, int]
    request_state: _HiSparseRequestState
    host_block: KVCacheBlock
    resident_blocks: tuple[KVCacheBlock, ...]
    restore: bool = False
    expected_worker_completions: int = 0
    worker_completions: int = 0
    enqueue_applied: bool = False


class HiSparseCoordinator:
    """Own HiSparse host allocation, host publication, spills, and GPU residency.

    GPU-resident pages are a write-back cache of the host tier. Once a page's
    host copy is durable and its owner can read from host (it has, or has
    asked for, a hot region), the page's allocation reference is released with
    `BlockPool.unpin_blocks`: the block keeps being read, but the pool counts
    it as free and may hand it out, at which point the owner stops reading it.
    Residency changes reach the worker through `take_residency_updates`, not
    the block table, which stays append-only.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        managers: tuple[SingleTypeKVCacheManager, ...],
        max_model_len: int,
        *,
        num_reprefillable_tokens: int,
        import_step_tokens: int = 0,
    ) -> None:
        # Spec decode step tokens an import needs beyond its sequence.
        self.import_step_tokens = import_step_tokens
        self.num_reprefillable_tokens = num_reprefillable_tokens
        groups = kv_cache_config.kv_cache_groups

        resident_managers: list[HiSparseResidentManager] = []
        hot_managers: list[HiSparseHotManager] = []
        resident_group_ids: list[int] = []
        for group_id, (group, manager) in enumerate(zip(groups, managers)):
            if isinstance(manager, HiSparseResidentManager):
                resident_managers.append(manager)
                resident_group_ids.append(group_id)
                assert not group.host_resident
            if isinstance(manager, HiSparseHotManager):
                hot_managers.append(manager)
                assert not group.host_resident
            if isinstance(manager, (HiSparseHotManager, HiSparseResidentManager)):
                manager.coordinator = self
        self.resident_managers = tuple(resident_managers)
        self.hot_managers = tuple(hot_managers)
        self.host_manager: HiSparseSourceManager | None = None
        self.host_group_id: int | None = None
        self.max_spill_pages = 0
        for group_id, manager in enumerate(managers):
            if isinstance(manager, HiSparseSourceManager):
                if self.host_manager is not None:
                    raise ValueError("Only one HiSparse host group is supported.")
                num_host_blocks = kv_cache_config.hisparse_host_num_blocks
                if num_host_blocks is None:
                    raise ValueError("HiSparse host group needs host capacity.")
                self.host_group_id = group_id
                self.host_manager = manager
                manager.coordinator = self
                manager.bind_host_pool(num_host_blocks)
        # Non-HiSparse groups (Indexer on GLM) sharing the device pool.
        self._index_groups = {
            i for i, m in enumerate(managers)
            if self.host_manager is not None
            and self.resident_managers
            and not isinstance(m, (HiSparseSourceManager, HiSparseResidentManager, HiSparseHotManager))
            and m.block_pool is self.gpu_pool
            and m.block_size == self.host_manager.block_size
        }
        self.transition_watermark = 0
        if self.resident_managers:
            assert self.host_manager is not None
            assert self.host_group_id is not None
            if self.host_group_id > min(resident_group_ids):
                raise ValueError("HiSparse host group must precede resident groups.")
            resident_block_sizes = {
                manager.block_size for manager in self.resident_managers
            }
            if len(resident_block_sizes) != 1:
                raise ValueError(
                    "HiSparse resident cache groups must use one block size."
                )
            resident_block_size = resident_block_sizes.pop()
            if self.host_manager.block_size != resident_block_size:
                raise ValueError("HiSparse host and resident block sizes must match.")
            self.max_spill_pages = max_model_len // resident_block_size
            # Requests start reading from host once the shared pool runs this
            # low, so admissions find evictable pages rather than pinned ones.
            hot_cost = sum(manager.blocks_per_request for manager in hot_managers)
            self.transition_watermark = max(hot_cost, kv_cache_config.num_blocks // 10)

        # Host copies handed to the worker, by destination block id, until it
        # reports having run them.
        self._retained_copies: dict[int, tuple[KVCacheBlock, KVCacheBlock]] = {}
        # request -> prefix length an external load is still filling in.
        self._pending_imports: dict[str, int] = {}
        # request -> full-sequence host pages of an admitted import. A waiting
        # import holds host pages and is never preempted, so the pages it has
        # yet to allocate stay reserved against later admissions.
        self._import_pages: dict[str, int] = {}
        self._import_reservations: dict[str, int] = {}
        self._num_reserved_import_pages = 0
        # The import the admission gate last sized, kept for its allocation.
        self._sized_import: tuple[str, int] | None = None
        # Requests whose resident pages were all non-null when last scanned.
        # Pages only become null at admission or import (before the first
        # scan) and when the pool reuses an unpinned page (_lose_page).
        self._resident_requests: set[str] = set()
        self.spills_to_send: list[SparseKVPageTransfer] = []
        self.pending_spills: dict[int, _PendingSpill] = {}
        self.request_states: dict[str, _HiSparseRequestState] = {}
        self.next_spill_id = 0
        # Published host block hash -> GPU copies of that page, readable until
        # the pool reuses them. Lets a host prefix hit come back GPU-resident.
        self.copies: dict[BlockHashWithGroupId, tuple[KVCacheBlock, ...]] = {}
        self._copy_by_block: dict[int, BlockHashWithGroupId] = {}
        # Unpinned GPU block id -> (request, page) pairs still reading it.
        self._owners: dict[int, tuple[tuple[str, int], ...]] = {}
        self._reuse_watcher = self._on_block_reused

    @property
    def gpu_pool(self) -> BlockPool:
        return self.resident_managers[0].block_pool

    def _num_resident_pages(self, request_id: str) -> int:
        return min(
            len(manager.req_to_blocks.get(request_id, ()))
            for manager in self.resident_managers
        )

    def _get_request_state(self, request_id: str) -> _HiSparseRequestState:
        state = self.request_states.get(request_id)
        if state is None:
            state = _HiSparseRequestState()
            self.request_states[request_id] = state
        return state

    def commit_computed_blocks(self, request_id: str, num_host_pages: int) -> None:
        """Account for a prefix hit on host pages the request now references."""
        self._resident_requests.discard(request_id)
        if not self.resident_managers or self.host_manager is None:
            return
        host_blocks = self.host_manager.req_to_blocks.get(request_id, ())
        num_host_pages = min(num_host_pages, len(host_blocks))
        if num_host_pages == 0:
            return
        state = self._get_request_state(request_id)
        state.valid_pages.update(range(num_host_pages))
        state.ready_prefix_pages = max(num_host_pages, state.ready_prefix_pages)
        # Adopting pins copies out of the free pool, so it must wait until the
        # allocation admission counted on has run (see update_residency).
        state.pages_to_adopt = max(state.pages_to_adopt, num_host_pages)
        state.copies_recorded_blocks = max(state.copies_recorded_blocks, num_host_pages)

    def take_host_block_copies(self) -> tuple[KVCacheBlockCopy, ...]:
        """Drain host copy-on-write work, retaining both endpoints.

        The worker runs the copies in the step that carries them, so the
        endpoints are released when that step's output comes back.
        """
        if self.host_manager is None:
            return ()
        pairs = self.host_manager.take_host_cow_copies()
        for source_block, cow_block in pairs:
            self._retained_copies[cow_block.block_id] = (source_block, cow_block)
        return tuple(
            KVCacheBlockCopy(
                src_block_id=source_block.block_id,
                dst_block_id=cow_block.block_id,
            )
            for source_block, cow_block in pairs
        )

    def release_completed_host_copies(self, dst_block_ids: Iterable[int]) -> None:
        """Release the endpoints of host copies the worker reports having run."""
        blocks: list[KVCacheBlock] = []
        for dst_block_id in dst_block_ids:
            pair = self._retained_copies.pop(dst_block_id, None)
            if pair is not None:
                blocks.extend(pair)
        if not blocks:
            return
        assert self.host_manager is not None
        self.host_manager.block_pool.free_blocks(reversed(blocks))

    def get_host_block_pool(self) -> BlockPool | None:
        manager = self.host_manager
        return manager.block_pool if manager is not None else None

    # ------------------------------------------------------------------
    # GPU copies of published host pages
    # ------------------------------------------------------------------

    def _adopt_copies(
        self,
        request_id: str,
        state: _HiSparseRequestState,
        host_blocks: Sequence[KVCacheBlock],
    ) -> None:
        """Point null prefix pages at readable GPU copies of their contents.

        Runs after the hit length is fully reconciled, so copy hits and misses
        can be scattered per page without affecting the prefix hit.
        """
        if not self.copies:
            return
        copies: dict[int, tuple[KVCacheBlock, ...]] = {}
        for host_idx, host_block in enumerate(host_blocks):
            if host_block.is_null or host_block.block_hash is None:
                continue
            blocks = self.copies.get(host_block.block_hash)
            if blocks is not None:
                copies[host_idx] = blocks
        if not copies:
            return
        host_indices = list(copies)
        adopted: list[KVCacheBlock] = []
        # Fast path for fresh rows. All indices come from enumerate(host_blocks)
        # in increasing order. Missing hash hits stay absent, even inside a row.
        # Validate every group before the first write. Existing page mappings
        # and pending changes must go through the regular per-group filter.
        managers = self.resident_managers
        width = len(managers)
        last = host_indices[-1]
        if (
            width
            and not state.pending_pages
            and len({id(m) for m in managers}) == width
            and all(len(blocks) == width for blocks in copies.values())
        ):
            for manager in managers:
                if type(manager) is not HiSparseResidentManager:
                    break
                row = manager.req_to_blocks.get(request_id, ())
                if last >= len(row) or manager.residency_changes.get(request_id):
                    break
                null = manager._null_block
                if not null.is_null or any(row[i] is not null for i in host_indices):
                    break
            else:
                # Without observers, touching in page order has the same effect
                # (remove from the queue on the first pin, count every lease).
                # Preserve the original observed order for metrics or subclasses.
                pool = self.gpu_pool
                from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue
                fast_touch = (type(pool) is BlockPool and not pool.metrics_collector
                              and type(pool.free_block_queue) is FreeKVCacheBlockQueue
                              and len(host_indices) >= 128)
                # Do not retry via fallback once a change has been recorded.
                from operator import itemgetter
                for pos, manager in enumerate(managers):
                    column = list(map(itemgetter(pos), copies.values()))
                    changes = manager.residency_changes.setdefault(request_id, {})
                    changes.update(zip(host_indices, column, strict=True))
                    if not fast_touch:
                        adopted.extend(column)
                state.pinned_clean.update(host_indices)
                if state.synced_pages:
                    state.stale_pages.update(i for i in host_indices if i < state.synced_pages)
                if fast_touch:
                    _touch_pages(pool, copies.values())
                else:
                    pool.touch(adopted)
                return

        for manager, column in zip(self.resident_managers, zip(*copies.values())):
            for host_idx, block in manager.adopt_resident_pages(
                request_id, host_indices, column
            ):
                adopted.append(block)
                state.pinned_clean.add(host_idx)
                if host_idx < state.synced_pages:
                    state.stale_pages.add(host_idx)
        self.gpu_pool.touch(adopted)

    def _adopt_pending_copies(
        self, request_id: str, state: _HiSparseRequestState
    ) -> None:
        if state.pages_to_adopt:
            assert self.host_manager is not None
            host_blocks = self.host_manager.req_to_blocks.get(request_id, ())
            self._adopt_copies(request_id, state, host_blocks[: state.pages_to_adopt])
            state.pages_to_adopt = 0

    def _record_copies(self, request_id: str, num_computed_tokens: int) -> None:
        """Index the GPU copies of just-published host blocks for later hits."""
        if not self.resident_managers:
            return
        assert self.host_manager is not None
        host_blocks = self.host_manager.req_to_blocks.get(request_id)
        if not host_blocks:
            return
        state = self._get_request_state(request_id)
        num_host_blocks = min(
            num_computed_tokens // self.host_manager.block_size, len(host_blocks)
        )
        if state.copies_recorded_blocks >= num_host_blocks:
            return
        num_pages = min(num_host_blocks, self._num_resident_pages(request_id))
        pages = [
            host_idx
            for host_idx in range(state.copies_recorded_blocks, num_pages)
            if host_idx not in state.pending_pages
        ]
        columns = [
            manager.get_residency_pages(request_id, pages)
            for manager in self.resident_managers
        ]
        for host_idx, blocks in zip(pages, zip(*columns)):
            self._store_copy(host_blocks[host_idx], blocks)
        state.copies_recorded_blocks = max(
            state.copies_recorded_blocks, num_host_blocks
        )

    def _record_copy(
        self, request_id: str, page_idx: int, host_block: KVCacheBlock
    ) -> None:
        if page_idx >= self._num_resident_pages(request_id):
            return
        blocks = tuple(
            manager.get_residency_pages(request_id, (page_idx,))[0]
            for manager in self.resident_managers
        )
        self._store_copy(host_block, blocks)

    def _store_copy(
        self, host_block: KVCacheBlock, blocks: tuple[KVCacheBlock, ...]
    ) -> None:
        if (
            host_block.is_null
            or host_block.block_hash is None
            or any(block.is_null for block in blocks)
        ):
            return
        self._drop_copy(host_block.block_hash)
        self.copies[host_block.block_hash] = blocks
        for block in blocks:
            self._copy_by_block[block.block_id] = host_block.block_hash

    def _drop_copy(self, host_hash: BlockHashWithGroupId) -> None:
        blocks = self.copies.pop(host_hash, None)
        if blocks is None:
            return
        for block in blocks:
            self._copy_by_block.pop(block.block_id, None)

    # ------------------------------------------------------------------
    # Residency: pinning, unpinning and losing pages
    # ------------------------------------------------------------------

    def _can_read_from_host(self, request_id: str) -> bool:
        """Whether resident pages may be dropped under the request."""
        return bool(self.hot_managers) and all(
            manager.has_hot(request_id) for manager in self.hot_managers
        )

    def _fills_admission_window(self, request_id: str) -> bool:
        """Whether the request holds the resident pages admission reserved.

        Admission caps a request's resident pages at the in-flight window,
        assuming older pages move to host; keeping them pinned past it lets a
        chunked prefill outgrow the pool it was admitted into.
        """
        return any(
            len(manager.req_to_blocks.get(request_id, ()))
            >= manager.max_admission_blocks_per_request
            for manager in self.resident_managers
        )

    def _iter_unpinnable_pages(
        self,
        request_id: str,
        state: _HiSparseRequestState,
        page_indices: Iterable[int],
    ) -> Iterator[tuple[int, tuple[KVCacheBlock, ...]]]:
        """Select complete, durable pages outside the active tail."""
        num_unpinnable = self._num_resident_pages(request_id) - ACTIVE_TAIL_PAGES
        pages = [
            page_idx
            for page_idx in page_indices
            if page_idx < num_unpinnable
            and page_idx not in state.pending_pages
            and page_idx in state.valid_pages
        ]
        if not pages:
            return
        columns = [
            manager.get_residency_pages(request_id, pages)
            for manager in self.resident_managers
        ]
        null_slots = {
            slot
            for column in columns
            for slot, block in enumerate(column)
            if block.is_null
        }
        for slot, blocks in enumerate(zip(*columns)):
            if slot not in null_slots:
                yield pages[slot], blocks

    def _unpin_pages(
        self,
        request_id: str,
        state: _HiSparseRequestState,
        page_indices: Iterable[int],
    ) -> None:
        """Release the pages' resident blocks to the pool, in the given order."""
        if (isinstance(page_indices, list) and len(page_indices) >= 128
                and type(self.gpu_pool) is BlockPool):
            from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue
            if type(self.gpu_pool.free_block_queue) is FreeKVCacheBlockQueue:
                _unpin_batch(self, request_id, state, page_indices)
                return
        owners = self._owners
        unpinned: list[int] = []
        released: list[KVCacheBlock] = []
        for page_idx, blocks in self._iter_unpinnable_pages(
            request_id, state, page_indices
        ):
            single = ((request_id, page_idx),)
            for block in blocks:
                current = owners.get(block.block_id)
                owners[block.block_id] = single if current is None else current + single
            unpinned.append(page_idx)
            released.extend(blocks)
        if released:
            state.pinned_clean.difference_update(unpinned)
            state.unpinned_pages.update(unpinned)
            self.gpu_pool.unpin_blocks(released, self._reuse_watcher)

    def _unpin_clean_pages(self, request_id: str, state: _HiSparseRequestState) -> None:
        # Tail first, so a prefix loses its tail pages before its head.
        if not state.pinned_clean:
            return
        self._unpin_pages(request_id, state, sorted(state.pinned_clean, reverse=True))

    def _on_block_reused(self, block: KVCacheBlock) -> None:
        host_hash = self._copy_by_block.get(block.block_id)
        if host_hash is not None:
            self._drop_copy(host_hash)
        for request_id, page_idx in self._owners.pop(block.block_id, ()):
            self._lose_page(request_id, page_idx)

    def _discard_owner(self, block_id: int, owner: tuple[str, int]) -> None:
        owners = self._owners.get(block_id)
        if owners is None or owner not in owners:
            return
        remaining = tuple(o for o in owners if o != owner)
        if remaining:
            self._owners[block_id] = remaining
        else:
            del self._owners[block_id]

    def _lose_page(self, request_id: str, page_idx: int) -> None:
        self._resident_requests.discard(request_id)
        state = self.request_states.get(request_id)
        if state is None:
            return
        for manager in self.resident_managers:
            block = manager.drop_resident_page(request_id, page_idx)
            if block is None:
                continue
            self._discard_owner(block.block_id, (request_id, page_idx))
        state.unpinned_pages.discard(page_idx)
        if page_idx < state.synced_pages:
            state.stale_pages.add(page_idx)
        for hot_manager in self.hot_managers:
            hot_manager.require_hot(request_id)

    def get_num_reclaimable_blocks(self, request_id: str) -> int:
        """Clean resident blocks a hot-first allocation can release immediately."""
        state = self.request_states.get(request_id)
        if state is None:
            return 0
        return sum(
            block.ref_cnt == 1
            for _, blocks in self._iter_unpinnable_pages(
                request_id, state, state.pinned_clean
            )
            for block in blocks
        )

    def try_preallocate_hot(
        self, request_id: str, shortfall: int, available: int
    ) -> bool:
        """Fund this allocation only if Hot fits and reclaim covers the shortfall."""
        if not self.resident_managers:
            return False
        upfront = 0
        for manager in self.hot_managers:
            missing = manager.get_num_required_blocks(request_id)
            upfront += missing
            # A running request's ordinary estimate counts Hot only after it
            # has been requested. Charge any additional Hot groups here.
            if request_id not in manager.hot_required:
                shortfall += missing
        if not upfront or upfront > available:
            return False
        if self.get_num_reclaimable_blocks(request_id) < shortfall:
            return False
        for manager in self.hot_managers:
            manager.preallocate(request_id)
        self.update_residency(request_id)
        return True

    def update_residency(self, request_id: str) -> None:
        """Per-step residency policy for a scheduled request.

        A request that can read from host releases every clean sealed page to
        the pool. One that cannot keeps its pages pinned until the shared pool
        runs low, or until it holds the resident pages admission reserved for
        it, then asks for a hot region. Pages remain pinned until that region is
        allocated on a subsequent scheduling pass.
        """
        if not self.resident_managers:
            return
        state = self._get_request_state(request_id)
        self._adopt_pending_copies(request_id, state)
        if not self._can_read_from_host(request_id):
            if (
                self.gpu_pool.get_num_free_blocks() >= self.transition_watermark
                and not self._fills_admission_window(request_id)
            ):
                return
            for manager in self.hot_managers:
                manager.require_hot(request_id)
            return
        self._unpin_clean_pages(request_id, state)

    # ------------------------------------------------------------------
    # Host publication and spills
    # ------------------------------------------------------------------

    def advance_scheduled(self, requests: Iterable[tuple[str, int]]) -> None:
        """Run the per-step residency work for each scheduled request.

        `requests` pairs a request id with the number of tokens computed
        once the step completes. Multi-module MTP may still rewrite the last
        `num_reprefillable_tokens`, so they are not written back yet.
        """
        if not self.resident_managers:
            return
        for request_id, num_tokens in requests:
            if self.waiting_for_restore(request_id):
                raise RuntimeError("Unsafe forward before restore acknowledgement")
            self.plan_prefix_materialization(
                request_id, max(0, num_tokens - self.num_reprefillable_tokens)
            )
            self.update_residency(request_id)

    def plan_prefix_materialization(
        self, request_id: str, num_computed_tokens: int
    ) -> None:
        """Eagerly write back every sealed page that has no host copy yet."""
        if not self.resident_managers:
            return
        assert self.host_manager is not None
        host_block_size = self.host_manager.block_size
        num_pages = num_computed_tokens // host_block_size
        importing_pages = cdiv(
            self._pending_imports.get(request_id, 0), host_block_size
        )
        state = self._get_request_state(request_id)
        budget = max(self.max_spill_pages - len(self.spills_to_send), 0)
        first_page = max(state.ready_prefix_pages, importing_pages)
        if budget > 0 and first_page < num_pages:
            self._plan_page_transfers(
                request_id,
                (
                    page_idx
                    for page_idx in range(first_page, num_pages)
                    if page_idx not in state.valid_pages
                ),
                budget,
            )

    def publish_when_ready(
        self,
        request: Request,
        num_computed_tokens: int,
        retention_interval: int | None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        """Publish host-source hashes of the pages that are already durable."""
        manager = self.host_manager
        if manager is None:
            return
        # A lookahead hash arrives only once the tokens after its page are known.
        num_computed_tokens = min(
            num_computed_tokens,
            len(request.block_hashes) * manager.block_pool.hash_block_size,
        )
        request_id = request.request_id
        self._get_request_state(request_id).publication = _PendingPublication(
            request=request,
            num_computed_tokens=num_computed_tokens,
            num_pages=num_computed_tokens // manager.block_size,
            retention_interval=retention_interval,
            replay_boundaries=replay_boundaries,
        )
        self._publish_host_blocks_if_ready(request_id)

    def _publish_host_blocks_if_ready(self, request_id: str) -> None:
        """Publish the durable prefix of the pending publication.

        Host writes trail a long prefill by about a chunk, so waiting for the
        whole computed prefix would publish nothing until the prefill ends, and
        a prefill preempted before then would recompute from the start.
        """
        state = self.request_states.get(request_id)
        if state is None:
            return
        publication = state.publication
        if publication is None:
            return
        assert self.host_manager is not None
        num_tokens = min(
            publication.num_computed_tokens,
            state.ready_prefix_pages * self.host_manager.block_size,
        )
        self.host_manager.publish_blocks(
            publication.request,
            num_tokens,
            retention_interval=publication.retention_interval,
            replay_boundaries=publication.replay_boundaries,
        )
        self._record_copies(request_id, num_tokens)
        if state.ready_prefix_pages >= publication.num_pages:
            state.publication = None

    def record_pending_host_import(self, request_id: str, num_tokens: int) -> None:
        """Note a prefix an external load is populating in host pages."""
        self._resident_requests.discard(request_id)
        self._pending_imports[request_id] = num_tokens
        if self._sized_import is not None and self._sized_import[0] == request_id:
            self._import_pages[request_id] = self._sized_import[1]
        self._sized_import = None

    def size_import(self, request_id: str, num_pages: int) -> None:
        """Note the full-sequence host pages of an import being admitted.

        The admission gate runs in the same `allocate_slots` call as the
        allocation, so the next `record_pending_host_import` is this
        request's if it is admitted; a size left by a rejected admission is
        discarded.
        """
        self._sized_import = (request_id, num_pages)

    @property
    def reserved_import_pages(self) -> int:
        """Host pages admitted imports still need for their sequence."""
        return self._num_reserved_import_pages

    def update_import_reservation(self, request_id: str, num_held_pages: int) -> None:
        pages = self._import_pages.get(request_id)
        if pages is None:
            return
        self._set_import_reservation(request_id, max(pages - num_held_pages, 0))
        if num_held_pages >= pages:
            del self._import_pages[request_id]

    def _set_import_reservation(self, request_id: str, num_pages: int) -> None:
        self._num_reserved_import_pages += num_pages - self._import_reservations.pop(
            request_id, 0
        )
        if num_pages > 0:
            self._import_reservations[request_id] = num_pages

    def _stage_mark(self, phase, t0, num):
        if not hasattr(self, "_fence_log"):
            self._fence_log = open(f"/work/fence-{os.getpid()}-{time.time_ns()}.csv", "x", buffering=1)
            self._fence_log.write("phase,start_ns,end_ns,pages\n")
        self._fence_log.write(f"{phase},{t0},{time.time_ns()},{num}\n")

    def waiting_for_restore(self, request_id):
        state = self.request_states.get(request_id)
        return state is not None and any(
            self.pending_spills[i].restore for i in state.pending_pages.values()
        )

    def finish_host_import(
        self, request_id: str, *, failed: bool, restore: bool = True
    ) -> None:
        num_tokens = self._pending_imports.pop(request_id, None)
        if num_tokens is not None and not failed:
            t0 = time.time_ns()
            self.complete_host_import(request_id, num_tokens, restore=restore)
            st = self.request_states.get(request_id)
            self._stage_mark("import", t0, len(st.pending_pages) if st else 0)

    def complete_host_import(
        self, request_id: str, num_computed_tokens: int, *, restore: bool = True
    ) -> None:
        """Publish externally populated host pages after connector completion."""
        if not self.resident_managers:
            return
        block_size = self.resident_managers[0].block_size
        num_pages = num_computed_tokens // block_size
        state = self._get_request_state(request_id)
        state.valid_pages = set(range(num_pages))
        state.ready_prefix_pages = num_pages
        if not restore:
            # Publish the host prefix after cancellation, but skip these pages
            # when indexing GPU copies: their landing blocks were never filled.
            state.copies_recorded_blocks = max(state.copies_recorded_blocks, num_pages)
        elif num_computed_tokens:
            # A local prefix hit's surviving GPU copies cost no copy, so adopt
            # them before promoting the rest.
            self._adopt_pending_copies(request_id, state)
            tail_page = (num_computed_tokens - 1) // block_size
            pages = (tail_page, *self._promote_imported_pages(request_id, tail_page))
            self._plan_page_transfers(
                request_id, pages, budget=len(pages), restore=True
            )
        self._publish_host_blocks_if_ready(request_id)

    def _promote_imported_pages(self, request_id: str, num_pages: int) -> list[int]:
        """Back an import's first `num_pages` host pages with new GPU pages.

        Imports land in the host tier. While the GPU pool has room above the
        transition watermark, the imported pages are restored into resident
        pages too, so decode reads them like a locally computed prefix. They are
        clean copies of durable host pages: the residency policy unpins them.

        Prefer uncached blocks. Only extend through the eviction queue for
        a complete restore, and never sacrifice a joint host/indexer hit.
        """
        assert self.host_manager is not None
        num_managers = len(self.resident_managers)
        host_blocks = self.host_manager.req_to_blocks[request_id]
        num_pages = min(
            num_pages, len(host_blocks), self._num_resident_pages(request_id)
        )
        state = self._get_request_state(request_id)
        candidates = [
            page_idx
            for page_idx in range(num_pages)
            if not host_blocks[page_idx].is_null and page_idx not in state.pending_pages
        ]
        # A non-null first group proves this page cannot be promoted.
        # All remaining groups must agree before we allocate a missing page.
        leader, *others = self.resident_managers
        first = leader.get_residency_pages(request_id, candidates)
        missing = [i for i, b in zip(candidates, first) if b.is_null]
        if not missing:
            return []
        if others:
            columns = [m.get_residency_pages(request_id, missing) for m in others]
            pages = [
                i for i, blocks in zip(missing, zip(*columns))
                if all(b.is_null for b in blocks)
            ]
        else:
            pages = missing
        pool = self.gpu_pool
        free = pool.get_num_free_blocks()
        limit = free - self.transition_watermark
        need = len(pages) * num_managers
        plain = pool.get_num_uncached_free_blocks(need)
        spare = min(limit, plain)
        reason, reclaimed = "plain", 0
        if need > limit:
            reason = "watermark"
        elif plain < need:
            if (len(candidates) != num_pages or len(missing) != len(pages)
                    or state.pending_pages or not pool.enable_caching):
                reason = "partial"
            else:
                reason, reclaimed = self._check_restore_extension(need)
                if reason == "complete":
                    spare = need
        pages = pages[: max(spare, 0) // num_managers]
        self._promotion_mark(num_pages, len(missing), num_managers, free,
                             plain, len(pages), reclaimed, reason)
        if not pages:
            return []
        blocks = self.gpu_pool.get_new_blocks(len(pages) * num_managers)
        for slot, manager in enumerate(self.resident_managers):
            adopted = manager.adopt_resident_pages(
                request_id, pages, blocks[slot::num_managers]
            )
            assert len(adopted) == len(pages), f"Cannot promote pages of {request_id}"
        state.stale_pages.update(
            page_idx for page_idx in pages if page_idx < state.synced_pages
        )
        return pages

    def _check_restore_extension(self, need: int) -> tuple[str, int]:
        # Dry-run the exact FIFO prefix consumed by get_new_blocks. Do not
        # unlink or modify blocks: normal allocation owns reuse callbacks,
        # cache eviction and refcounts. The scheduler is the sole writer.
        assert self.host_manager is not None and self.host_group_id is not None
        pool = self.gpu_pool
        host = self.host_manager
        source = host.block_pool
        groups = [self.host_group_id]
        reclaimed = seen = 0
        for block in itertools.islice(pool.free_block_queue.iter_blocks_after(None), need):
            seen += 1
            if block.ref_cnt or block.is_null or block.block_id in self._owners:
                return "owned", 0
            key = block.block_hash
            if key is None:
                continue
            if (get_group_id(key) not in self._index_groups
                    or block.block_id in pool.cached_block_hashes_by_block
                    or not block.block_hash_num_tokens
                    or block.block_hash_num_tokens % host.block_size):
                return "protected", 0
            if source.get_cached_block(get_block_hash(key), groups) is not None:
                return "host_hit", 0
            reclaimed += 1
        if seen != need:
            return "short", 0
        return "complete", reclaimed

    def _promotion_mark(self, pages, missing, groups, free, plain, selected, reclaimed, reason):
        if not hasattr(self, "_promotion_log"):
            self._promotion_log = open(
                f"/work/promotion-{os.getpid()}-{time.time_ns()}.csv", "x", buffering=1
            )
            self._promotion_log.write(
                "ns,pages,missing,groups,free,watermark,plain,selected,reclaimed,reason\n"
            )
        self._promotion_log.write(
            f"{time.time_ns()},{pages},{missing},{groups},{free},{self.transition_watermark},"
            f"{plain},{selected},{reclaimed},{reason}\n"
        )

    def _plan_page_transfers(
        self,
        request_id: str,
        page_indices: Iterable[int],
        budget: int,
        *,
        restore: bool = False,
    ) -> None:
        """Plan up to `budget` transfers for the pages, in the given order."""
        assert self.host_manager is not None
        host_blocks = self.host_manager.req_to_blocks.get(request_id)
        if host_blocks is None:
            return
        state = self._get_request_state(request_id)
        num_pages = min(len(host_blocks), self._num_resident_pages(request_id))
        candidates = (
            page_idx
            for page_idx in page_indices
            if page_idx < num_pages
            and page_idx not in state.pending_pages
            and not host_blocks[page_idx].is_null
        )
        pinned_host_blocks: list[KVCacheBlock] = []
        pinned_blocks: list[KVCacheBlock] = []
        while budget > 0 and (pages := list(itertools.islice(candidates, budget))):
            columns = [
                manager.get_residency_pages(request_id, pages)
                for manager in self.resident_managers
            ]
            for page_idx, blocks in zip(pages, zip(*columns)):
                if any(block.is_null for block in blocks):
                    continue
                host_block = host_blocks[page_idx]
                budget -= 1
                pinned_host_blocks.append(host_block)
                pinned_blocks.extend(blocks)
                spill_id = self.next_spill_id
                self.next_spill_id += 1
                plan = SparseKVPageTransfer(
                    transfer_id=spill_id,
                    host_block_id=host_block.block_id,
                    resident_block_ids=tuple(block.block_id for block in blocks),
                    restore=restore,
                )
                self.pending_spills[spill_id] = _PendingSpill(
                    transfer_id=spill_id,
                    page=(request_id, page_idx),
                    request_state=state,
                    host_block=host_block,
                    resident_blocks=blocks,
                    restore=restore,
                )
                state.pending_pages[page_idx] = spill_id
                self.spills_to_send.append(plan)
        if pinned_blocks:
            self.host_manager.block_pool.touch(pinned_host_blocks)
            self.gpu_pool.touch(pinned_blocks)

    # ------------------------------------------------------------------
    # Worker-facing views
    # ------------------------------------------------------------------

    def build_row_mirrors(
        self,
        requests: Iterable[tuple[str, int, int]],
    ) -> tuple[SparseKVRowMirror, ...]:
        """Map scheduled rows to scheduler-owned resident and host blocks."""
        if not self.resident_managers or self.host_manager is None:
            return ()
        block_size = self.resident_managers[0].block_size
        mirrors: list[SparseKVRowMirror] = []
        for request_id, num_computed_tokens, num_scheduled_tokens in requests:
            host_blocks = self.host_manager.req_to_blocks.get(request_id)
            if host_blocks is None or any(
                request_id not in manager.req_to_blocks
                for manager in self.resident_managers
            ):
                continue
            token_position = num_computed_tokens
            end_position = token_position + num_scheduled_tokens
            while token_position < end_position:
                page_idx, row_offset = divmod(token_position, block_size)
                num_rows = min(block_size - row_offset, end_position - token_position)
                # A page without a GPU copy has no mirror source, and a page
                # without a host block has no destination. Skip just that page:
                # its neighbours in the window are still mirrorable, and a
                # window only ever moves forward, so dropping them here would
                # leave their host rows permanently stale.
                source_starts = []
                for manager in self.resident_managers:
                    block = manager.get_resident_page(request_id, page_idx)
                    if block is None:
                        break
                    source_starts.append(block.block_id * block_size + row_offset)
                if len(source_starts) != len(self.resident_managers):
                    token_position += num_rows
                    continue
                host_block_idx = page_idx
                if host_block_idx >= len(host_blocks):
                    token_position += num_rows
                    continue
                host_block = host_blocks[host_block_idx]
                if host_block.is_null:
                    token_position += num_rows
                    continue
                mirrors.append(
                    SparseKVRowMirror(
                        source_starts=tuple(source_starts),
                        destination_start=(
                            host_block.block_id * block_size + row_offset
                        ),
                        num_rows=num_rows,
                    )
                )
                token_position += num_rows
        return tuple(mirrors)

    def all_context_pages_resident(
        self,
        requests: Iterable[tuple[str, int, int]],
        *,
        full_rows=None,
    ) -> bool:
        """Return whether every scheduled request can read only resident KV."""
        if not self.resident_managers:
            return False
        first = self.resident_managers[0]
        for request_id, num_computed_tokens, num_scheduled_tokens in requests:
            num_pages = cdiv(
                num_computed_tokens + num_scheduled_tokens, first.block_size
            )
            if self.waiting_for_restore(request_id) or any(
                len(m.req_to_blocks.get(request_id, ())) < num_pages
                or (num_pages and m.get_resident_page(request_id, num_pages - 1) is None)
                for m in self.resident_managers
            ):
                return False
            if request_id in self._resident_requests:
                continue
            state = self.request_states.get(request_id)
            capture = (full_rows is not None and state is not None and
                       not state.stale_pages and state.synced_pages == 0)
            if capture:
                rows = []
                for manager in self.resident_managers:
                    row = manager.get_residency_row(request_id)
                    if any(b.is_null for b in row):
                        return False
                    rows.append([b.block_id for b in row])
                full_rows[request_id] = tuple(rows)
            elif any(
                block.is_null
                for manager in self.resident_managers
                for block in manager.get_residency_row(request_id)
            ):
                return False
            self._resident_requests.add(request_id)
        return True

    def prepare_residency(self, scheduled_requests):
        # Both consumers run back-to-back on the same scheduler thread.
        # Keep no cache across invocations, even on early exit or errors.
        rows = {}
        resident = self.all_context_pages_resident(scheduled_requests, full_rows=rows)
        updates = self.take_residency_updates(
            (r[0] for r in scheduled_requests), full_rows=rows
        )
        return resident, updates

    def take_residency_updates(
        self, request_ids: Iterable[str], *, full_rows=None
    ) -> dict[str, SparseKVResidencyUpdate]:
        """Resident block ids the worker lacks for the scheduled requests:
        stale pages plus pages appended since the last update.

        Requests that are not scheduled keep their changes until they are:
        only a scheduled request's residency is read.
        """
        updates: dict[str, SparseKVResidencyUpdate] = {}
        if not self.resident_managers:
            return updates
        first = self.resident_managers[0]
        for request_id in request_ids:
            state = self._get_request_state(request_id)
            num_pages = len(first.req_to_blocks.get(request_id, ()))
            start = state.synced_pages
            if not state.stale_pages and start >= num_pages:
                continue
            if full_rows and request_id in full_rows and not start and not state.stale_pages:
                updates[request_id] = SparseKVResidencyUpdate(
                    pages=list(range(num_pages)), block_ids=full_rows[request_id]
                )
                state.synced_pages = num_pages
                continue
            stale_pages = sorted(state.stale_pages)
            block_ids: list[list[int]] = []
            for manager in self.resident_managers:
                null_block_id = manager.block_pool.null_block.block_id
                group_block_ids = [
                    null_block_id if block is None else block.block_id
                    for block in (
                        manager.get_resident_page(request_id, page_idx)
                        for page_idx in stale_pages
                    )
                ]
                group_block_ids.extend(
                    block.block_id
                    for block in manager.get_residency_row(request_id, start)
                )
                block_ids.append(group_block_ids)
            updates[request_id] = SparseKVResidencyUpdate(
                pages=[*stale_pages, *range(start, num_pages)],
                block_ids=tuple(block_ids),
            )
            state.stale_pages.clear()
            state.synced_pages = num_pages
        return updates

    def build_offload_command(self) -> SparseKVOffloadCommand | None:
        """Package residency decisions for the worker connector."""
        if not self.resident_managers:
            return None
        command = SparseKVOffloadCommand(page_transfers=self.spills_to_send)
        self.spills_to_send = []
        return command

    def has_pending_reclamation(self) -> bool:
        """Whether an in-flight spill will free GPU or host blocks on completion."""
        return any(
            pending.host_block.ref_cnt == 1
            or (
                pending.page[0] in self.request_states
                and self._can_read_from_host(pending.page[0])
            )
            for pending in self.pending_spills.values()
        )

    def has_pending_work(self) -> bool:
        return bool(self.spills_to_send or self.pending_spills or self._retained_copies)

    def update_spills(
        self,
        enqueued_counts: Mapping[int, int],
        completed_counts: Mapping[int, int],
    ) -> None:
        for spill_id, count in enqueued_counts.items():
            pending = self.pending_spills.get(spill_id)
            if pending is not None and pending.expected_worker_completions == 0:
                if pending.restore and count != 2:
                    raise RuntimeError(f"Restore enqueue requires TP2; got {count}")
                pending.expected_worker_completions = count
        for spill_id, count in completed_counts.items():
            pending = self.pending_spills.get(spill_id)
            if pending is not None:
                pending.worker_completions += count
                if pending.restore and pending.worker_completions > 2:
                    raise RuntimeError("Excess restore completions")

        self._apply_enqueued_spills()
        self._complete_host_writes()

    def _apply_enqueued_spills(self) -> None:
        """Drop the GPU pins once every worker has completed the transfer."""
        unpinned: list[KVCacheBlock] = []
        for pending in self.pending_spills.values():
            if (
                pending.enqueue_applied
                or not pending.expected_worker_completions
                or pending.worker_completions < pending.expected_worker_completions
            ):
                continue
            unpinned.extend(pending.resident_blocks)
            pending.enqueue_applied = True
        if unpinned:
            # Resident blocks are never hashed, so each one freed is prepended:
            # reversing keeps the queue order of freeing them one at a time.
            self.gpu_pool.free_blocks(reversed(unpinned))

    def _complete_host_writes(self) -> None:
        completed = [
            pending
            for pending in self.pending_spills.values()
            if pending.enqueue_applied
            and pending.expected_worker_completions
            and pending.worker_completions >= pending.expected_worker_completions
        ]
        t0 = time.time_ns() if completed else 0
        completed_request_ids: dict[str, None] = {}
        clean_runs: list[tuple[str, list[int]]] = []
        for pending in completed:
            self.pending_spills.pop(pending.transfer_id, None)
            request_id, page_idx = pending.page
            pending.request_state.pending_pages.pop(page_idx, None)
            if self.request_states.get(request_id) is pending.request_state:
                if not pending.restore:
                    pending.request_state.valid_pages.add(page_idx)
                completed_request_ids[request_id] = None
                if page_idx in pending.request_state.valid_pages:
                    pending.request_state.pinned_clean.add(page_idx)
                    if clean_runs and clean_runs[-1][0] == request_id:
                        clean_runs[-1][1].append(page_idx)
                    else:
                        clean_runs.append((request_id, [page_idx]))
                    if pending.restore:
                        self._record_copy(request_id, page_idx, pending.host_block)
            elif pending.request_state.publication is not None:
                if not pending.restore:
                    pending.request_state.valid_pages.add(page_idx)
                self._publish_detached_blocks(pending.request_state)
            assert self.host_manager is not None
            self.host_manager.block_pool.free_blocks([pending.host_block])
        for request_id, pages in clean_runs:
            if self._can_read_from_host(request_id):
                self._unpin_pages(request_id, self.request_states[request_id], pages)
        for request_id in completed_request_ids:
            state = self.request_states[request_id]
            while state.ready_prefix_pages in state.valid_pages:
                state.ready_prefix_pages += 1
            self._publish_host_blocks_if_ready(request_id)

        if completed and any(item.restore for item in completed):
            self._stage_mark("ack", t0, sum(item.restore for item in completed))

    def _publish_detached_blocks(self, state: _HiSparseRequestState) -> None:
        publication = state.publication
        if publication is None or state.pending_pages:
            return
        blocks = publication.detached_blocks
        if blocks is None:
            return
        assert self.host_manager is not None
        while state.ready_prefix_pages in state.valid_pages:
            state.ready_prefix_pages += 1
        # The host group uses full-attention retention. Only sealed pages with
        # completed copies can outlive the request, including on cancellation.
        self.host_manager.block_pool.cache_full_blocks(
            request=publication.request,
            blocks=blocks,
            num_cached_blocks=publication.num_cached_blocks,
            num_full_blocks=min(state.ready_prefix_pages, publication.num_pages),
            block_size=self.host_manager.block_size,
            kv_cache_group_id=self.host_manager.kv_cache_group_id,
        )
        self.host_manager.block_pool.free_blocks(reversed(blocks))
        state.publication = None

    def free(self, request_id: str) -> None:
        """Detach the request; its clean pages stay readable copies in the pool."""
        self._resident_requests.discard(request_id)
        self._pending_imports.pop(request_id, None)
        self._import_pages.pop(request_id, None)
        self._set_import_reservation(request_id, 0)
        t0 = time.time_ns()
        state = self.request_states.pop(request_id, None)
        if state is None:
            return
        publication = state.publication
        if (
            publication is not None
            and publication.request.is_finished()
            and state.pending_pages
        ):
            assert self.host_manager is not None
            publication.detached_blocks = self.host_manager.req_to_blocks[request_id][
                : publication.num_pages
            ]
            publication.num_cached_blocks = self.host_manager.num_cached_block.get(
                request_id, 0
            )
            # Completed pages need leases too: another allocation may evict
            # them before the remaining copies finish and the prefix publishes.
            self.host_manager.block_pool.touch(publication.detached_blocks)
        else:
            # Preemption can cancel a scheduled forward after its spills were
            # planned, so its copies do not prove that the KV was computed.
            state.publication = None
        rows = [
            manager.get_residency_row(request_id) for manager in self.resident_managers
        ]
        # Fully populated rows have a common release order. Validate the
        # entire selection first. Sparse or inconsistent rows use the old path.
        if state.unpinned_pages and rows and all(len(r) == len(rows[0]) for r in rows):
            n = len(rows[0])
            indices = [
                i for i in reversed(range(n))
                if i in state.unpinned_pages
                or (i in state.valid_pages and i not in state.pending_pages)
            ]
            # For an exclusive map, prove the entire reverse map is
            # covered before clearing it. Otherwise use the multi-owner path.
            if (len(indices) > 1 and type(self.gpu_pool) is BlockPool
                    and len(self._owners) == len(state.unpinned_pages) * len(rows)
                    and _release_private(self, request_id, state, rows, indices)):
                _drop_released_rows(self.resident_managers, request_id, rows, indices)
                self._stage_mark("free_fast" if not self.request_states else "free_fast_peer", t0, n)
                return
            if all(not row[i].is_null for i in indices for row in rows):
                owners = self._owners
                reclaim: list[KVCacheBlock] = []
                unpin: list[KVCacheBlock] = []
                for i in indices:
                    if i not in state.unpinned_pages:
                        pinned = [row[i] for row in rows]
                        unpin.extend(pinned)
                        reclaim.extend(pinned)
                        continue
                    owner = (request_id, i)
                    # Cache only equal owner lists within this page. A reused
                    # physical block always reads the current dictionary again.
                    previous = None
                    remaining = ()
                    for row in rows:
                        block = row[i]
                        bid = block.block_id
                        current = owners.get(bid)
                        if current:
                            if len(current) == 1:
                                if current[0] == owner:
                                    del owners[bid]
                            else:
                                if current != previous:
                                    previous = current
                                    remaining = tuple(o for o in current if o != owner)
                                if not remaining:
                                    del owners[bid]
                                elif len(remaining) != len(current):
                                    owners[bid] = remaining
                        reclaim.append(block)
                if unpin:
                    self.gpu_pool.unpin_blocks(unpin, self._reuse_watcher)
                if reclaim:
                    self.gpu_pool.deprioritize_blocks(
                        (b for b in reclaim if b.block_id not in owners)
                        if owners else reclaim
                    )
                _drop_released_rows(self.resident_managers, request_id, rows, indices)
                self._stage_mark("free", t0, n)
                return
        released: list[KVCacheBlock] = []
        reclaimable: list[KVCacheBlock] = []
        dropped: list[list[int]] = [[] for _ in rows]
        # Tail pages first, each page's blocks across groups adjacent.
        for page_idx in reversed(range(max(map(len, rows), default=0))):
            for row, row_dropped in zip(rows, dropped):
                if page_idx >= len(row) or row[page_idx].is_null:
                    continue
                block = row[page_idx]
                if page_idx in state.unpinned_pages:
                    self._discard_owner(block.block_id, (request_id, page_idx))
                elif (
                    page_idx in state.valid_pages
                    and page_idx not in state.pending_pages
                ):
                    released.append(block)
                else:
                    continue
                reclaimable.append(block)
                row_dropped.append(page_idx)
        if released:
            self.gpu_pool.unpin_blocks(released, self._reuse_watcher)
        if reclaimable:
            self.gpu_pool.deprioritize_blocks(
                block for block in reclaimable if block.block_id not in self._owners
            )
        for manager, row_dropped in zip(self.resident_managers, dropped):
            manager.drop_resident_pages(request_id, row_dropped)
        self._stage_mark("free", t0, max(map(len, rows), default=0))


def get_hisparse_coordinator(
    kv_cache_manager: "KVCacheManager",
    *,
    import_step_tokens: int | None = None,
    num_reprefillable_tokens: int | None = None,
) -> HiSparseCoordinator:
    """Return the coordinator shared by a KV cache manager's HiSparse groups.

    Built on first call and memoised on the HiSparse managers it binds itself
    to. Must run before the first request is admitted.
    """
    managers = tuple(kv_cache_manager.coordinator.single_type_managers)
    for manager in managers:
        coordinator = getattr(manager, "coordinator", None)
        if coordinator is not None:
            assert isinstance(coordinator, HiSparseCoordinator)
            assert import_step_tokens in (None, coordinator.import_step_tokens)
            assert num_reprefillable_tokens in (
                None,
                coordinator.num_reprefillable_tokens,
            )
            return coordinator
    coordinator = HiSparseCoordinator(
        kv_cache_manager.kv_cache_config,
        managers,
        kv_cache_manager.max_model_len,
        num_reprefillable_tokens=num_reprefillable_tokens or 0,
        import_step_tokens=import_step_tokens or 0,
    )
    if coordinator.host_manager is None:
        raise ValueError("No HiSparse cache group is configured.")
    kv_cache_manager.reclaim_blocks = coordinator.try_preallocate_hot
    return coordinator

def _deprioritize_runs(pool, blocks):
    # Caller validated unique physical blocks before modifying ownership.
    from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue
    if type(pool) is not BlockPool or type(pool.free_block_queue) is not FreeKVCacheBlockQueue:
        pool.deprioritize_blocks(blocks)
        return
    q = pool.free_block_queue
    tail = q.fake_free_list_tail
    cached = q._cached_head
    first = last = None
    runs = []
    for block in blocks:
        if block.ref_cnt or block.prev_free_block is None:
            continue
        if last is None:
            first = block
        elif last.next_free_block is not block or block is cached:
            runs.append((first, last))
            first = block
        last = block
    if last is None:
        return
    runs.append((first, last))
    # Split at the initial cached boundary, even if a run straddles it.
    # A new boundary can only be the first block of another intact run.
    for first, last in runs:
        prev = first.prev_free_block
        nxt = last.next_free_block
        prev.next_free_block = nxt
        nxt.prev_free_block = prev
        if first is cached:
            cached = nxt if nxt is not tail else None
    q._cached_head = cached
    target = tail if cached is None else cached
    prev = target.prev_free_block
    for first, last in runs:
        prev.next_free_block = first
        first.prev_free_block = prev
        prev = last
    prev.next_free_block = target
    target.prev_free_block = prev


def _release_private(co, rid, state, rows, indices):
    from operator import itemgetter
    owners = co._owners
    # Shared prefixes commonly fail at the head. Reject before transposition.
    first = indices[-1]
    if (first in state.unpinned_pages
            and owners.get(rows[0][first].block_id) != ((rid, first),)):
        return False
    select = itemgetter(*indices)
    unpin = []
    reclaim = []
    seen = set()
    covered = 0
    for i, column in zip(indices, zip(*map(select, rows))):
        if i in state.unpinned_pages:
            expected = ((rid, i),)
            for block in column:
                if block.is_null or owners.get(block.block_id) != expected:
                    return False
                seen.add(block.block_id)
            covered += len(column)
        else:
            for block in column:
                if block.is_null:
                    return False
                seen.add(block.block_id)
            unpin.extend(column)
        reclaim.extend(column)
    if len(seen) != len(reclaim) or covered != len(owners):
        return False
    owners.clear()
    if unpin:
        co.gpu_pool.unpin_blocks(unpin, co._reuse_watcher)
    if owners:
        co.gpu_pool.deprioritize_blocks(b for b in reclaim if b.block_id not in owners)
    else:
        _deprioritize_runs(co.gpu_pool, reclaim)
    return True


def _drop_released_rows(managers, rid, rows, indices):
    # free() is terminal. Materialize only the rows whose released pages
    # are a contiguous prefix. Keep absolute page numbers and every tail
    # mapping, including overrides. Do not edit any previously handed-out row.
    n = len(indices)
    if (n and indices[0] == n - 1 and indices[-1] == 0
            and all(type(m) is HiSparseResidentManager for m in managers)):
        # indices is a strictly descending subset of range(row_length).
        for m, row in zip(managers, rows, strict=True):
            m.req_to_blocks[rid] = [m._null_block] * n + row[n:]
            m.residency_changes.pop(rid, None)
        return
    for m in managers:
        m.drop_resident_pages(rid, indices)


def _touch_pages(pool, pages):
    q = pool.free_block_queue
    tail = q.fake_free_list_tail
    for blocks in pages:
        for block in blocks:
            if block.is_null:
                continue
            if not block.ref_cnt:
                before, after = block.prev_free_block, block.next_free_block
                if before is None or after is None:
                    raise RuntimeError(f"remove() called on an invalid block: {block}")
                before.next_free_block = after
                after.prev_free_block = before
                if block is q._cached_head:
                    q._cached_head = None if after is tail else after
                block.prev_free_block = block.next_free_block = None
                q.num_free_blocks -= 1
            block.ref_cnt += 1


def _unpin_batch(co, rid, state, page_indices):
    # Same order as _unpin_pages + BlockPool.unpin_blocks. The stock pool
    # has no callback on unpin. Reuse notification still occurs on eviction.
    pool = co.gpu_pool
    watchers = pool._reuse_watchers
    watcher = co._reuse_watcher
    owners = co._owners
    released = []
    unpinned = []
    for page, blocks in co._iter_unpinnable_pages(rid, state, page_indices):
        single = ((rid, page),)
        for block in blocks:
            bid = block.block_id
            current = owners.get(bid)
            owners[bid] = single if current is None else current + single
            assert block.ref_cnt > 0 and not block.is_null
            block.ref_cnt -= 1
            watchers[bid] = watcher
            if block.ref_cnt == 0:
                released.append(block)
        unpinned.append(page)
    state.pinned_clean.difference_update(unpinned)
    state.unpinned_pages.update(unpinned)
    if released:
        pool.free_block_queue.append_n(released)
