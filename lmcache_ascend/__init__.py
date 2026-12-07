# SPDX-License-Identifier: Apache-2.0

# The version.py should be independent library, and we always import the
# version library first.  Such assumption is critical for some customization.
from ._version import __version__ as __version__  # noqa: F401  # isort:skip
from ._version import __version_tuple__ as __version_tuple__  # noqa: F401  # isort:skip

# Standard
from typing import Any
import sys

# First Party
from lmcache_ascend import _build_info

# NOTE: Must be manually edited per each version and
# is also used by the test infrastructure.
LMCACHE_UPSTREAM_TAG = "v0.4.5"
LMCACHE_ASCEND_PATCHED = False


def _is_sglang_runtime():
    return "sglang" in sys.modules or any("sglang" in arg for arg in sys.argv)


def _is_vllm_runtime():
    return "vllm" in sys.modules or any("vllm" in arg for arg in sys.argv)


def _patch_lmcache_global_variable():
    def _detect_device() -> tuple[Any, str]:
        try:
            # Third Party
            import torch
        except ImportError:
            return None, "cpu"  # fallback，CLI-only

        if hasattr(torch, "npu") and torch.npu.is_available():
            return torch.npu, "npu"
        else:
            raise ValueError("Non Ascend Env!")

    # Third Party
    import lmcache

    lmcache._detect_device = _detect_device
    lmcache.torch_dev, lmcache.torch_device_type = _detect_device()


def _patch_config():
    # Third Party
    from lmcache.v1.config_base import _to_bool, _to_int_list, create_config_class
    import lmcache.v1.config

    # Add new config item for p2p npu usage
    lmcache.v1.config._CONFIG_DEFINITIONS["p2p_use_npu"] = {
        "type": bool,
        "default": False,
        "env_converter": _to_bool,
        "description": "Whether to use NPU memory for P2P transfers. "
        "If True, the P2P transfers will be performed on NPU. ",
    }

    # Add new p2p_npu_buffer_size config
    lmcache.v1.config._CONFIG_DEFINITIONS["p2p_npu_buffer_size"] = {
        "type": int,
        "default": 1 * 1024 * 1024 * 1024,
        "env_converter": int,
        "description": "The total buffer size in bytes for P2P transfers. "
        "This config is only used when p2p_use_npu is set to True.",
    }

    # Add new p2p_pull_mode config
    lmcache.v1.config._CONFIG_DEFINITIONS["p2p_pull_mode"] = {
        "type": bool,
        "default": False,
        "env_converter": _to_bool,
        "description": "Whether to use pull mode for P2P transfers "
        "when using NPU memory. If False, push mode will be used. "
        "This config is only used when p2p_use_npu is set to True.",
    }

    # Add new p2p_delay_pull config
    lmcache.v1.config._CONFIG_DEFINITIONS["p2p_delay_pull"] = {
        "type": bool,
        "default": False,
        "env_converter": _to_bool,
        "description": "Whether to delay the pull operation for P2P transfers "
        "when using NPU memory. If True, the pull operation will be delayed "
        "until the data is actually needed. This can help improve performance "
        "in some cases. This config is only used when p2p_use_npu is set to True "
        "and p2p_pull_mode is set to True.",
    }

    # Add new p2p_pull_pending_ttl config
    lmcache.v1.config._CONFIG_DEFINITIONS["p2p_pull_pending_ttl"] = {
        "type": float,
        "default": 360.0,
        "env_converter": float,
        "description": "TTL in seconds for pull-pending entries on the sender side. "
        "If a receiver crashes and never sends PullDoneSignal, "
        "pinned MemObjs are released after this timeout. "
        "This config is only used when p2p_pull_mode is set to True.",
    }

    # P2P sync control-plane lookup cache (scheduler lookup daemon thread)
    lmcache.v1.config._CONFIG_DEFINITIONS["p2p_sync_lookup_cache_ttl"] = {
        "type": float,
        "default": 5.0,
        "env_converter": float,
        "description": "TTL in seconds for entries in the P2P sync lookup cache. "
        "Used on the sync ZMQ control-plane path for batched peer lookups.",
    }
    lmcache.v1.config._CONFIG_DEFINITIONS["p2p_sync_lookup_cache_max_entries"] = {
        "type": int,
        "default": 1024,
        "env_converter": int,
        "description": "Maximum number of entries in the P2P sync lookup cache. "
        "Oldest entries are evicted when the limit is exceeded.",
    }

    # Add new pd_pull_mode config
    lmcache.v1.config._CONFIG_DEFINITIONS["pd_pull_mode"] = {
        "type": bool,
        "default": False,
        "env_converter": _to_bool,
        "description": "Whether to use pull mode for PD disaggregated transfers. "
        "In pull mode the receiver (decoder) reads KV cache data from the "
        "sender (prefiller) on-demand during batched_to_gpu, using a pipelined "
        "ping-pong approach that overlaps RDMA reads with KV cache scatter. "
        "This avoids bulk NPU memory pre-allocation on the receiver side.",
    }

    # Add new pd_delay_pull config
    lmcache.v1.config._CONFIG_DEFINITIONS["pd_delay_pull"] = {
        "type": bool,
        "default": False,
        "env_converter": _to_bool,
        "description": "Whether to delay the pull operation for "
        "PD disaggregated transfers when using NPU memory. "
        "If True, the pull operation will be delayed "
        "until the data is actually needed. "
        "This can help improve performance in some cases. "
        "This config is only used when "
        "pd_pull_mode is set to True and pd_use_npu is set to True."
        "Set at the receiver side.",
    }

    # Add new pd_pull_done_port config (list of ports, one per TP rank)
    lmcache.v1.config._CONFIG_DEFINITIONS["pd_pull_done_port"] = {
        "type": list,
        "default": None,
        "env_converter": _to_int_list,
        "description": "List of ports (one per TP rank) on which the sender "
        "binds a ZMQ PULL socket to receive Done signals from the receiver "
        "in PD pull mode.  If not set, the port is derived as "
        "peer_alloc_port + 100.  Example: [18100, 18101].",
    }

    # Add pd_use_cpu_offload config
    lmcache.v1.config._CONFIG_DEFINITIONS["pd_use_cpu_offload"] = {
        "type": bool,
        "default": False,
        "env_converter": _to_bool,
        "description": "Whether to use CPU offload for PD transfers. "
        "If True, the KV caches will be offloaded to CPU first "
        "and then transferred to remote npu later. "
        "This config is only used when the role is `sender` "
        "and pd_pull_mode is set to True.",
    }

    # Add pd_cpu_buffer_size config
    lmcache.v1.config._CONFIG_DEFINITIONS["pd_cpu_buffer_size"] = {
        "type": int,
        "default": None,
        "env_converter": int,
        "description": "The total buffer size in bytes for PD CPU offload. "
        "This config is used when the role is `sender`, "
        "because the kvcaches can be offloaded to cpu first, "
        "and then transferred to remote npu later. "
        "This config is only used when pd_pull_mode is set to True.",
    }

    # Add pd_alloc_fail_backoff_ttl config
    lmcache.v1.config._CONFIG_DEFINITIONS["pd_alloc_fail_backoff_ttl"] = {
        "type": float,
        "default": 2.0,
        "env_converter": float,
        "description": "The timeout in seconds for the allocation failure backoff. "
        "This config is used to avoid infinite loop for memory allocation.",
    }

    # Add pd_pull_pending_ttl config
    lmcache.v1.config._CONFIG_DEFINITIONS["pd_pull_pending_ttl"] = {
        "type": float,
        "default": 360.0,
        "env_converter": float,
        "description": "TTL in seconds for pull-pending entries on the sender side. "
        "If a receiver crashes and never sends PullDoneSignal, "
        "pinned MemObjs are released after this timeout. "
        "This config is only used when pd_pull_mode is set to True.",
    }

    # Add pd_handoff_lease_ttl config
    lmcache.v1.config._CONFIG_DEFINITIONS["pd_handoff_lease_ttl"] = {
        "type": float,
        "default": 300.0,
        "env_converter": float,
        "description": "TTL in seconds for receiver-side PD pull handoff leases. "
        "The lease protects PullReady hits until the decoder lookup claims them. "
        "Expired, unclaimed handoffs are released to avoid leaked KV entries. "
        "Keep this lower than pd_pull_pending_ttl on the sender.",
    }

    # Add pd_pull_backpressure_reserve_pct config
    lmcache.v1.config._CONFIG_DEFINITIONS["pd_pull_backpressure_reserve_pct"] = {
        "type": float,
        "default": 2.0,
        "env_converter": float,
        "description": "Percentage of the sender buffer pool to reserve as free "
        "headroom in pull mode. New put tasks block when pinned pages "
        "exceed (1 - reserve_pct/100) * total_pages. "
        "This config is only used when pd_pull_mode is set to True.",
    }

    # Add store async
    lmcache.v1.config._CONFIG_DEFINITIONS["store_async"] = {
        "type": bool,
        "default": False,
        "env_converter": _to_bool,
        "description": "Whether to use store kvcache asynchronously. "
        "If True, the kvcache will be stored asynchronously. ",
    }

    # Add async store queue size. 0 keeps queue unbounded.
    lmcache.v1.config._CONFIG_DEFINITIONS["store_async_max_queue_size"] = {
        "type": int,
        "default": 0,
        "env_converter": int,
        "description": "Maximum number of pending async store tasks in queue. "
        "Set 0 for an unbounded queue; values > 0 enable bounded backpressure.",
    }

    # Add enable_chunk_hashes_return config
    lmcache.v1.config._CONFIG_DEFINITIONS["enable_chunk_hashes_return"] = {
        "type": bool,
        "default": False,
        "env_converter": _to_bool,
        "description": "Whether to track chunk hashes during lookup and "
        "include them in request_finished return params. "
        "If True, chunk_hashes will be available in return_params. "
        "Default is False (disabled, no impact on original functionality).",
    }

    # Add lookup_hashes_cache_size config
    lmcache.v1.config._CONFIG_DEFINITIONS["lookup_hashes_cache_size"] = {
        "type": int,
        "default": 0,
        "env_converter": int,
        "description": "Maximum number of cached chunk hash entries. "
        "When exceeded, the oldest entry is evicted to prevent unbounded "
        "memory growth. Default is 0 (unlimited).",
    }

    lmcache.v1.config._CONFIG_DEFINITIONS["ascend_flatten_multi_spec"] = {
        "type": bool,
        "default": True,
        "env_converter": _to_bool,
        "description": (
            "Whether LMCache-Ascend flattens multi-spec per-layer KV entries "
            "before NPU connector registration."
        ),
    }
    lmcache.v1.config._CONFIG_DEFINITIONS["ascend_bundle_multi_spec"] = {
        "type": bool,
        "default": True,
        "env_converter": _to_bool,
        "description": (
            "Whether LMCache-Ascend keeps multi-spec KV planes bundled for "
            "multi-plane NPU transfer. If False, multi-spec planes are exploded "
            "into synthetic .subN layers for legacy/fallback handling."
        ),
    }
    lmcache.v1.config._CONFIG_DEFINITIONS["ascend_skip_state_groups"] = {
        "type": bool,
        "default": True,
        "env_converter": _to_bool,
        "description": (
            "Whether LMCache-Ascend skips vLLM scheduler state-cache groups "
            "at KV registration time."
        ),
    }

    def _ascend_validate_config(self):
        if not (self.enable_pd and self.enable_p2p):
            return lmcache.v1.config._validate_config(self)

        if self.pd_role != "sender":
            raise ValueError(
                "Invalid LMCache-Ascend config: `enable_pd=true` and "
                '`enable_p2p=true` are only supported for `pd_role="sender"` '
                f"in Phase 1, got pd_role={self.pd_role!r}."
            )

        if self.enable_async_loading:
            raise ValueError(
                "Invalid LMCache-Ascend config: `enable_async_loading=true` is "
                "not supported when `enable_pd=true` and `enable_p2p=true` in "
                "Phase 1. Use blocking retrieve with enable_async_loading=false."
            )

        if not self.enable_controller:
            raise ValueError(
                "Invalid LMCache-Ascend config: `enable_controller=true` is "
                "required when `enable_p2p=true`."
            )
        if self.controller_pull_url is None:
            raise ValueError(
                "Invalid LMCache-Ascend config: `controller_pull_url` is "
                "required when `enable_p2p=true`."
            )
        if self.controller_reply_url is None:
            raise ValueError(
                "Invalid LMCache-Ascend config: `controller_reply_url` is "
                "required when `enable_p2p=true`."
            )
        if not self.lmcache_worker_ports:
            raise ValueError(
                "Invalid LMCache-Ascend config: `lmcache_worker_ports` is "
                "required and cannot be empty when `enable_p2p=true`."
            )
        if self.p2p_host is None:
            raise ValueError(
                "Invalid LMCache-Ascend config: `p2p_host` is required when "
                "`enable_p2p=true`."
            )
        if self.p2p_init_ports is None:
            raise ValueError(
                "Invalid LMCache-Ascend config: `p2p_init_ports` is required "
                "when `enable_p2p=true`."
            )
        if self.p2p_lookup_ports is None:
            raise ValueError(
                "Invalid LMCache-Ascend config: `p2p_lookup_ports` is required "
                "when `enable_p2p=true`."
            )
        if self.transfer_channel is None:
            raise ValueError(
                "Invalid LMCache-Ascend config: `transfer_channel` is required "
                "when `enable_p2p=true`."
            )

        original_enable_p2p = self.enable_p2p
        # LMCache 0.4.5 rejects PD + P2P together. Validate P2P fields above,
        # then run upstream controller/PD checks (including pd_backend_mode
        # and save_unfull_chunk auto-fix) with only that assertion bypassed.
        # Restore the flag even when upstream validation raises.
        try:
            self.enable_p2p = False
            return lmcache.v1.config._validate_config(self)
        finally:
            self.enable_p2p = original_enable_p2p

    namespace_extras = {
        "validate": _ascend_validate_config,
        "log_config": lmcache.v1.config._log_config,
        "get_extra_config_value": lmcache.v1.config._get_extra_config_value,
        "get_lmcache_worker_ids": lmcache.v1.config._get_lmcache_worker_ids,
        "from_legacy": classmethod(lmcache.v1.config._from_legacy),
        "get_lookup_server_worker_ids": lmcache.v1.config._get_lookup_server_worker_ids,
    }

    # Re-create the configuration class with the updated definitions
    lmcache.v1.config.LMCacheEngineConfig = create_config_class(
        config_name="LMCacheEngineConfig",
        config_definitions=lmcache.v1.config._CONFIG_DEFINITIONS,
        config_aliases=lmcache.v1.config._CONFIG_ALIASES,
        deprecated_configs=lmcache.v1.config._DEPRECATED_CONFIGS,
        namespace_extras=namespace_extras,
    )

    # If lmcache.integration.vllm.utils was already imported before this
    # patch ran, its module-level ``LMCacheEngineConfig`` still points to
    # the OLD class whose ``_from_file`` closure now iterates the mutated
    # _CONFIG_DEFINITIONS dict (with keys like ``p2p_use_npu``), while the
    # OLD ``__init__`` doesn't accept them → TypeError.  Fix by updating
    # the stale reference.
    _utils_mod = sys.modules.get("lmcache.integration.vllm.utils")
    if _utils_mod is not None:
        _utils_mod.LMCacheEngineConfig = lmcache.v1.config.LMCacheEngineConfig


def _patch_ops():
    # Standard
    from enum import IntEnum

    # First Party
    import lmcache_ascend.c_ops as ascend_c_ops

    # LMCache v0.4.2 introduces GPUKVFormat enum in c_ops (CUDA pybind).
    # Ascend c_ops doesn't have it, so we provide a compatible mock
    # to avoid AttributeError when upstream code references it.
    if not hasattr(ascend_c_ops, "GPUKVFormat"):

        class GPUKVFormat(IntEnum):
            # Keep numeric values in lockstep with ``csrc/mem_kernels.cuh``
            # (CUDA ``lmcache.c_ops.GPUKVFormat``) so IntEnum comparisons stay
            # consistent when upstream MP code passes raw ints.
            NB_NL_TWO_BS_NH_HS = 0
            NL_X_TWO_NB_BS_NH_HS = 1
            NL_X_NB_TWO_BS_NH_HS = 2
            NL_X_NB_BS_HS = 3
            TWO_X_NL_X_NBBS_NH_HS = 4
            NL_X_NBBS_ONE_HS = 5
            NL_X_TWO_NB_NH_BS_HS = 6
            NL_X_NB_TWO_NH_BS_HS = 7
            NB_NL_TWO_NH_BS_HS = 8

        ascend_c_ops.GPUKVFormat = GPUKVFormat

    # PR #3171 PageBufferShapeDesc is CUDA pybind only; reuse the
    # Python equivalent (same __slots__) for Ascend.
    if not hasattr(ascend_c_ops, "PageBufferShapeDesc"):
        # Third Party
        from lmcache.non_cuda_equivalents import PageBufferShapeDesc

        ascend_c_ops.PageBufferShapeDesc = PageBufferShapeDesc

    sys.modules["lmcache.c_ops"] = ascend_c_ops


def _patch_storage_backend_init():
    # Third Party
    import lmcache.v1.storage_backend as lm_storage_backend

    # First Party
    from lmcache_ascend.v1.storage_backend import (
        CreateStorageBackends as ascend_create_storage_backends,
    )

    lm_storage_backend.CreateStorageBackends = ascend_create_storage_backends


def _patch_memory_object_tensor():
    """Patch ``TensorMemoryObj.tensor`` for multi-group flat byte views.

    Upstream views the whole buffer via ``meta.dtype``/``meta.shape`` (group 0).
    Multi-group objs keep real group-0 metadata and expose the full blob as
    flat ``uint8`` here so disk/copy paths need no metadata mutation.
    """
    # Third Party
    from lmcache.v1.memory_management import TensorMemoryObj
    import torch

    _orig_tensor_fget = TensorMemoryObj.tensor.fget

    def _tensor(self):
        if not self.valid:
            return _orig_tensor_fget(self)
        if len(getattr(self, "group_prefix_sum", (0,))) > 2:
            return self.raw_data[: self.get_size()].view(torch.uint8)
        return _orig_tensor_fget(self)

    TensorMemoryObj.tensor = property(_tensor)


def _patch_paged_allocator_sync_group_prefix():
    """Refresh ``group_prefix_sum`` after paged allocate rewrites ``meta.shapes``.

    Upstream ``PagedTensorMemoryAllocator.allocate`` / ``batched_allocate`` update
    shapes on freelist objs but leave prefix sums from page init. Wrapping here
    covers LocalCPU, PD, and any other path through that allocator.
    """
    # Third Party
    from lmcache.v1.memory_management import PagedTensorMemoryAllocator

    # First Party
    from lmcache_ascend.v1.memory_management import sync_group_prefix_sum

    _orig_allocate = PagedTensorMemoryAllocator.allocate
    _orig_batched_allocate = PagedTensorMemoryAllocator.batched_allocate

    def _allocate(self, *args, **kwargs):
        mem_obj = _orig_allocate(self, *args, **kwargs)
        if mem_obj is not None:
            sync_group_prefix_sum(mem_obj)
        return mem_obj

    def _batched_allocate(self, *args, **kwargs):
        mem_objs = _orig_batched_allocate(self, *args, **kwargs)
        if mem_objs is not None:
            for mem_obj in mem_objs:
                sync_group_prefix_sum(mem_obj)
        return mem_objs

    PagedTensorMemoryAllocator.allocate = _allocate
    PagedTensorMemoryAllocator.batched_allocate = _batched_allocate


def _patch_storage_manager():
    # Rebind StorageManager.get / batched_get so the delay-pull proxy
    # write-back guard lives in the Ascend overlay instead of upstream LMCache.
    # Also rebind LocalCPUBackend/LocalDiskBackend.touch_cache so a key evicted
    # between lookup-pin and touch_cache degrades the eviction-policy update to a
    # no-op instead of aborting the lookup (which dropped local hits and timed
    # out the lookup RPC). Prefetch all-done callback mirrors loaded tiers into
    # the local hot cache when enabled. Multi-group disk save/load patches live
    # in lmcache_ascend.v1.storage_backend.local_disk_backend.
    # Third Party
    import lmcache.v1.storage_backend.local_cpu_backend as lm_local_cpu_backend
    import lmcache.v1.storage_backend.local_disk_backend as lm_local_disk_backend
    import lmcache.v1.storage_backend.storage_manager as lm_storage_manager

    # First Party
    from lmcache_ascend.v1.storage_backend import (
        local_disk_backend as ascend_local_disk,
    )
    from lmcache_ascend.v1.storage_backend.storage_manager import (
        allocate_and_copy_objects as ascend_allocate_and_copy_objects,
    )
    from lmcache_ascend.v1.storage_backend.storage_manager import (
        batched_contains as ascend_batched_contains,
    )
    from lmcache_ascend.v1.storage_backend.storage_manager import (
        batched_get as ascend_batched_get,
    )
    from lmcache_ascend.v1.storage_backend.storage_manager import get as ascend_get
    from lmcache_ascend.v1.storage_backend.storage_manager import (
        local_cpu_touch_cache,
        local_disk_touch_cache,
        patched_prefetch_all_done_callback,
    )

    lm_storage_manager.StorageManager.get = ascend_get
    lm_storage_manager.StorageManager.batched_contains = ascend_batched_contains
    lm_storage_manager.StorageManager.batched_get = ascend_batched_get
    lm_storage_manager.StorageManager.prefetch_all_done_callback = (
        patched_prefetch_all_done_callback
    )
    lm_local_cpu_backend.LocalCPUBackend.touch_cache = local_cpu_touch_cache
    lm_local_disk_backend.LocalDiskBackend.touch_cache = local_disk_touch_cache

    ascend_local_disk._orig_async_save_bytes_to_disk = (
        lm_local_disk_backend.LocalDiskBackend.async_save_bytes_to_disk
    )
    ascend_local_disk._orig_submit_put_task = (
        lm_local_disk_backend.LocalDiskBackend.submit_put_task
    )
    lm_local_disk_backend.LocalDiskBackend.submit_put_task = (
        ascend_local_disk.local_disk_submit_put_task
    )
    ascend_local_disk._orig_get_blocking = (
        lm_local_disk_backend.LocalDiskBackend.get_blocking
    )
    lm_local_disk_backend.LocalDiskBackend.get_blocking = (
        ascend_local_disk.local_disk_get_blocking
    )
    lm_local_disk_backend.LocalDiskBackend.async_save_bytes_to_disk = (
        ascend_local_disk.local_disk_async_save_bytes_to_disk
    )
    lm_local_disk_backend.LocalDiskBackend.load_bytes_from_disk = (
        ascend_local_disk.local_disk_load_bytes_from_disk
    )
    lm_local_disk_backend.LocalDiskBackend.batched_get_non_blocking = (
        ascend_local_disk.local_disk_batched_get_non_blocking
    )

    lm_storage_manager.allocate_and_copy_objects = ascend_allocate_and_copy_objects


def _patch_torch_capability():
    # Third Party
    import torch

    # Note: torch_npu do not support get_device_capability
    capability_mock = lambda *args: (0, 0)
    torch.npu.get_device_capability = capability_mock


def _patch_transfer_channel():
    # First Party
    from lmcache_ascend.v1.transfer_channel import (
        get_correct_device as ascend_get_correct_device,
    )

    sys.modules[
        "lmcache.v1.transfer_channel.transfer_utils"
    ].get_correct_device = ascend_get_correct_device


def _patch_cacheblend():
    # Third Party
    from lmcache.v1.compute.blend.utils import LMCBlenderBuilder

    # First Party
    from lmcache_ascend.v1.blend.utils import get_or_create_blender

    LMCBlenderBuilder.get_or_create = partial(get_or_create_blender, LMCBlenderBuilder)


def _patch_cachegen():
    # Third Party
    import lmcache.storage_backend.serde.cachegen_decoder as cachegen_decoder
    import lmcache.storage_backend.serde.cachegen_encoder as cachegen_encoder

    # First Party
    from lmcache_ascend.serde.pac import pac_decode_function, pac_encode_function

    cachegen_encoder.encode_function = pac_encode_function
    cachegen_decoder.decode_function_gpu = pac_decode_function


def _patch_remote_backend():
    # Standard
    from typing import List, Optional

    # Third Party
    from lmcache.utils import CacheEngineKey
    from lmcache.v1.memory_management import MemoryObj
    from lmcache.v1.storage_backend.naive_serde import CacheGenDeserializer
    from lmcache.v1.storage_backend.remote_backend import RemoteBackend

    # The core remote backend implementation deserializes an NPU resident tensor that
    # isn't managed by a parent allocator. To mesh with the rest of LMCache it needs to
    # be a host registered CPU tensor.
    #
    # Patch the get function with that functionality - allocate managed CPU memory,
    # copy over the data
    old_batched_get_blocking = RemoteBackend.batched_get_blocking

    def new_batched_get_blocking(
        self,
        keys: List[CacheEngineKey],
    ) -> List[Optional[MemoryObj]]:
        source_bufs = old_batched_get_blocking(self, keys)

        if isinstance(self.deserializer, CacheGenDeserializer):
            allocator = self.get_allocator_backend()

            target_bufs = []
            for source_buf in source_bufs:
                shape = source_buf.tensor.shape
                dtype = source_buf.tensor.dtype

                target_buf = allocator.allocate(shape, dtype)
                target_buf.tensor.copy_(source_buf.tensor, non_blocking=True)
                target_bufs.append(target_buf)
        else:
            target_bufs = source_bufs

        return target_bufs

    RemoteBackend.batched_get_blocking = new_batched_get_blocking


def _patch_multi_process():
    # Third Party
    import lmcache.v1.multiprocess.custom_types as lm_mp_types

    # First Party
    from lmcache_ascend.v1.multiprocess.custom_types import AscendIPCWrapper

    lm_mp_types.CudaIPCWrapper = AscendIPCWrapper


def _patch_gpu_connector():
    """Patch CreateGPUConnector to return NPU connectors on Ascend.

    In LMCache 0.4.2, engine initialization uses CreateGPUConnector()
    as a factory function. We patch it to return Ascend NPU connectors
    instead of the default CUDA ones.

    ``permute_kv_caches_to_contiguous`` must be patched on
    ``lmcache.v1.gpu_connector.utils`` *before* importing
    ``lmcache.v1.gpu_connector``, so the import in ``gpu_connectors`` binds
    the Ascend implementation. If ``gpu_connectors`` was already loaded,
    also replace its cached reference (same pattern as ``CreateGPUConnector``
    on ``lmcache.v1.manager``).
    """
    # Standard

    # Third Party
    import lmcache.v1.gpu_connector.utils as gpu_utils

    # First Party
    from lmcache_ascend.v1.npu_connector.utils import permute_kv_caches_to_contiguous

    gpu_utils.permute_kv_caches_to_contiguous = permute_kv_caches_to_contiguous

    _gpu_connectors_mod = sys.modules.get("lmcache.v1.gpu_connector.gpu_connectors")
    if _gpu_connectors_mod is not None:
        _gpu_connectors_mod.permute_kv_caches_to_contiguous = (
            permute_kv_caches_to_contiguous
        )

    # Third Party
    import lmcache.v1.gpu_connector as lm_gpu_connector

    # First Party
    from lmcache_ascend.v1.npu_connector import CreateNPUConnector

    lm_gpu_connector.CreateGPUConnector = CreateNPUConnector

    # Also patch the reference in lmcache.v1.manager module, in case it
    # was imported before this patch ran
    _manager_mod = sys.modules.get("lmcache.v1.manager")
    if _manager_mod is not None:
        _manager_mod.CreateGPUConnector = CreateNPUConnector


def _patch_vllm_v1_adapter():
    # Third Party
    from vllm.distributed.kv_transfer.kv_connector.v1 import (
        lmcache_connector as vllm_lmcache_connector,
    )
    import lmcache.integration.vllm.vllm_v1_adapter as lmc_vllm_v1_adapter

    # First Party
    from lmcache_ascend.integration.vllm import multi_group_vllm_adapter as mg
    from lmcache_ascend.integration.vllm.vllm_v1_adapter import (
        LMCacheAscendConnectorV1Impl as ascend_LMCacheAscendConnectorV1Impl,
    )
    from lmcache_ascend.v1.gdn_async_lookup import AscendGDNManager

    # Only this vLLM integration uses the config-scoped GDN manager subclass.
    lmc_vllm_v1_adapter.LMCacheManager = AscendGDNManager
    lmc_vllm_v1_adapter.RequestTracker = mg.RequestTracker
    lmc_vllm_v1_adapter.ReqMeta = mg.ReqMeta
    lmc_vllm_v1_adapter.LMCacheConnectorV1Impl = ascend_LMCacheAscendConnectorV1Impl

    def handle_preemptions(self, kv_connector_metadata):
        # vLLM 0.23 passes metadata; older callers pass the request-ID set.
        if isinstance(kv_connector_metadata, mg.AscendConnectorMetadata):
            preempted_req_ids = kv_connector_metadata.preempted_req_ids
        elif isinstance(kv_connector_metadata, set):
            preempted_req_ids = kv_connector_metadata
        else:
            # Validate before the empty-ID check so API drift cannot skip cleanup.
            raise TypeError(
                "handle_preemptions expects AscendConnectorMetadata "
                "or a set of request IDs, got "
                f"{type(kv_connector_metadata).__name__}"
            )
        if not preempted_req_ids:
            return
        method = getattr(self._lmcache_engine, "handle_preemptions", None)
        if callable(method):
            method(preempted_req_ids)

    vllm_lmcache_connector.LMCacheConnectorV1.handle_preemptions = handle_preemptions


def _patch_vllm_ascend_connector():
    """Use LMCache-Ascend's SupportsHMA connector for the vllm-ascend registry name.

    vllm-ascend registers ``LMCacheAscendConnector`` against a stub module that
    re-exports upstream ``LMCacheConnectorV1``. Wrap only
    ``vllm_ascend.distributed.kv_transfer.register_connector`` so the factory
    loader is swapped immediately after vllm-ascend registers connectors.
    """
    # First Party
    from lmcache_ascend.integration.vllm.lmcache_ascend_connector import (
        LMCacheAscendConnector,
    )

    try:
        # Third Party
        from vllm.distributed.kv_transfer.kv_connector.factory import (
            KVConnectorFactory,
        )
        import vllm_ascend.distributed.kv_transfer as vt
    except ImportError:
        return

    _CONNECTOR_NAME = "LMCacheAscendConnector"

    def _point_factory_at_ascend_connector() -> None:
        if _CONNECTOR_NAME not in KVConnectorFactory._registry:
            return
        KVConnectorFactory._registry[_CONNECTOR_NAME] = lambda: LMCacheAscendConnector

    if getattr(vt.register_connector, "_lmcache_ascend_patched", False):
        _point_factory_at_ascend_connector()
        return

    _orig_register = vt.register_connector

    def register_connector() -> None:
        _orig_register()
        _point_factory_at_ascend_connector()

    register_connector._lmcache_ascend_patched = True
    vt.register_connector = register_connector
    _point_factory_at_ascend_connector()


def _patch_metadata_get_shapes():
    """Patch ``LMCacheMetadata.get_shapes`` for Ascend multi-group KV allocation.
    Upstream sizes each group as ``[kv_size, nl, num_tokens, hidden_dim_size]``,
    which is wrong for complex layouts. This patch fixes two cases:

    1. Multi-plane row bytes (DSA / DSA-C8 / bundled planes): planes are packed
       contiguously per layer with 32-byte alignment. The last dim must be
       recomputed via ``_lmc_chunk_hidden_bytes`` at allocation time because
       it depends on ``num_tokens`` (including partial last chunks).

    2. Sliding-window / compress-ratio token dimension: single-plane groups use
       ``physical_chunk_size`` (SW // CR) in the token dim to avoid overallocation;
       multi-plane groups keep logical ``num_tokens`` because the NPU kernel packs
       a full logical chunk across planes.
    """
    # Standard
    from typing import Optional

    # Third Party
    from lmcache.v1.metadata import LMCacheMetadata
    import torch

    # First Party
    from lmcache_ascend.v1.kv_layer_groups import _lmc_chunk_hidden_bytes

    _orig_get_shapes = LMCacheMetadata.get_shapes

    def _get_shapes(
        self: LMCacheMetadata, num_tokens: Optional[int] = None
    ) -> list[torch.Size]:
        if num_tokens is None:
            num_tokens = self.chunk_size
        klg_manager = self.kv_layer_groups_manager
        if klg_manager is not None and klg_manager.kv_layer_groups:
            shapes: list[torch.Size] = []
            for group in klg_manager.kv_layer_groups:
                plane_bytes = getattr(group, "multi_plane_hidden_bytes", None)
                physical = group.physical_chunk_size or num_tokens
                if num_tokens != self.chunk_size and physical:
                    physical = max(1, num_tokens * physical // self.chunk_size)
                if plane_bytes is not None:
                    token_dim = num_tokens
                    hidden = _lmc_chunk_hidden_bytes(plane_bytes, token_dim)
                else:
                    token_dim = physical
                    hidden = group.hidden_dim_size
                shapes.append(
                    torch.Size(
                        [
                            group.shape_desc.kv_size,
                            group.num_layers,
                            token_dim,
                            hidden,
                        ]
                    )
                )
            return shapes
        return _orig_get_shapes(self, num_tokens)

    LMCacheMetadata.get_shapes = _get_shapes


def _patch_cache_engine():
    # Third Party
    import lmcache.v1.cache_engine as lmc_cache_engine

    # First Party
    from lmcache_ascend.v1.cache_engine import AscendLMCacheEngine

    lmc_cache_engine.LMCacheEngine = AscendLMCacheEngine

    for mod_name in (
        "lmcache.v1.manager",
        "lmcache.integration.vllm.vllm_service_factory",
        "lmcache.v1.standalone.standalone_service_factory",
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "LMCacheEngine"):
            mod.LMCacheEngine = AscendLMCacheEngine


def _patch_hash_token():
    # Third Party
    import lmcache.v1.token_database

    # First Party
    from lmcache_ascend.v1.token_database import TokenDatabase_process_tokens

    lmcache.v1.token_database.SegmentTokenDatabase.process_tokens = (
        TokenDatabase_process_tokens
    )


def _patch_lookup_client():
    # Third Party
    import lmcache.v1.lookup_client.lmcache_lookup_client as lmc_lookup_client

    # First Party
    from lmcache_ascend.v1.lookup_client.lmcache_lookup_client import (
        normalize_token_ids,
    )

    lmc_lookup_client.LMCacheLookupClient.lookup = normalize_token_ids(
        lmc_lookup_client.LMCacheLookupClient.lookup
    )


def _patch_cache_controller_worker():
    # Third Party
    import lmcache.v1.cache_controller.worker as lmc_worker

    # First Party
    from lmcache_ascend.v1.cache_controller.worker import async_put_and_wait_msg

    lmc_worker.LMCacheWorker.async_put_and_wait_msg = async_put_and_wait_msg


def _patch_sys_detection():
    # Patching this as on some Ascend machines
    # as the kernel can set the NUMA node to -1.
    # If propagated in the NUMA mapping, this can cause failures to the caller.
    # The patch sanitizes negative values with None,
    # and is up to the caller to handle it.
    # Third Party
    import lmcache.v1.system_detection

    # First Party
    from lmcache_ascend.v1.system_detection import _read_from_sys

    lmcache.v1.system_detection.NUMADetector._read_from_sys = _read_from_sys


def _patch_sgl():
    # Third Party
    import lmcache.integration.sglang.sglang_adapter as lmc_sglang_adapter

    # First Party
    from lmcache_ascend.integration.sglang.sglang_adapter import (
        LMCacheConnector__init__,
        LMCacheLayerwiseConnector_global_min_tokens,
    )

    lmc_sglang_adapter.LMCacheConnector.__init__ = LMCacheConnector__init__

    lmc_sglang_adapter.LMCacheLayerwiseConnector.global_min_tokens = (
        LMCacheLayerwiseConnector_global_min_tokens
    )

    # Third Party
    import lmcache.v1.memory_management as lmc_memory_management

    # First Party
    from lmcache_ascend.v1.memory_management import GPUMemoryAllocator__init__

    lmc_memory_management.GPUMemoryAllocator.__init__ = GPUMemoryAllocator__init__


def _patch_rpc_utils():
    # Patching this to fix socket path length issues on some systems.
    # The original socket path can exceed Unix domain socket's 107 character
    # limit, causing ZMQ errors. The patched version uses shorter, hash-based
    # identifiers to ensure paths are always under the limit.
    # Third Party
    from lmcache.v1.lookup_client import (
        lmcache_async_lookup_client as lmc_async_lookup_client,
    )
    from lmcache.v1.lookup_client import lmcache_lookup_client as lmc_lookup_client
    import lmcache.v1.offload_server.zmq_server as zmq_server
    import lmcache.v1.rpc_utils

    # First Party
    from lmcache_ascend.v1.rpc_utils import use_short_engine_id

    get_zmq_rpc_path_lmcache = use_short_engine_id(
        lmcache.v1.rpc_utils.get_zmq_rpc_path_lmcache
    )

    lmcache.v1.rpc_utils.get_zmq_rpc_path_lmcache = get_zmq_rpc_path_lmcache

    lmc_lookup_client.get_zmq_rpc_path_lmcache = get_zmq_rpc_path_lmcache
    lmc_async_lookup_client.get_zmq_rpc_path_lmcache = get_zmq_rpc_path_lmcache
    zmq_server.get_zmq_rpc_path_lmcache = get_zmq_rpc_path_lmcache

    # Also patch the factory module if already imported
    _factory_mod = sys.modules.get("lmcache.v1.lookup_client.factory")
    if _factory_mod is not None:
        _factory_mod.get_zmq_rpc_path_lmcache = get_zmq_rpc_path_lmcache


def _patch_lookup_client_factory():
    # Replace LMCacheAsyncLookupClient with Ascend subclass that caches
    # chunk_hashes during lookup and exposes them via get_cached_hashes().
    # Third Party
    import lmcache.v1.lookup_client.lmcache_async_lookup_client as lmc_async

    # First Party
    from lmcache_ascend.v1.lookup_client.lmcache_async_lookup_client import (
        LMCacheAsyncLookupClient,
    )

    lmc_async.LMCacheAsyncLookupClient = LMCacheAsyncLookupClient
    # Third Party
    import lmcache.v1.lookup_client.factory as lookup_factory

    # First Party
    from lmcache_ascend.v1.gdn_async_lookup import AscendGDNLookupFactory

    # The subclass delegates unchanged for every configuration without the
    # explicit GDN restore opt-in; this does not replace ordinary-KV async RPC.
    lookup_factory.LookupClientFactory = AscendGDNLookupFactory


def _patch_vllm_service_factory_hole():
    """Make VllmServiceFactory produce hole-mode services when the hole
    connector module is selected. Non-hole mode is unaffected and delegates to
    the original methods."""
    # Third Party
    import lmcache.integration.vllm.vllm_service_factory as vsf

    _HOLE_MODULE_PATH = (
        "lmcache_ascend.integration.vllm.lmcache_ascend_hole_connector_v1"
    )

    def _is_hole(self) -> bool:
        ktc = getattr(self.vllm_config, "kv_transfer_config", None)
        path = getattr(ktc, "kv_connector_module_path", None) if ktc else None
        return path == _HOLE_MODULE_PATH

    _orig_get_engine = vsf.VllmServiceFactory.get_or_create_lmcache_engine
    _orig_make_client = vsf.VllmServiceFactory.maybe_create_lookup_client
    _orig_make_server = vsf.VllmServiceFactory.maybe_create_lookup_server

    def get_or_create_lmcache_engine(self):
        if not _is_hole(self):
            return _orig_get_engine(self)

        # Third Party
        from lmcache.integration.vllm.utils import ENGINE_NAME
        from lmcache.v1.cache_engine import LMCacheEngineBuilder

        # First Party
        from lmcache_ascend.integration.vllm.vllm_v1_adapter_hole import (
            init_lmcache_engine_hole,
        )

        self._ensure_metadata()
        assert self.metadata is not None

        # Preserve upstream behavior: scheduler without bypass lookup should not
        # build an engine and should only initialize Prometheus metadata.
        if (
            self.role == "scheduler"
            and not self.lmcache_config.enable_scheduler_bypass_lookup
        ):
            # Third Party
            from lmcache.observability import PrometheusLogger

            PrometheusLogger.GetOrCreate(
                self.metadata,
                config=self.lmcache_config,
            )
            return None

        if curr_engine := LMCacheEngineBuilder.get(ENGINE_NAME):
            self.lmcache_engine = curr_engine
            self.metadata = curr_engine.metadata
            return curr_engine

        engine = init_lmcache_engine_hole(
            self.lmcache_config,
            self.vllm_config,
            self.role,
        )
        self.lmcache_engine = engine
        self.metadata = engine.metadata

        if (
            self.role == "scheduler"
            and self.lmcache_config.enable_scheduler_bypass_lookup
        ):
            assert engine.save_only_first_rank or (
                self.lmcache_config.get_extra_config_value(
                    "remote_enable_mla_worker_id_as0", self.metadata.use_mla
                )
            ), (
                "enable_scheduler_bypass_lookup is only supported with "
                "save_only_first_rank or remote_enable_mla_worker_id_as0"
            )

        return engine

    def maybe_create_lookup_client(self):
        if not _is_hole(self):
            return _orig_make_client(self)
        if self.role != "scheduler":
            return None

        # First Party
        from lmcache_ascend.v1.lookup_client.lmcache_hole_lookup_client import (
            LMCacheHoleLookupClient,
        )

        self._ensure_metadata()
        assert self.metadata is not None
        return LMCacheHoleLookupClient(
            self.vllm_config,
            self.lmcache_config,
            self.metadata,
        )

    def maybe_create_lookup_server(self):
        if not _is_hole(self):
            return _orig_make_server(self)
        if self.role != "worker":
            return None

        # First Party
        from lmcache_ascend.v1.lookup_client.lmcache_hole_lookup_server import (
            LMCacheHoleLookupServer,
        )

        self._ensure_metadata()
        self._ensure_engine()
        assert self.lmcache_engine is not None
        return LMCacheHoleLookupServer(
            self.lmcache_engine,
            self.vllm_config,
        )

    vsf.VllmServiceFactory.get_or_create_lmcache_engine = get_or_create_lmcache_engine
    vsf.VllmServiceFactory.maybe_create_lookup_client = maybe_create_lookup_client
    vsf.VllmServiceFactory.maybe_create_lookup_server = maybe_create_lookup_server


def _patch_api_server():
    # Register /memory/prefetch and /memory/evict REST endpoints.
    # Third Party
    from lmcache.v1.internal_api_server.api_server import InternalAPIServer

    # First Party
    from lmcache_ascend.v1.internal_api_server import (
        InternalAPIServer__init__,
        _capture_original_init,
    )

    _capture_original_init(InternalAPIServer.__init__)
    InternalAPIServer.__init__ = InternalAPIServer__init__


def _patch_trace_utils_compat():
    # First Party
    from lmcache_ascend.v1 import trace_utils_compat as _compat

    try:
        # Third Party
        import lmcache.v1.trace_utils as _upstream
    except ModuleNotFoundError as exc:
        if exc.name != "lmcache.v1.trace_utils":
            raise
        # Upstream module missing — install our compat module as a full stand-in
        sys.modules["lmcache.v1.trace_utils"] = _compat
        return

    # Upstream exists — backfill any symbols it's missing from our compat
    for attr in dir(_compat):
        if attr.startswith("_"):
            continue
        if not hasattr(_upstream, attr):
            setattr(_upstream, attr, getattr(_compat, attr))


# Check if we've already patched to avoid redundant work
if not LMCACHE_ASCEND_PATCHED:
    # Standard
    from functools import partial
    import sys

    if _build_info.__framework_name__ == "pytorch":
        _patch_lmcache_global_variable()

    _patch_trace_utils_compat()
    _patch_config()

    is_sgl = _is_sglang_runtime()
    is_vllm = _is_vllm_runtime()

    if _build_info.__framework_name__ == "pytorch":
        # Third Party
        # TODO (gingfung): Currently we patch all the cuda calls
        # due to effort to port all torch.cuda will disabled torch.jit
        # NOTE: this must be done early in the patch prior to the cache engine
        # to avoid falling into non_cuda_equivalent
        _patch_torch_capability()

    _patch_ops()
    if is_vllm:
        _patch_gpu_connector()

    _patch_hash_token()
    _patch_metadata_get_shapes()

    _patch_cachegen()
    _patch_remote_backend()

    if _build_info.__framework_name__ == "pytorch":
        _patch_memory_object_tensor()
        _patch_paged_allocator_sync_group_prefix()
        # First Party
        from lmcache_ascend.v1.memory_management import patch_mixed_allocator_binary

        patch_mixed_allocator_binary()
        _patch_storage_backend_init()
        _patch_storage_manager()
        _patch_transfer_channel()
        _patch_cacheblend()
        _patch_multi_process()
        _patch_lookup_client()
        _patch_cache_controller_worker()
        _patch_rpc_utils()

    if is_sgl:
        _patch_sgl()
    elif is_vllm:
        if _build_info.__framework_name__ == "pytorch":
            _patch_sys_detection()

        _patch_lookup_client_factory()
        _patch_vllm_service_factory_hole()
        _patch_vllm_v1_adapter()

        _patch_cache_engine()

        _patch_api_server()

    if _build_info.__framework_name__ == "mindspore":
        # First Party
        import lmcache_ascend.mindspore  # noqa: F401

    # vllm-ascend connector registration (no-op if vllm/vllm-ascend not installed).
    _patch_vllm_ascend_connector()

    LMCACHE_ASCEND_PATCHED = True
