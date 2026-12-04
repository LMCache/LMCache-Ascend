// SPDX-License-Identifier: Apache-2.0

#include "cb_retrieve_plan.h"

#include "pos_kernels.h"
#include "utils.h"

#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

// Each re-RoPE operation consumes two rows (old, new), in execution order.
at::Tensor prepare_rope_positions(const torch::Device &device, int group_idx,
                                  const CBGroupSpec &group,
                                  const std::vector<CBRetrieveStep> &steps) {
  std::vector<int64_t> starts;
  for (const auto &step : steps) {
    for (const auto &rope : step.ropes) {
      if (rope.group_idx != group_idx) {
        continue;
      }
      TORCH_CHECK(rope.slot_idx >= 0 &&
                      rope.slot_idx <
                          static_cast<int>(group.temp_buffer_ptrs.size()),
                  "CBRopeVar.slot_idx out of range: ", rope.slot_idx);
      TORCH_CHECK(rope.old_st >= 0 && rope.cur_st >= 0,
                  "CacheBlend re-RoPE positions must be non-negative");
      starts.push_back(rope.old_st);
      starts.push_back(rope.cur_st);
    }
  }
  if (starts.empty()) {
    return {};
  }

  TORCH_CHECK(group.slot_tokens > 0 && group.num_layers > 0,
              "CacheBlend re-RoPE geometry must be positive");
  validate_rope_staged_group(group.cos_sin_cache, group.head_size,
                             group.rope_head_stride, group.rope_num_kv_heads,
                             group.rot_dim, group.key_scalar_type,
                             group.cache_scalar_type);
  const auto options = at::TensorOptions().dtype(at::kLong);
  auto host_starts = at::empty({static_cast<int64_t>(starts.size()), 1},
                               options.device(at::kCPU).pinned_memory(true));
  std::copy(starts.begin(), starts.end(), host_starts.data_ptr<int64_t>());
  // Layer-major staged K repeats the same token positions in every layer.
  auto offsets = at::arange(group.slot_tokens, options.device(device))
                     .repeat({group.num_layers});
  return host_starts.to(device, /*non_blocking=*/true) + offsets;
}

} // namespace

void execute_cb_retrieve_plan(const torch::Device &device,
                              size_t host_buffer_alignment,
                              const std::vector<CBGroupSpec> &group_specs,
                              const std::vector<CBRetrieveStep> &steps) {
  const c10::OptionalDeviceGuard device_guard(device);
  const char *soc_name = aclrtGetSocName();
  auto *platform =
      platform_ascendc::PlatformAscendCManager::GetInstance(soc_name);
  const uint32_t aiv_num = platform->GetCoreNumAiv();
  std::vector<at::Tensor> positions(group_specs.size());
  std::vector<int64_t> next_row(group_specs.size(), 0);
  for (int g = 0; g < static_cast<int>(group_specs.size()); ++g) {
    if (group_specs[g].cos_sin_cache != 0) {
      positions[g] = prepare_rope_positions(device, g, group_specs[g], steps);
    }
  }
  // Submit the position tensors and slot mapping before direct kernel launches
  // on the same stream. Keep their position storage alive across all steps.
  const aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

  for (const auto &step : steps) {
    for (const auto &copy : step.staging) {
      if (copy.host_offset == kCBStagingD2D) {
        const aclError ret =
            aclrtMemcpyAsync(reinterpret_cast<void *>(copy.dest), copy.nbytes,
                             reinterpret_cast<const void *>(copy.src),
                             copy.nbytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
        TORCH_CHECK(ret == ACL_ERROR_NONE,
                    "CB device staging copy failed: ", ret);
        continue;
      }
      lmcache_memcpy_async_on_stream(copy.dest, copy.src, copy.nbytes,
                                     TransferDirection::H2D, copy.host_offset,
                                     host_buffer_alignment, stream);
    }
    // Match the CUDA executor's group filtering and boundary checks.
    // Kernel-specific layout restrictions are checked by the native entries.
    for (int group_idx = 0; group_idx < static_cast<int>(group_specs.size());
         ++group_idx) {
      const auto &group = group_specs[group_idx];
      if (group.cos_sin_cache != 0) {
        for (const auto &rope : step.ropes) {
          if (rope.group_idx != group_idx) {
            continue;
          }
          const auto &rows = positions[group_idx];
          const int64_t row_width = rows.size(1);
          auto *old_positions =
              rows.data_ptr<int64_t>() + next_row[group_idx] * row_width;
          auto *new_positions = old_positions + row_width;
          next_row[group_idx] += 2;
          const uintptr_t key =
              static_cast<uintptr_t>(group.temp_buffer_ptrs[rope.slot_idx]) +
              static_cast<uintptr_t>(group.rope_base_offset);
          rotary_embedding_k_fused_staged_on_stream(
              key, group.cos_sin_cache, old_positions, new_positions,
              group.slot_tokens, group.num_layers, group.head_size,
              group.rope_head_stride, group.rope_num_kv_heads, group.rot_dim,
              group.key_scalar_type, group.cache_scalar_type, group.is_neox,
              stream);
        }
      }
      for (const auto &scatter : step.scatters) {
        if (scatter.group_idx != group_idx) {
          continue;
        }
        TORCH_CHECK(scatter.slot_idx >= 0 &&
                        scatter.slot_idx <
                            static_cast<int>(group.temp_buffer_ptrs.size()),
                    "CBScatterVar.slot_idx out of range: ", scatter.slot_idx);
        TORCH_CHECK(scatter.n_tok >= 0 && scatter.n_tok <= group.slot_tokens,
                    "CBScatterVar.n_tok (", scatter.n_tok,
                    ") exceeds slot capacity ", group.slot_tokens);
        TORCH_CHECK(scatter.slot_mapping_offset >= 0 &&
                        scatter.slot_mapping_offset + scatter.n_tok <=
                            group.slot_mapping_capacity,
                    "CBScatterVar slot_mapping slice [",
                    scatter.slot_mapping_offset, ", ",
                    scatter.slot_mapping_offset + scatter.n_tok,
                    ") exceeds capacity ", group.slot_mapping_capacity);
        if (scatter.n_tok == 0) {
          continue;
        }
        const uintptr_t mapping =
            group.slot_mapping_base +
            static_cast<uintptr_t>(scatter.slot_mapping_offset) *
                sizeof(int64_t);
        multi_layer_token_kv_transfer_on_stream(
            group.paged_kv_ptrs,
            static_cast<uintptr_t>(group.temp_buffer_ptrs[scatter.slot_idx]),
            mapping, scatter.n_tok, TransferDirection::H2D,
            group.engine_kv_format, group.num_layers, group.slot_tokens,
            group.hidden_elems, group.element_size, group.page_buffer_size,
            group.block_size, group.block_stride_elems, aiv_num, stream,
            group.engine_kv_format == EngineKVFormat::NL_X_NP_X_NB_BS_ONE_HS
                ? group.rope_base_offset
                : 0);
      }
    }
  }
}
