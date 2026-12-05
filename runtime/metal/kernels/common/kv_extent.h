#pragma once

#include "metal/abi/KvExtent.h"
#include "metal/kernels/common/kv_paging.h"
#include <metal_stdlib>

using namespace metal;

// Kernels reach a KV page through its entry (abi/KvExtent.h): the GPU address
// of the extent that holds it, with the page's index in the low bits. Every
// kernel that touches KV pages forms the pointers to one KV head's slab of
// each of a page's tensors in one layer the same way, with
// SplashKvAddressing: splash_kv_offset places the layer's regions in the
// extent, whose 64-bit offsets it adds to the extent's address, and the page
// index functions of kv_paging.h place the page and the head in each region.

inline uint splash_kv_page_index(SplashKvPage page) {
  return uint(page) & SPLASH_KV_PAGE_INDEX_MASK;
}

inline device uchar *splash_kv_extent(SplashKvPage page, uint index) {
  return reinterpret_cast<device uchar *>(page - index);
}

// Tags describe packed storage; tensor pointers below address their bytes.
struct SplashKvInt4 {};
struct SplashKvK8V4 {};
template <typename T> struct SplashKvTraits {
  static constexpr constant bool Key4 = is_same<T, SplashKvInt4>::value;
  static constexpr constant bool Value4 = Key4 || is_same<T, SplashKvK8V4>::value;
  static constexpr constant bool Quantized = !is_same<T, bfloat>::value;
  using Element = conditional_t<Value4, int8_t, T>;
};

// A packed element is a signed two's-complement nibble. A 32-bit atomic
// merge also protects different bytes in the same word from concurrent rows.
inline int splash_kv_nibble(device const int8_t *data, ulong element) {
  device const atomic_uint *word = reinterpret_cast<device const atomic_uint *>(data + (element / 8) * 4);
  const uint bits = (atomic_load_explicit(word, memory_order_relaxed) >> ((element & 7) * 4)) & 15u;
  return int(bits ^ 8u) - 8;
}
inline void splash_kv_store_nibble(device int8_t *data, ulong element, int value) {
  device atomic_uint *word = reinterpret_cast<device atomic_uint *>(data + (element / 8) * 4);
  const uint shift = uint(element & 7) * 4;
  const uint mask = 15u << shift;
  uint old = atomic_load_explicit(word, memory_order_relaxed);
  while (!atomic_compare_exchange_weak_explicit(word, &old,
          (old & ~mask) | ((uint(value) & 15u) << shift),
          memory_order_relaxed, memory_order_relaxed)) {}
}

// One page's bytes of keys (or values) and of their scales in one layer.
template <uint KVHeads, uint HeadDim, typename CacheElement> struct SplashKvPageBytes {
  using Traits = SplashKvTraits<CacheElement>;
  static constexpr constant bool Quantized = Traits::Quantized;
  static constexpr constant uint Elements = KVHeads * SplashKvPageTokens * HeadDim;
  static constexpr constant uint Data = Traits::Key4 ? Elements / 2 : Elements * sizeof(typename Traits::Element);
  static constexpr constant uint ValueData = Traits::Value4 ? Elements / 2 : Elements * sizeof(typename Traits::Element);
  static constexpr constant uint Scale = Quantized ? KVHeads * SplashKvPageTokens * sizeof(float) : 0;
};

// One KV head's slab of each tensor of a page; BF16 has no scales.
template <typename CacheElement> struct SplashKvPageTensors {
  device typename SplashKvTraits<CacheElement>::Element *keys;
  device typename SplashKvTraits<CacheElement>::Element *values;
  device float *key_scales;
  device float *value_scales;
};

template <uint KVHeads, uint HeadDim, typename CacheElement> struct SplashKvAddressing {
  using Bytes = SplashKvPageBytes<KVHeads, HeadDim, CacheElement>;
  using Traits = SplashKvTraits<CacheElement>;
  using Element = typename Traits::Element;
  uint layer_offset;
  uint head;
  ulong key_scales_offset;
  ulong values_offset;
  ulong value_scales_offset;

  SplashKvAddressing(SplashKvLayer kv, uint kv_head)
      : layer_offset(kv.offset), head(kv_head),
        key_scales_offset(splash_kv_offset(kv.extent_pages, Bytes::Data, Bytes::Scale, Bytes::ValueData,
                                           Bytes::Scale, 0, SPLASH_KV_KEY_SCALES, 0)),
        values_offset(splash_kv_offset(kv.extent_pages, Bytes::Data, Bytes::Scale, Bytes::ValueData,
                                       Bytes::Scale, 0, SPLASH_KV_VALUES, 0)),
        value_scales_offset(splash_kv_offset(kv.extent_pages, Bytes::Data, Bytes::Scale, Bytes::ValueData,
                                             Bytes::Scale, 0, SPLASH_KV_VALUE_SCALES, 0)) {}

  SplashKvPageTensors<CacheElement> page(SplashKvPage entry) const {
    const uint index = splash_kv_page_index(entry);
    device uchar *region = splash_kv_extent(entry, index) + layer_offset;
    SplashKvPageTensors<CacheElement> tensors{};
    tensors.keys = reinterpret_cast<device Element *>(region) +
                   splash_kv_key_index<KVHeads, HeadDim>(index, head, 0, 0) / (Traits::Key4 ? 2 : 1);
    tensors.values = reinterpret_cast<device Element *>(region + values_offset) +
                     splash_kv_value_index<KVHeads, HeadDim>(index, head, 0, 0) / (Traits::Value4 ? 2 : 1);
    if constexpr (Bytes::Quantized) {
      const ulong scale_index = splash_q8_scale_index<KVHeads>(index, head, 0);
      tensors.key_scales =
          reinterpret_cast<device float *>(region + key_scales_offset) + scale_index;
      tensors.value_scales =
          reinterpret_cast<device float *>(region + value_scales_offset) + scale_index;
    }
    return tensors;
  }
};
