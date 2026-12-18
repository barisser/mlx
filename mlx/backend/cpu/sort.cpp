// Copyright © 2023 Apple Inc.

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>

#if (defined(__aarch64__) || defined(__arm64__)) && defined(__ARM_NEON) && \
    !defined(_MSC_VER)
#include <arm_neon.h>
#define MLX_CPU_USE_NEON_SORT 1
#define MLX_NEON_ALWAYS_INLINE __attribute__((always_inline)) inline
#endif

#include "mlx/backend/common/utils.h"
#include "mlx/backend/cpu/copy.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/dtype_utils.h"
#include "mlx/primitives.h"

namespace mlx::core {

namespace {

// NaN-aware comparator that places NaNs at the end
template <typename T>
bool nan_aware_less(T a, T b) {
  if constexpr (is_floating_point_v<T> || std::is_same_v<T, complex64_t>) {
    if (mlx::core::isnan(a))
      return false;
    if (mlx::core::isnan(b))
      return true;
  }
  return a < b;
}

template <typename T>
struct StridedIterator {
  using iterator_category = std::random_access_iterator_tag;
  using difference_type = int32_t;
  using value_type = T;
  using reference = value_type&;
  using pointer = value_type*;

  // Constructors
  StridedIterator() = default;

  explicit StridedIterator(T* ptr, int64_t stride, difference_type offset = 0)
      : stride_(stride), ptr_(ptr + offset * stride) {}

  explicit StridedIterator(array& arr, int axis, difference_type offset = 0)
      : StridedIterator(arr.data<T>(), arr.strides()[axis], offset) {}

  // Accessors
  reference operator*() const {
    return ptr_[0];
  }

  reference operator[](difference_type idx) const {
    return ptr_[idx * stride_];
  }

  // Comparisons
  bool operator==(const StridedIterator& other) const {
    return ptr_ == other.ptr_ && stride_ == other.stride_;
  }

  bool operator!=(const StridedIterator& other) const {
    return ptr_ != other.ptr_;
  }

  bool operator<(const StridedIterator& other) const {
    return ptr_ < other.ptr_;
  }

  bool operator>(const StridedIterator& other) const {
    return ptr_ > other.ptr_;
  }

  bool operator<=(const StridedIterator& other) const {
    return ptr_ <= other.ptr_;
  }

  bool operator>=(const StridedIterator& other) const {
    return ptr_ >= other.ptr_;
  }

  difference_type operator-(const StridedIterator& other) const {
    return (ptr_ - other.ptr_) / stride_;
  }

  // Moving
  StridedIterator& operator++() {
    ptr_ += stride_;
    return *this;
  }

  StridedIterator& operator--() {
    ptr_ -= stride_;
    return *this;
  }

  StridedIterator& operator+=(difference_type diff) {
    ptr_ += diff * stride_;
    return *this;
  }

  StridedIterator& operator-=(difference_type diff) {
    ptr_ -= diff * stride_;
    return *this;
  }

  StridedIterator operator+(difference_type diff) const {
    return StridedIterator(ptr_, stride_, diff);
  }

  StridedIterator operator-(difference_type diff) const {
    return StridedIterator(ptr_, stride_, -diff);
  }

 private:
  int64_t stride_;
  T* ptr_;
};

#if defined(MLX_CPU_USE_NEON_SORT)

template <typename T>
struct NeonSortTraits;

template <>
struct NeonSortTraits<int32_t> {
  using Vec = int32x4_t;
  static constexpr int32_t sentinel() {
    return std::numeric_limits<int32_t>::max();
  }
  static inline Vec load(const int32_t* p) {
    return vld1q_s32(p);
  }
  static inline void store(int32_t* p, Vec v) {
    vst1q_s32(p, v);
  }
  static inline void cas(Vec& a, Vec& b) {
    Vec lo = vminq_s32(a, b);
    Vec hi = vmaxq_s32(a, b);
    a = lo;
    b = hi;
  }
  static inline void trn(Vec& a, Vec& b) {
    Vec t0 = vtrn1q_s32(a, b);
    Vec t1 = vtrn2q_s32(a, b);
    a = t0;
    b = t1;
  }
  static inline void trn64(Vec& a, Vec& b) {
    int64x2_t la = vreinterpretq_s64_s32(a);
    int64x2_t lb = vreinterpretq_s64_s32(b);
    a = vreinterpretq_s32_s64(vtrn1q_s64(la, lb));
    b = vreinterpretq_s32_s64(vtrn2q_s64(la, lb));
  }
  static inline void zip(Vec& a, Vec& b) {
    Vec t0 = vzip1q_s32(a, b);
    Vec t1 = vzip2q_s32(a, b);
    a = t0;
    b = t1;
  }
  static inline Vec rev64(Vec a) {
    return vrev64q_s32(a);
  }
  template <int N>
  static inline Vec ext(Vec a) {
    return vextq_s32(a, a, N);
  }
  static inline void shift_join_hi(Vec& a, Vec& b) {
    Vec na = vextq_s32(a, b, 3);
    Vec nb = vcopyq_laneq_s32(a, 3, b, 3);
    a = na;
    b = nb;
  }
};

template <>
struct NeonSortTraits<uint32_t> {
  using Vec = uint32x4_t;
  static constexpr uint32_t sentinel() {
    return std::numeric_limits<uint32_t>::max();
  }
  static inline Vec load(const uint32_t* p) {
    return vld1q_u32(p);
  }
  static inline void store(uint32_t* p, Vec v) {
    vst1q_u32(p, v);
  }
  static inline void cas(Vec& a, Vec& b) {
    Vec lo = vminq_u32(a, b);
    Vec hi = vmaxq_u32(a, b);
    a = lo;
    b = hi;
  }
  static inline void trn(Vec& a, Vec& b) {
    Vec t0 = vtrn1q_u32(a, b);
    Vec t1 = vtrn2q_u32(a, b);
    a = t0;
    b = t1;
  }
  static inline void trn64(Vec& a, Vec& b) {
    uint64x2_t la = vreinterpretq_u64_u32(a);
    uint64x2_t lb = vreinterpretq_u64_u32(b);
    a = vreinterpretq_u32_u64(vtrn1q_u64(la, lb));
    b = vreinterpretq_u32_u64(vtrn2q_u64(la, lb));
  }
  static inline void zip(Vec& a, Vec& b) {
    Vec t0 = vzip1q_u32(a, b);
    Vec t1 = vzip2q_u32(a, b);
    a = t0;
    b = t1;
  }
  static inline Vec rev64(Vec a) {
    return vrev64q_u32(a);
  }
  template <int N>
  static inline Vec ext(Vec a) {
    return vextq_u32(a, a, N);
  }
  static inline void shift_join_hi(Vec& a, Vec& b) {
    Vec na = vextq_u32(a, b, 3);
    Vec nb = vcopyq_laneq_u32(a, 3, b, 3);
    a = na;
    b = nb;
  }
};

template <>
struct NeonSortTraits<float> {
  using Vec = float32x4_t;
  static constexpr float sentinel() {
    return std::numeric_limits<float>::infinity();
  }
  static inline Vec load(const float* p) {
    return vld1q_f32(p);
  }
  static inline void store(float* p, Vec v) {
    vst1q_f32(p, v);
  }
  // Caller guarantees inputs are NaN-free; ARM64 fmin/fmax preserves both
  // -0.0f and +0.0f and orders -0.0f before +0.0f.
  static inline void cas(Vec& a, Vec& b) {
    Vec lo = vminq_f32(a, b);
    Vec hi = vmaxq_f32(a, b);
    a = lo;
    b = hi;
  }
  static inline void trn(Vec& a, Vec& b) {
    Vec t0 = vtrn1q_f32(a, b);
    Vec t1 = vtrn2q_f32(a, b);
    a = t0;
    b = t1;
  }
  static inline void trn64(Vec& a, Vec& b) {
    uint64x2_t la = vreinterpretq_u64_f32(a);
    uint64x2_t lb = vreinterpretq_u64_f32(b);
    a = vreinterpretq_f32_u64(vtrn1q_u64(la, lb));
    b = vreinterpretq_f32_u64(vtrn2q_u64(la, lb));
  }
  static inline void zip(Vec& a, Vec& b) {
    Vec t0 = vzip1q_f32(a, b);
    Vec t1 = vzip2q_f32(a, b);
    a = t0;
    b = t1;
  }
  static inline Vec rev64(Vec a) {
    return vrev64q_f32(a);
  }
  template <int N>
  static inline Vec ext(Vec a) {
    return vextq_f32(a, a, N);
  }
  static inline void shift_join_hi(Vec& a, Vec& b) {
    Vec na = vextq_f32(a, b, 3);
    Vec nb = vcopyq_laneq_f32(a, 3, b, 3);
    a = na;
    b = nb;
  }
};

// Total-order scalar comparators consistent with ARM64 NEON fmin/fmax on
// NaN-free floats (-0.0f < +0.0f).
template <typename T>
inline bool total_lt(T a, T b) {
  if constexpr (std::is_same_v<T, float>) {
    return a < b || (a == b && std::signbit(a) && !std::signbit(b));
  } else {
    return a < b;
  }
}

template <typename T>
inline bool total_le(T a, T b) {
  if constexpr (std::is_same_v<T, float>) {
    return a < b || (a == b && (std::signbit(a) || !std::signbit(b)));
  } else {
    return a <= b;
  }
}

template <typename T>
inline void cas_scalar(T& a, T& b) {
  if (total_lt(b, a)) {
    std::swap(a, b);
  }
}

// Formally verified zero-constant ARM64 NEON sorting and merging networks:
//   sort8_regs:   N=8,  22 ops,  6 CAS (24 cmps),  exhaustive + SAT UNSAT
//   sort16_regs:  N=16, 54 ops, 18 CAS (72 cmps),  exhaustive + SAT UNSAT
//   sort32_regs:  N=32, 150 ops, 49 CAS (196 cmps), SAT32 UNSAT
//   sort64_regs:  N=64, 370 ops, 141 CAS (564 cmps), SAT64 UNSAT
//   merge16_regs: 8+8 -> 16, 30 ops, 7 CAS (28 cmps), exhaustive + SAT UNSAT
//   merge32_regs: 16+16 -> 32, 66 ops, 17 CAS (68 cmps), exhaustive + SAT UNSAT
template <typename T>
MLX_NEON_ALWAYS_INLINE void sort8_regs(
    typename NeonSortTraits<T>::Vec& v0,
    typename NeonSortTraits<T>::Vec& v1) {
  using Traits = NeonSortTraits<T>;
  Traits::cas(v0, v1);
  v0 = Traits::template ext<3>(v0);
  Traits::cas(v1, v0);
  Traits::trn64(v1, v0);
  Traits::cas(v0, v1);
  Traits::trn(v0, v1);
  Traits::cas(v0, v1);
  v0 = Traits::template ext<1>(v0);
  Traits::cas(v1, v0);
  Traits::shift_join_hi(v1, v0);
  Traits::cas(v0, v1);
  Traits::zip(v0, v1);
}

template <typename T>
MLX_NEON_ALWAYS_INLINE void sort16_regs(
    typename NeonSortTraits<T>::Vec& v0,
    typename NeonSortTraits<T>::Vec& v1,
    typename NeonSortTraits<T>::Vec& v2,
    typename NeonSortTraits<T>::Vec& v3) {
  using Traits = NeonSortTraits<T>;
  Traits::cas(v2, v1);
  Traits::cas(v3, v0);
  Traits::cas(v0, v1);
  Traits::cas(v3, v2);
  Traits::cas(v2, v0);
  v0 = Traits::template ext<2>(v0);
  v3 = Traits::template ext<2>(v3);
  Traits::cas(v2, v3);
  Traits::cas(v1, v0);
  Traits::zip(v0, v2);
  Traits::cas(v1, v3);
  Traits::cas(v0, v2);
  Traits::zip(v3, v1);
  Traits::cas(v3, v1);
  v1 = Traits::template ext<2>(v1);
  Traits::cas(v0, v1);
  v2 = Traits::template ext<2>(v2);
  v0 = Traits::template ext<3>(v0);
  Traits::cas(v3, v2);
  v3 = Traits::template ext<3>(v3);
  Traits::cas(v0, v2);
  Traits::cas(v1, v3);
  Traits::cas(v0, v1);
  Traits::cas(v3, v2);
  Traits::zip(v3, v2);
  Traits::zip(v0, v1);
  Traits::cas(v3, v2);
  Traits::zip(v3, v2);
  Traits::cas(v0, v1);
  Traits::zip(v0, v1);
}

template <typename T>
MLX_NEON_ALWAYS_INLINE void sort32_regs(
    typename NeonSortTraits<T>::Vec& v0,
    typename NeonSortTraits<T>::Vec& v1,
    typename NeonSortTraits<T>::Vec& v2,
    typename NeonSortTraits<T>::Vec& v3,
    typename NeonSortTraits<T>::Vec& v4,
    typename NeonSortTraits<T>::Vec& v5,
    typename NeonSortTraits<T>::Vec& v6,
    typename NeonSortTraits<T>::Vec& v7) {
  using Traits = NeonSortTraits<T>;
  Traits::cas(v0, v2);
  Traits::cas(v4, v6);
  Traits::cas(v1, v3);
  Traits::cas(v5, v7);
  Traits::cas(v0, v4);
  Traits::cas(v2, v6);
  Traits::cas(v1, v5);
  Traits::cas(v3, v7);
  Traits::cas(v2, v4);
  Traits::cas(v3, v5);
  Traits::cas(v0, v1);
  Traits::cas(v6, v7);
  Traits::cas(v2, v3);
  Traits::cas(v4, v5);
  Traits::cas(v2, v1);
  Traits::cas(v6, v5);
  Traits::cas(v4, v1);
  Traits::cas(v6, v3);
  Traits::cas(v6, v1);
  Traits::trn(v0, v2);
  Traits::trn(v4, v6);
  Traits::trn(v1, v3);
  Traits::trn(v5, v7);
  v2 = Traits::rev64(v2);
  v6 = Traits::rev64(v6);
  v3 = Traits::rev64(v3);
  v7 = Traits::rev64(v7);
  Traits::cas(v0, v2);
  Traits::cas(v4, v6);
  Traits::cas(v1, v3);
  Traits::cas(v5, v7);
  Traits::cas(v1, v2);
  Traits::cas(v5, v6);
  Traits::cas(v4, v1);
  Traits::cas(v5, v2);
  Traits::cas(v6, v3);
  Traits::trn(v0, v4);
  Traits::trn(v1, v5);
  Traits::trn(v2, v6);
  Traits::trn(v3, v7);
  Traits::cas(v0, v4);
  Traits::cas(v1, v5);
  Traits::cas(v2, v6);
  Traits::cas(v3, v7);
  v0 = Traits::rev64(v0);
  v1 = Traits::rev64(v1);
  v2 = Traits::rev64(v2);
  v3 = Traits::rev64(v3);
  v4 = Traits::template ext<2>(v4);
  v5 = Traits::template ext<2>(v5);
  v6 = Traits::template ext<2>(v6);
  v7 = Traits::template ext<2>(v7);
  Traits::cas(v0, v4);
  Traits::cas(v1, v5);
  Traits::cas(v2, v6);
  Traits::cas(v3, v7);
  Traits::cas(v2, v4);
  Traits::cas(v3, v5);
  Traits::cas(v1, v2);
  Traits::cas(v3, v4);
  Traits::cas(v5, v6);
  Traits::trn(v0, v1);
  Traits::trn(v2, v3);
  Traits::trn(v4, v5);
  Traits::trn(v6, v7);
  Traits::cas(v0, v1);
  Traits::cas(v2, v3);
  Traits::cas(v4, v5);
  Traits::cas(v6, v7);
  Traits::trn64(v0, v1);
  Traits::trn64(v2, v3);
  Traits::trn64(v4, v5);
  Traits::trn64(v6, v7);
  Traits::cas(v0, v1);
  Traits::cas(v2, v3);
  Traits::cas(v4, v5);
  Traits::cas(v6, v7);
  Traits::trn(v0, v1);
  Traits::trn(v2, v3);
  Traits::trn(v4, v5);
  Traits::trn(v6, v7);
}

template <typename T>
MLX_NEON_ALWAYS_INLINE void sort64_regs(
    typename NeonSortTraits<T>::Vec& v0,
    typename NeonSortTraits<T>::Vec& v1,
    typename NeonSortTraits<T>::Vec& v2,
    typename NeonSortTraits<T>::Vec& v3,
    typename NeonSortTraits<T>::Vec& v4,
    typename NeonSortTraits<T>::Vec& v5,
    typename NeonSortTraits<T>::Vec& v6,
    typename NeonSortTraits<T>::Vec& v7,
    typename NeonSortTraits<T>::Vec& v8,
    typename NeonSortTraits<T>::Vec& v9,
    typename NeonSortTraits<T>::Vec& v10,
    typename NeonSortTraits<T>::Vec& v11,
    typename NeonSortTraits<T>::Vec& v12,
    typename NeonSortTraits<T>::Vec& v13,
    typename NeonSortTraits<T>::Vec& v14,
    typename NeonSortTraits<T>::Vec& v15) {
  using Traits = NeonSortTraits<T>;
  Traits::cas(v0, v8);
  Traits::cas(v1, v9);
  Traits::cas(v2, v10);
  Traits::cas(v3, v11);
  Traits::cas(v4, v12);
  Traits::cas(v5, v13);
  Traits::cas(v6, v14);
  Traits::cas(v7, v15);
  Traits::cas(v0, v1);
  Traits::cas(v8, v9);
  Traits::cas(v2, v3);
  Traits::cas(v10, v11);
  Traits::cas(v4, v5);
  Traits::cas(v12, v13);
  Traits::cas(v6, v7);
  Traits::cas(v14, v15);
  Traits::cas(v0, v2);
  Traits::cas(v8, v10);
  Traits::cas(v1, v3);
  Traits::cas(v9, v11);
  Traits::cas(v4, v6);
  Traits::cas(v12, v14);
  Traits::cas(v5, v7);
  Traits::cas(v13, v15);
  Traits::cas(v0, v4);
  Traits::cas(v8, v12);
  Traits::cas(v1, v5);
  Traits::cas(v9, v13);
  Traits::cas(v2, v6);
  Traits::cas(v10, v14);
  Traits::cas(v3, v7);
  Traits::cas(v11, v15);
  Traits::cas(v10, v5);
  Traits::cas(v3, v12);
  Traits::cas(v9, v6);
  Traits::cas(v14, v7);
  Traits::cas(v11, v13);
  Traits::cas(v8, v1);
  Traits::cas(v2, v4);
  Traits::cas(v8, v2);
  Traits::cas(v11, v14);
  Traits::cas(v1, v4);
  Traits::cas(v13, v7);
  Traits::cas(v1, v2);
  Traits::cas(v10, v3);
  Traits::cas(v12, v5);
  Traits::cas(v13, v14);
  Traits::cas(v9, v4);
  Traits::cas(v11, v6);
  Traits::cas(v3, v4);
  Traits::cas(v5, v6);
  Traits::cas(v9, v10);
  Traits::cas(v11, v12);
  Traits::cas(v9, v2);
  Traits::cas(v10, v3);
  Traits::cas(v11, v4);
  Traits::cas(v12, v5);
  Traits::cas(v13, v6);
  Traits::cas(v3, v11);
  Traits::cas(v4, v12);
  v8 = Traits::rev64(v8);
  v9 = Traits::rev64(v9);
  v10 = Traits::rev64(v10);
  v11 = Traits::rev64(v11);
  v12 = Traits::rev64(v12);
  v13 = Traits::rev64(v13);
  v14 = Traits::rev64(v14);
  v15 = Traits::rev64(v15);
  Traits::cas(v0, v15);
  Traits::cas(v8, v7);
  Traits::cas(v1, v14);
  Traits::cas(v9, v6);
  Traits::cas(v2, v13);
  Traits::cas(v10, v5);
  Traits::cas(v3, v12);
  Traits::cas(v11, v4);
  Traits::cas(v0, v11);
  Traits::cas(v8, v3);
  Traits::cas(v1, v10);
  Traits::cas(v9, v2);
  Traits::cas(v4, v15);
  Traits::cas(v12, v7);
  Traits::cas(v5, v14);
  Traits::cas(v13, v6);
  Traits::cas(v0, v9);
  Traits::cas(v8, v1);
  Traits::cas(v2, v11);
  Traits::cas(v10, v3);
  Traits::cas(v4, v13);
  Traits::cas(v12, v5);
  Traits::cas(v6, v15);
  Traits::cas(v14, v7);
  Traits::cas(v0, v8);
  Traits::cas(v1, v9);
  Traits::cas(v2, v10);
  Traits::cas(v3, v11);
  Traits::cas(v4, v12);
  Traits::cas(v5, v13);
  Traits::cas(v6, v14);
  Traits::cas(v7, v15);
  Traits::trn(v0, v8);
  Traits::trn(v1, v9);
  Traits::trn(v2, v10);
  Traits::trn(v3, v11);
  Traits::trn(v4, v12);
  Traits::trn(v5, v13);
  Traits::trn(v6, v14);
  Traits::trn(v7, v15);
  Traits::cas(v0, v8);
  Traits::cas(v1, v9);
  Traits::cas(v2, v10);
  Traits::cas(v3, v11);
  Traits::cas(v4, v12);
  Traits::cas(v5, v13);
  Traits::cas(v6, v14);
  Traits::cas(v7, v15);
  v0 = Traits::rev64(v0);
  v1 = Traits::rev64(v1);
  v2 = Traits::rev64(v2);
  v3 = Traits::rev64(v3);
  v4 = Traits::rev64(v4);
  v5 = Traits::rev64(v5);
  v6 = Traits::rev64(v6);
  v7 = Traits::rev64(v7);
  v8 = Traits::template ext<2>(v8);
  v9 = Traits::template ext<2>(v9);
  v10 = Traits::template ext<2>(v10);
  v11 = Traits::template ext<2>(v11);
  v12 = Traits::template ext<2>(v12);
  v13 = Traits::template ext<2>(v13);
  v14 = Traits::template ext<2>(v14);
  v15 = Traits::template ext<2>(v15);
  Traits::cas(v0, v8);
  Traits::cas(v1, v9);
  Traits::cas(v2, v10);
  Traits::cas(v3, v11);
  Traits::cas(v4, v12);
  Traits::cas(v5, v13);
  Traits::cas(v6, v14);
  Traits::cas(v7, v15);
  Traits::cas(v4, v8);
  Traits::cas(v5, v9);
  Traits::cas(v6, v10);
  Traits::cas(v7, v11);
  Traits::cas(v2, v4);
  Traits::cas(v3, v5);
  Traits::cas(v6, v8);
  Traits::cas(v7, v9);
  Traits::cas(v10, v12);
  Traits::cas(v11, v13);
  Traits::cas(v1, v2);
  Traits::cas(v3, v4);
  Traits::cas(v5, v6);
  Traits::cas(v7, v8);
  Traits::cas(v9, v10);
  Traits::cas(v11, v12);
  Traits::cas(v13, v14);
  Traits::trn(v0, v1);
  Traits::trn(v2, v3);
  Traits::trn(v4, v5);
  Traits::trn(v6, v7);
  Traits::trn(v8, v9);
  Traits::trn(v10, v11);
  Traits::trn(v12, v13);
  Traits::trn(v14, v15);
  Traits::cas(v0, v1);
  Traits::cas(v2, v3);
  Traits::cas(v4, v5);
  Traits::cas(v6, v7);
  Traits::cas(v8, v9);
  Traits::cas(v10, v11);
  Traits::cas(v12, v13);
  Traits::cas(v14, v15);
  Traits::trn64(v0, v1);
  Traits::trn64(v2, v3);
  Traits::trn64(v4, v5);
  Traits::trn64(v6, v7);
  Traits::trn64(v8, v9);
  Traits::trn64(v10, v11);
  Traits::trn64(v12, v13);
  Traits::trn64(v14, v15);
  Traits::cas(v0, v1);
  Traits::cas(v2, v3);
  Traits::cas(v4, v5);
  Traits::cas(v6, v7);
  Traits::cas(v8, v9);
  Traits::cas(v10, v11);
  Traits::cas(v12, v13);
  Traits::cas(v14, v15);
  Traits::trn(v0, v1);
  Traits::trn(v2, v3);
  Traits::trn(v4, v5);
  Traits::trn(v6, v7);
  Traits::trn(v8, v9);
  Traits::trn(v10, v11);
  Traits::trn(v12, v13);
  Traits::trn(v14, v15);
}

template <typename T>
MLX_NEON_ALWAYS_INLINE void merge16_regs(
    typename NeonSortTraits<T>::Vec& v0,
    typename NeonSortTraits<T>::Vec& v1,
    typename NeonSortTraits<T>::Vec& v2,
    typename NeonSortTraits<T>::Vec& v3) {
  using Traits = NeonSortTraits<T>;
  v2 = Traits::template ext<2>(v2);
  v3 = Traits::template ext<2>(v3);
  v0 = Traits::rev64(v0);
  Traits::cas(v0, v2);
  v1 = Traits::rev64(v1);
  Traits::cas(v1, v3);
  Traits::cas(v1, v2);
  Traits::trn64(v2, v3);
  Traits::cas(v3, v2);
  Traits::trn(v3, v2);
  Traits::trn64(v0, v1);
  Traits::cas(v3, v2);
  Traits::cas(v0, v1);
  Traits::zip(v3, v2);
  Traits::trn(v0, v1);
  Traits::cas(v0, v1);
  std::swap(v3, v2);
  Traits::zip(v0, v1);
}

template <typename T>
MLX_NEON_ALWAYS_INLINE void merge32_regs(
    typename NeonSortTraits<T>::Vec& v0,
    typename NeonSortTraits<T>::Vec& v1,
    typename NeonSortTraits<T>::Vec& v2,
    typename NeonSortTraits<T>::Vec& v3,
    typename NeonSortTraits<T>::Vec& v4,
    typename NeonSortTraits<T>::Vec& v5,
    typename NeonSortTraits<T>::Vec& v6,
    typename NeonSortTraits<T>::Vec& v7) {
  using Traits = NeonSortTraits<T>;
  v7 = Traits::rev64(v7);
  v3 = Traits::template ext<2>(v3);
  v0 = Traits::template ext<2>(v0);
  v2 = Traits::template ext<2>(v2);
  std::swap(v3, v4);
  v3 = Traits::rev64(v3);
  v6 = Traits::rev64(v6);
  v5 = Traits::rev64(v5);
  std::swap(v5, v6);
  Traits::cas(v0, v3);
  Traits::cas(v2, v5);
  v1 = Traits::template ext<2>(v1);
  Traits::cas(v7, v4);
  Traits::cas(v2, v3);
  Traits::cas(v1, v6);
  Traits::cas(v1, v2);
  Traits::cas(v7, v6);
  Traits::cas(v6, v5);
  Traits::trn64(v0, v1);
  Traits::cas(v3, v7);
  Traits::trn64(v2, v3);
  Traits::cas(v2, v3);
  Traits::cas(v0, v1);
  Traits::trn(v0, v1);
  Traits::trn64(v7, v6);
  Traits::cas(v7, v6);
  Traits::trn64(v5, v4);
  Traits::trn(v2, v3);
  Traits::cas(v5, v4);
  Traits::trn(v7, v6);
  Traits::cas(v7, v6);
  Traits::trn(v5, v4);
  Traits::cas(v0, v1);
  Traits::cas(v2, v3);
  Traits::zip(v7, v6);
  Traits::zip(v2, v3);
  Traits::cas(v5, v4);
  Traits::zip(v5, v4);
  Traits::zip(v0, v1);
  std::swap(v4, v7);
  std::swap(v6, v5);
}

template <typename T>
inline void neon_sort8_inplace(T* p) {
  using Traits = NeonSortTraits<T>;
  auto v0 = Traits::load(p + 0);
  auto v1 = Traits::load(p + 4);
  sort8_regs<T>(v0, v1);
  Traits::store(p + 0, v0);
  Traits::store(p + 4, v1);
}

template <typename T>
inline void neon_sort16_inplace(T* p) {
  using Traits = NeonSortTraits<T>;
  auto v0 = Traits::load(p + 0);
  auto v1 = Traits::load(p + 4);
  auto v2 = Traits::load(p + 8);
  auto v3 = Traits::load(p + 12);
  sort16_regs<T>(v0, v1, v2, v3);
  Traits::store(p + 0, v0);
  Traits::store(p + 4, v1);
  Traits::store(p + 8, v2);
  Traits::store(p + 12, v3);
}

template <typename T>
inline void neon_sort32_inplace(T* p) {
  using Traits = NeonSortTraits<T>;
  auto v0 = Traits::load(p + 0);
  auto v1 = Traits::load(p + 4);
  auto v2 = Traits::load(p + 8);
  auto v3 = Traits::load(p + 12);
  auto v4 = Traits::load(p + 16);
  auto v5 = Traits::load(p + 20);
  auto v6 = Traits::load(p + 24);
  auto v7 = Traits::load(p + 28);
  sort32_regs<T>(v0, v1, v2, v3, v4, v5, v6, v7);
  Traits::store(p + 0, v0);
  Traits::store(p + 4, v1);
  Traits::store(p + 8, v2);
  Traits::store(p + 12, v3);
  Traits::store(p + 16, v4);
  Traits::store(p + 20, v5);
  Traits::store(p + 24, v6);
  Traits::store(p + 28, v7);
}

template <typename T>
inline void neon_sort64_inplace(T* p) {
  using Traits = NeonSortTraits<T>;
  auto v0 = Traits::load(p + 0);
  auto v1 = Traits::load(p + 4);
  auto v2 = Traits::load(p + 8);
  auto v3 = Traits::load(p + 12);
  auto v4 = Traits::load(p + 16);
  auto v5 = Traits::load(p + 20);
  auto v6 = Traits::load(p + 24);
  auto v7 = Traits::load(p + 28);
  auto v8 = Traits::load(p + 32);
  auto v9 = Traits::load(p + 36);
  auto v10 = Traits::load(p + 40);
  auto v11 = Traits::load(p + 44);
  auto v12 = Traits::load(p + 48);
  auto v13 = Traits::load(p + 52);
  auto v14 = Traits::load(p + 56);
  auto v15 = Traits::load(p + 60);
  sort64_regs<T>(
      v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);
  Traits::store(p + 0, v0);
  Traits::store(p + 4, v1);
  Traits::store(p + 8, v2);
  Traits::store(p + 12, v3);
  Traits::store(p + 16, v4);
  Traits::store(p + 20, v5);
  Traits::store(p + 24, v6);
  Traits::store(p + 28, v7);
  Traits::store(p + 32, v8);
  Traits::store(p + 36, v9);
  Traits::store(p + 40, v10);
  Traits::store(p + 44, v11);
  Traits::store(p + 48, v12);
  Traits::store(p + 52, v13);
  Traits::store(p + 56, v14);
  Traits::store(p + 60, v15);
}

template <typename T>
void neon_sort_small_no_nan(T* p, size_t n) {
  assert(n <= 64);
  using Traits = NeonSortTraits<T>;
  if (n <= 1) {
    return;
  }
  if (n == 2) {
    cas_scalar(p[0], p[1]);
    return;
  }
  if (n == 3) {
    cas_scalar(p[0], p[1]);
    cas_scalar(p[1], p[2]);
    cas_scalar(p[0], p[1]);
    return;
  }
  if (n == 4) {
    cas_scalar(p[0], p[1]);
    cas_scalar(p[2], p[3]);
    cas_scalar(p[0], p[2]);
    cas_scalar(p[1], p[3]);
    cas_scalar(p[1], p[2]);
    return;
  }
  if (n == 8) {
    neon_sort8_inplace(p);
    return;
  }
  if (n < 8) {
    alignas(16) T buf[8];
    std::memcpy(buf, p, n * sizeof(T));
    for (size_t i = n; i < 8; ++i) {
      buf[i] = Traits::sentinel();
    }
    neon_sort8_inplace(buf);
    std::memcpy(p, buf, n * sizeof(T));
    return;
  }
  if (n == 16) {
    neon_sort16_inplace(p);
    return;
  }
  if (n < 16) {
    alignas(16) T buf[16];
    std::memcpy(buf, p, n * sizeof(T));
    for (size_t i = n; i < 16; ++i) {
      buf[i] = Traits::sentinel();
    }
    neon_sort16_inplace(buf);
    std::memcpy(p, buf, n * sizeof(T));
    return;
  }
  if (n == 32) {
    neon_sort32_inplace(p);
    return;
  }
  if (n < 32) {
    alignas(16) T buf[32];
    std::memcpy(buf, p, n * sizeof(T));
    for (size_t i = n; i < 32; ++i) {
      buf[i] = Traits::sentinel();
    }
    neon_sort32_inplace(buf);
    std::memcpy(p, buf, n * sizeof(T));
    return;
  }
  if (n == 64) {
    neon_sort64_inplace(p);
    return;
  }
  alignas(16) T buf[64];
  std::memcpy(buf, p, n * sizeof(T));
  for (size_t i = n; i < 64; ++i) {
    buf[i] = Traits::sentinel();
  }
  neon_sort64_inplace(buf);
  std::memcpy(p, buf, n * sizeof(T));
}

template <typename T>
inline void drain_merge_tail(
    const T* wbuf,
    size_t nw,
    const T* a,
    size_t ia,
    size_t na,
    const T* b,
    size_t ib,
    size_t nb,
    T* dst,
    size_t out) {
  size_t iw = 0;
  while (iw < nw && ia < na && ib < nb) {
    T vw = wbuf[iw];
    T va = a[ia];
    T vb = b[ib];
    if (total_le(vw, va) && total_le(vw, vb)) {
      dst[out++] = vw;
      ++iw;
    } else if (total_le(va, vb)) {
      dst[out++] = va;
      ++ia;
    } else {
      dst[out++] = vb;
      ++ib;
    }
  }
  if (iw < nw && ia < na) {
    std::merge(wbuf + iw, wbuf + nw, a + ia, a + na, dst + out, total_lt<T>);
  } else if (iw < nw && ib < nb) {
    std::merge(wbuf + iw, wbuf + nw, b + ib, b + nb, dst + out, total_lt<T>);
  } else if (ia < na && ib < nb) {
    std::merge(a + ia, a + na, b + ib, b + nb, dst + out, total_lt<T>);
  } else if (iw < nw) {
    std::memcpy(dst + out, wbuf + iw, (nw - iw) * sizeof(T));
  } else if (ia < na) {
    std::memcpy(dst + out, a + ia, (na - ia) * sizeof(T));
  } else if (ib < nb) {
    std::memcpy(dst + out, b + ib, (nb - ib) * sizeof(T));
  }
}

template <typename T>
void neon_merge_runs(
    const T* __restrict a,
    size_t na,
    const T* __restrict b,
    size_t nb,
    T* __restrict dst) {
  using Traits = NeonSortTraits<T>;
  if (total_le(a[na - 1], b[0])) {
    std::memcpy(dst, a, na * sizeof(T));
    std::memcpy(dst + na, b, nb * sizeof(T));
    return;
  }
  if (na >= 16 && nb >= 16) {
    auto w0 = Traits::load(a + 0);
    auto w1 = Traits::load(a + 4);
    auto w2 = Traits::load(a + 8);
    auto w3 = Traits::load(a + 12);
    auto x0 = Traits::load(b + 0);
    auto x1 = Traits::load(b + 4);
    auto x2 = Traits::load(b + 8);
    auto x3 = Traits::load(b + 12);
    size_t ia = 16;
    size_t ib = 16;
    size_t out = 0;

    merge32_regs<T>(w0, w1, w2, w3, x0, x1, x2, x3);
    Traits::store(dst + out + 0, w0);
    Traits::store(dst + out + 4, w1);
    Traits::store(dst + out + 8, w2);
    Traits::store(dst + out + 12, w3);
    out += 16;
    w0 = x0;
    w1 = x1;
    w2 = x2;
    w3 = x3;

    while (ia + 16 <= na && ib + 16 <= nb) {
      bool take_a = total_le(a[ia], b[ib]);
      const T* src = take_a ? (a + ia) : (b + ib);
      ia += take_a ? 16 : 0;
      ib += take_a ? 0 : 16;
      x0 = Traits::load(src + 0);
      x1 = Traits::load(src + 4);
      x2 = Traits::load(src + 8);
      x3 = Traits::load(src + 12);
      merge32_regs<T>(w0, w1, w2, w3, x0, x1, x2, x3);
      Traits::store(dst + out + 0, w0);
      Traits::store(dst + out + 4, w1);
      Traits::store(dst + out + 8, w2);
      Traits::store(dst + out + 12, w3);
      out += 16;
      w0 = x0;
      w1 = x1;
      w2 = x2;
      w3 = x3;
    }

    alignas(16) T wbuf[16];
    Traits::store(wbuf + 0, w0);
    Traits::store(wbuf + 4, w1);
    Traits::store(wbuf + 8, w2);
    Traits::store(wbuf + 12, w3);
    drain_merge_tail(wbuf, 16, a, ia, na, b, ib, nb, dst, out);
    return;
  }

  if (na >= 8 && nb >= 8) {
    auto w0 = Traits::load(a + 0);
    auto w1 = Traits::load(a + 4);
    auto x0 = Traits::load(b + 0);
    auto x1 = Traits::load(b + 4);
    size_t ia = 8;
    size_t ib = 8;
    size_t out = 0;

    merge16_regs<T>(w0, w1, x0, x1);
    Traits::store(dst + out + 0, w0);
    Traits::store(dst + out + 4, w1);
    out += 8;
    w0 = x0;
    w1 = x1;

    while (ia + 8 <= na && ib + 8 <= nb) {
      bool take_a = total_le(a[ia], b[ib]);
      const T* src = take_a ? (a + ia) : (b + ib);
      ia += take_a ? 8 : 0;
      ib += take_a ? 0 : 8;
      x0 = Traits::load(src + 0);
      x1 = Traits::load(src + 4);
      merge16_regs<T>(w0, w1, x0, x1);
      Traits::store(dst + out + 0, w0);
      Traits::store(dst + out + 4, w1);
      out += 8;
      w0 = x0;
      w1 = x1;
    }

    alignas(16) T wbuf[8];
    Traits::store(wbuf + 0, w0);
    Traits::store(wbuf + 4, w1);
    drain_merge_tail(wbuf, 8, a, ia, na, b, ib, nb, dst, out);
    return;
  }

  std::merge(a, a + na, b, b + nb, dst, total_lt<T>);
}

template <typename T>
void neon_mergesort_no_nan(T* data, size_t n, std::vector<T>& scratch) {
  if (n <= 64) {
    neon_sort_small_no_nan(data, n);
    return;
  }
  for (size_t i = 0; i < n; i += 64) {
    size_t len = std::min<size_t>(64, n - i);
    if (len == 64) {
      neon_sort64_inplace(data + i);
    } else {
      neon_sort_small_no_nan(data + i, len);
    }
  }
  alignas(16) T stack_tmp[256];
  T* tmp_ptr = stack_tmp;
  if (n > 256) {
    if (scratch.size() < n) {
      scratch.resize(n);
    }
    tmp_ptr = scratch.data();
  }
  T* src = data;
  T* dst = tmp_ptr;
  for (size_t run = 64; run < n; run *= 2) {
    for (size_t i = 0; i < n;) {
      size_t rem = n - i;
      size_t left = std::min(run, rem);
      size_t total = std::min(2 * run, rem);
      if (left < total) {
        neon_merge_runs(src + i, left, src + i + left, total - left, dst + i);
      } else {
        std::memcpy(dst + i, src + i, total * sizeof(T));
      }
      i += total;
    }
    std::swap(src, dst);
  }
  if (src != data) {
    std::memcpy(data, src, n * sizeof(T));
  }
}

inline bool has_nan_f32(const float* data, size_t n) {
  uint32x4_t ok0 = vdupq_n_u32(0xFFFFFFFFu);
  uint32x4_t ok1 = ok0;
  uint32x4_t ok2 = ok0;
  uint32x4_t ok3 = ok0;
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    float32x4_t v0 = vld1q_f32(data + i + 0);
    float32x4_t v1 = vld1q_f32(data + i + 4);
    float32x4_t v2 = vld1q_f32(data + i + 8);
    float32x4_t v3 = vld1q_f32(data + i + 12);
    ok0 = vandq_u32(ok0, vceqq_f32(v0, v0));
    ok1 = vandq_u32(ok1, vceqq_f32(v1, v1));
    ok2 = vandq_u32(ok2, vceqq_f32(v2, v2));
    ok3 = vandq_u32(ok3, vceqq_f32(v3, v3));
  }
  ok0 = vandq_u32(vandq_u32(ok0, ok1), vandq_u32(ok2, ok3));
  for (; i + 4 <= n; i += 4) {
    float32x4_t v = vld1q_f32(data + i);
    ok0 = vandq_u32(ok0, vceqq_f32(v, v));
  }
  if (vminvq_u32(ok0) == 0) {
    return true;
  }
  for (; i < n; ++i) {
    if (std::isnan(data[i])) {
      return true;
    }
  }
  return false;
}

inline size_t
move_nans_to_end(float* data, size_t n, std::vector<float>& scratch) {
  float stack_nans[256];
  float* nan_ptr = stack_nans;
  if (n > 256) {
    if (scratch.size() < n) {
      scratch.resize(n);
    }
    nan_ptr = scratch.data();
  }
  size_t w = 0;
  size_t nan_cnt = 0;
  for (size_t i = 0; i < n; ++i) {
    if (std::isnan(data[i])) {
      nan_ptr[nan_cnt++] = data[i];
    } else {
      data[w++] = data[i];
    }
  }
  if (nan_cnt > 0) {
    std::memcpy(data + w, nan_ptr, nan_cnt * sizeof(float));
  }
  return w;
}

template <typename T>
inline void neon_sort_row(T* data, size_t n, std::vector<T>& scratch) {
  if (n <= 1) {
    return;
  }
  if constexpr (std::is_same_v<T, float>) {
    if (has_nan_f32(data, n)) {
      n = move_nans_to_end(data, n, scratch);
    }
  }
  neon_mergesort_no_nan(data, n, scratch);
}

#endif // defined(MLX_CPU_USE_NEON_SORT)

template <typename T>
void sort(array& out, int axis) {
  if (out.size() == 0) {
    return;
  }

  // Get axis, shape and stride info
  axis = axis < 0 ? axis + out.ndim() : axis;
  size_t in_size = out.size();
  size_t n_rows = in_size / out.shape(axis);

  auto remaining_shape = out.shape();
  remaining_shape.erase(remaining_shape.begin() + axis);

  auto remaining_strides = out.strides();
  remaining_strides.erase(remaining_strides.begin() + axis);

  auto axis_stride = out.strides()[axis];
  auto axis_size = out.shape(axis);

  if (axis_size <= 1) {
    return;
  }

  // Perform sorting in place
  ContiguousIterator src_it(
      remaining_shape, remaining_strides, remaining_shape.size());
  auto out_ptr = out.data<T>();

#if defined(MLX_CPU_USE_NEON_SORT)
  if constexpr (
      std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t> ||
      std::is_same_v<T, float>) {
    size_t n = static_cast<size_t>(axis_size);
    std::vector<T> scratch;
    if (axis_stride == 1) {
      if (n > 256) {
        scratch.resize(n);
      }
      for (size_t i = 0; i < n_rows; ++i) {
        neon_sort_row(out_ptr + src_it.loc, n, scratch);
        src_it.step();
      }
    } else {
      std::vector<T> row_buf;
      alignas(16) T stack_row[64];
      T* row_ptr = stack_row;
      if (n > 64) {
        row_buf.resize(n);
        row_ptr = row_buf.data();
        if (n > 256) {
          scratch.resize(n);
        }
      }
      for (size_t i = 0; i < n_rows; ++i) {
        T* data_ptr = out_ptr + src_it.loc;
        for (size_t j = 0; j < n; ++j) {
          row_ptr[j] = data_ptr[static_cast<int64_t>(j) * axis_stride];
        }
        neon_sort_row(row_ptr, n, scratch);
        for (size_t j = 0; j < n; ++j) {
          data_ptr[static_cast<int64_t>(j) * axis_stride] = row_ptr[j];
        }
        src_it.step();
      }
    }
    return;
  }
#endif

  for (size_t i = 0; i < n_rows; ++i) {
    T* data_ptr = out_ptr + src_it.loc;

    StridedIterator st(data_ptr, axis_stride, 0);
    StridedIterator ed(data_ptr, axis_stride, axis_size);

    std::stable_sort(st, ed, nan_aware_less<T>);
    src_it.step();
  }
}

template <typename T, typename IdxT = uint32_t>
void argsort(const array& in, array& out, int axis) {
  if (in.size() == 0) {
    return;
  }

  // Get axis, shape and stride info
  axis = axis < 0 ? axis + in.ndim() : axis;
  size_t n_rows = in.size() / in.shape(axis);

  auto in_remaining_shape = in.shape();
  in_remaining_shape.erase(in_remaining_shape.begin() + axis);

  auto in_remaining_strides = in.strides();
  in_remaining_strides.erase(in_remaining_strides.begin() + axis);

  auto out_remaining_shape = out.shape();
  out_remaining_shape.erase(out_remaining_shape.begin() + axis);

  auto out_remaining_strides = out.strides();
  out_remaining_strides.erase(out_remaining_strides.begin() + axis);

  auto in_stride = in.strides()[axis];
  auto out_stride = out.strides()[axis];
  auto axis_size = in.shape(axis);

  // Perform sorting
  ContiguousIterator in_it(
      in_remaining_shape, in_remaining_strides, in_remaining_shape.size());
  ContiguousIterator out_it(
      out_remaining_shape, out_remaining_strides, out_remaining_shape.size());
  auto in_ptr = in.data<T>();
  auto out_ptr = out.data<IdxT>();
  for (int i = 0; i < n_rows; i++) {
    const T* data_ptr = in_ptr + in_it.loc;
    IdxT* idx_ptr = out_ptr + out_it.loc;

    in_it.step();
    out_it.step();

    StridedIterator st_(idx_ptr, out_stride, 0);
    StridedIterator ed_(idx_ptr, out_stride, axis_size);

    // Initialize with iota
    std::iota(st_, ed_, IdxT(0));

    // Sort according to vals
    StridedIterator st(idx_ptr, out_stride, 0);
    StridedIterator ed(idx_ptr, out_stride, axis_size);

    std::stable_sort(st, ed, [data_ptr, in_stride](IdxT a, IdxT b) {
      auto v1 = data_ptr[a * in_stride];
      auto v2 = data_ptr[b * in_stride];

      // Handle NaNs (place them at the end)
      if constexpr (is_floating_point_v<T> || std::is_same_v<T, complex64_t>) {
        if (mlx::core::isnan(v1))
          return false;
        if (mlx::core::isnan(v2))
          return true;
      }

      return v1 < v2 || (v1 == v2 && a < b);
    });
  }
}

template <typename T>
void partition(array& out, int axis, int kth) {
  if (out.size() == 0) {
    return;
  }

  // Get axis, shape and stride info
  axis = axis < 0 ? axis + out.ndim() : axis;
  size_t in_size = out.size();
  size_t n_rows = in_size / out.shape(axis);

  auto remaining_shape = out.shape();
  remaining_shape.erase(remaining_shape.begin() + axis);

  auto remaining_strides = out.strides();
  remaining_strides.erase(remaining_strides.begin() + axis);

  auto axis_stride = out.strides()[axis];
  int axis_size = out.shape(axis);

  kth = kth < 0 ? kth + axis_size : kth;

  // Perform partition in place
  ContiguousIterator src_it(
      remaining_shape, remaining_strides, remaining_shape.size());
  auto out_ptr = out.data<T>();
  for (int i = 0; i < n_rows; i++) {
    T* data_ptr = out_ptr + src_it.loc;
    src_it.step();

    StridedIterator st(data_ptr, axis_stride, 0);
    StridedIterator md(data_ptr, axis_stride, kth);
    StridedIterator ed(data_ptr, axis_stride, axis_size);

    std::nth_element(st, md, ed, nan_aware_less<T>);
  }
}

template <typename T, typename IdxT = uint32_t>
void argpartition(const array& in, array& out, int axis, int kth) {
  if (in.size() == 0) {
    return;
  }

  // Get axis, shape and stride info
  axis = axis < 0 ? axis + in.ndim() : axis;
  size_t n_rows = in.size() / in.shape(axis);

  auto in_remaining_shape = in.shape();
  in_remaining_shape.erase(in_remaining_shape.begin() + axis);

  auto in_remaining_strides = in.strides();
  in_remaining_strides.erase(in_remaining_strides.begin() + axis);

  auto out_remaining_shape = out.shape();
  out_remaining_shape.erase(out_remaining_shape.begin() + axis);

  auto out_remaining_strides = out.strides();
  out_remaining_strides.erase(out_remaining_strides.begin() + axis);

  auto in_stride = in.strides()[axis];
  auto out_stride = out.strides()[axis];
  auto axis_size = in.shape(axis);

  kth = kth < 0 ? kth + axis_size : kth;

  // Perform partition
  ContiguousIterator in_it(
      in_remaining_shape, in_remaining_strides, in_remaining_shape.size());
  ContiguousIterator out_it(
      out_remaining_shape, out_remaining_strides, out_remaining_shape.size());

  auto in_ptr = in.data<T>();
  auto out_ptr = out.data<IdxT>();

  for (int i = 0; i < n_rows; i++) {
    const T* data_ptr = in_ptr + in_it.loc;
    IdxT* idx_ptr = out_ptr + out_it.loc;
    in_it.step();
    out_it.step();

    StridedIterator st_(idx_ptr, out_stride, 0);
    StridedIterator ed_(idx_ptr, out_stride, axis_size);

    // Initialize with iota
    std::iota(st_, ed_, IdxT(0));

    // Sort according to vals
    StridedIterator st(idx_ptr, out_stride, 0);
    StridedIterator md(idx_ptr, out_stride, kth);
    StridedIterator ed(idx_ptr, out_stride, axis_size);

    std::nth_element(st, md, ed, [data_ptr, in_stride](IdxT a, IdxT b) {
      auto v1 = data_ptr[a * in_stride];
      auto v2 = data_ptr[b * in_stride];

      // Handle NaNs (place them at the end)
      if constexpr (is_floating_point_v<T> || std::is_same_v<T, complex64_t>) {
        if (mlx::core::isnan(v1))
          return false;
        if (mlx::core::isnan(v2))
          return true;
      }

      return v1 < v2 || (v1 == v2 && a < b);
    });
  }
}

template <typename T, bool Right>
void searchsorted(const array& a, const array& v, array& out) {
  auto n = static_cast<uint32_t>(a.size());
  auto a_stride = a.strides()[0]; // sequence is 1D
  const T* a_ptr = a.data<T>();
  const T* v_ptr = v.data<T>();
  uint32_t* out_ptr = out.data<uint32_t>();

  auto bound = [a_ptr, a_stride, n](T x) {
    uint32_t lo = 0;
    uint32_t hi = n;
    while (lo < hi) {
      uint32_t mid = lo + (hi - lo) / 2;
      T m = a_ptr[static_cast<int64_t>(mid) * a_stride];
      bool below = Right ? !nan_aware_less(x, m) : nan_aware_less(m, x);
      if (below) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return lo;
  };

  if (v.flags().row_contiguous) {
    for (size_t i = 0; i < v.size(); ++i) {
      out_ptr[i] = bound(v_ptr[i]);
    }
  } else {
    ContiguousIterator it(v);
    for (size_t i = 0; i < v.size(); ++i) {
      out_ptr[i] = bound(v_ptr[it.loc]);
      it.step();
    }
  }
}

} // namespace

void ArgSort::eval_cpu(const std::vector<array>& inputs, array& out) {
  assert(inputs.size() == 1);
  auto& in = inputs[0];

  // Allocate output
  out.set_data(allocator::malloc(out.nbytes()));

  if (out.size() == 0) {
    return;
  }

  auto& encoder = cpu::get_command_encoder(stream());
  encoder.set_input_array(in);
  encoder.set_input_array(out);
  encoder.dispatch([in = array::unsafe_weak_copy(in),
                    out = array::unsafe_weak_copy(out),
                    axis_ = axis_]() mutable {
    dispatch_all_types(in.dtype(), [&](auto type_tag) {
      argsort<MLX_GET_TYPE(type_tag)>(in, out, axis_);
    });
  });
}

void Sort::eval_cpu(const std::vector<array>& inputs, array& out) {
  assert(inputs.size() == 1);
  auto& in = inputs[0];

  int axis = axis_;
  if (axis < 0) {
    axis += in.ndim();
  }

  // Copy input to output
  CopyType ctype = (in.flags().contiguous && in.strides()[axis] != 0)
      ? CopyType::Vector
      : CopyType::General;
  copy_cpu(in, out, ctype, stream());

  if (out.size() == 0) {
    return;
  }

  auto& encoder = cpu::get_command_encoder(stream());
  encoder.set_output_array(out);
  encoder.dispatch([out = array::unsafe_weak_copy(out), axis]() mutable {
    dispatch_all_types(out.dtype(), [&](auto type_tag) {
      sort<MLX_GET_TYPE(type_tag)>(out, axis);
    });
  });
}

void ArgPartition::eval_cpu(const std::vector<array>& inputs, array& out) {
  assert(inputs.size() == 1);
  auto& in = inputs[0];

  // Allocate output
  out.set_data(allocator::malloc(out.nbytes()));

  auto& encoder = cpu::get_command_encoder(stream());
  encoder.set_input_array(in);
  encoder.set_input_array(out);
  encoder.dispatch([in = array::unsafe_weak_copy(in),
                    out = array::unsafe_weak_copy(out),
                    axis_ = axis_,
                    kth_ = kth_]() mutable {
    dispatch_all_types(in.dtype(), [&](auto type_tag) {
      argpartition<MLX_GET_TYPE(type_tag)>(in, out, axis_, kth_);
    });
  });
}

void Partition::eval_cpu(const std::vector<array>& inputs, array& out) {
  assert(inputs.size() == 1);
  auto& in = inputs[0];

  // Copy input to output
  CopyType ctype = (in.flags().contiguous && in.strides()[axis_] != 0)
      ? CopyType::Vector
      : CopyType::General;
  copy_cpu(in, out, ctype, stream());

  auto& encoder = cpu::get_command_encoder(stream());
  encoder.set_output_array(out);
  encoder.dispatch([out = array::unsafe_weak_copy(out),
                    axis_ = axis_,
                    kth_ = kth_]() mutable {
    dispatch_all_types(out.dtype(), [&](auto type_tag) {
      partition<MLX_GET_TYPE(type_tag)>(out, axis_, kth_);
    });
  });
}

void SearchSorted::eval_cpu(const std::vector<array>& inputs, array& out) {
  assert(inputs.size() == 2);
  auto& a = inputs[0];
  auto& v = inputs[1];

  out.set_data(allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }

  auto& encoder = cpu::get_command_encoder(stream());
  encoder.set_input_array(a);
  encoder.set_input_array(v);
  encoder.set_output_array(out);
  encoder.dispatch([a = array::unsafe_weak_copy(a),
                    v = array::unsafe_weak_copy(v),
                    out = array::unsafe_weak_copy(out),
                    right = right_]() mutable {
    dispatch_all_types(a.dtype(), [&](auto type_tag) {
      using T = MLX_GET_TYPE(type_tag);
      if (right) {
        searchsorted<T, true>(a, v, out);
      } else {
        searchsorted<T, false>(a, v, out);
      }
    });
  });
}

} // namespace mlx::core
