// Port of the reference's page sizing (vllm/config.py) and segment bases (csrc/cache_kernels.cu).
#include "memmgr/layout.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace memmgr {
namespace {

int round_up(int a, int b) { return (a + b - 1) / b * b; }
int cdiv(int a, int b) { return (a + b - 1) / b; }

void check(const TierSpec& t, int head_dim) {
  for (int bits : {t.key_bits, t.value_bits}) {
    if (bits <= 0 || kPackBits % bits) throw std::invalid_argument("bit-width must divide 16");
  }
  if ((head_dim / (kPackBits / t.key_bits)) % kKeyVecSize) {
    throw std::invalid_argument("key packs must be a multiple of the key vector size");
  }
}

}  // namespace

SegmentSizes segment_sizes(const TierSpec& t, int head_dim) {
  return {t.key_bits * head_dim / 8, 4 * t.key_groups, t.value_bits * head_dim / 8,
          4 * t.value_groups, 4, 4};
}

int block_bytes(const TierSpec& t, int n, int head_dim) {
  check(t, head_dim);
  const SegmentSizes s = segment_sizes(t, head_dim);
  int keys = round_up(n * s.key, kAlign) + round_up(n * s.key_meta, kAlign);
  keys = round_up(keys, kAlignKV);
  const int value_packs = head_dim / (kPackBits / t.value_bits);
  const int padded_values = cdiv(n, kValueVecSize) * value_packs * kValueVecSize * 2;
  const int values = round_up(padded_values, kAlign) + round_up(n * s.value_meta, kAlign);
  const int meta = round_up(n * kMetaBytes, kAlign);
  return round_up(keys + values + meta, kAlignKV);
}

int tokens_per_page(const TierSpec& t, int page_bytes, int head_dim) {
  if (page_bytes % kAlign) throw std::invalid_argument("page_bytes must be a multiple of 32");
  int n = page_bytes / segment_sizes(t, head_dim).total();
  while (n > 0 && block_bytes(t, n, head_dim) > page_bytes) --n;
  if (n <= 0) throw std::invalid_argument("page holds no token at this tier");
  return n;
}

int choose_page_bytes(const std::vector<TierSpec>& tiers, int head_dim, int lo, int hi) {
  bool have = false;
  double best = 0.0;
  int choice = 0;
  for (int step = lo / kAlign; step <= hi / kAlign; ++step) {
    const int page = step * kAlign;
    double worst = -std::numeric_limits<double>::infinity();
    for (const TierSpec& t : tiers) {
      const int n = tokens_per_page(t, page, head_dim);
      const double r = 1.0 - double(n * segment_sizes(t, head_dim).total()) / double(page);
      worst = std::max(worst, r);
    }
    if (!have || worst < best) {
      best = worst;
      choice = page;
      have = true;
    }
  }
  return choice;
}

SegmentOffsets segment_offsets(const TierSpec& t, int n, int head_dim) {
  const SegmentSizes s = segment_sizes(t, head_dim);
  const int key_meta = round_up(n * s.key, kAlign);
  const int value = round_up(n * s.key_meta + key_meta, kAlignKV);
  const int padded = round_up(n, kValueVecSize);
  const int value_meta = round_up(padded * s.value, kAlign) + value;
  const int score = round_up(n * s.value_meta, kAlign) + value_meta;
  const int position = score + 4 * n;
  return {0, key_meta, value, value_meta, score, position, position + 4 * n};
}

}  // namespace memmgr
