#pragma once

#include <iostream>
#include <vector>
#include <cstdint>

struct Frame {
  int u;
  int t;
  size_t idx1;
  size_t idx;
};

uint64_t pack_fstack(const std::vector<Frame>& v);
void print_stack(const std::vector<Frame>& v);

std::vector<int> to_vector(const std::vector<Frame>& v);
std::vector<int> unpack_vector(uint64_t packed, size_t original_size);
void print_packed_be(uint64_t packed);

std::vector<int> countRange(const std::vector<int>& vec, int i0, int i1, int K);

struct BetterHash {
    std::size_t operator()(uint64_t key) const {
        key ^= key >> 33;
        key *= 0xff51afd7ed558ccdULL;
        key ^= key >> 33;
        key *= 0xc4ceb9fe1a85ec53ULL;
        key ^= key >> 33;
        return static_cast<std::size_t>(key);
    }
};

struct Mix64Hash {
  inline uint64_t operator()(uint64_t x) const noexcept { // splitmix64 finalizer
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }
};
