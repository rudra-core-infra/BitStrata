#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "aligned_alloc.hpp"

namespace bitstrata {

// L1D-resident open-addressed visited hash set (v3.2).
// Fixed 32 KiB slot table (8192 x uint32_t, fits Zen-4 32 KiB L1D cache).
// Guards against load factor > 75% (6144 entries) by transparently transitioning
// active entries once to the pre-allocated fallback generation-tagged array.
struct L1VisitedSet {
    static constexpr size_t kSlots = 8192U;
    static constexpr uint32_t kMask = static_cast<uint32_t>(kSlots - 1U);
    static constexpr uint32_t kMaxLoad = 6144U;
    static constexpr uint32_t kEmpty = 0xFFFFFFFFU;

    alignas(64) uint32_t slots[kSlots]{};
    uint32_t count = 0;
    bool overflowed = false;

    AlignedBuffer<uint32_t> fallback_tag;
    uint32_t cur_tag = 0;

    void init(size_t num_vectors) {
        fallback_tag.allocate(num_vectors);
        cur_tag = 0;
        reset();
    }

    void reset() noexcept {
        std::memset(slots, 0xFF, sizeof(slots));
        count = 0;
        overflowed = false;
    }

    // Returns true if `id` was already visited; otherwise records `id` and returns false.
    bool test_and_set(uint32_t id) noexcept {
        if (!overflowed) {
            if (count >= kMaxLoad) {
                transition_to_fallback();
                return fallback_test_and_set(id);
            }
            uint32_t idx = (id * 2654435761U) >> 19;
            while (true) {
                const uint32_t cur = slots[idx];
                if (cur == id) {
                    return true;
                }
                if (cur == kEmpty) {
                    slots[idx] = id;
                    ++count;
                    return false;
                }
                idx = (idx + 1U) & kMask;
            }
        }
        return fallback_test_and_set(id);
    }

    bool is_overflowed() const noexcept { return overflowed; }
    uint32_t active_count() const noexcept { return count; }

private:
    void transition_to_fallback() noexcept {
        ++cur_tag;
        if (cur_tag == 0U) {
            fallback_tag.zero();
            cur_tag = 1U;
        }
        const size_t n = fallback_tag.size();
        for (size_t s = 0; s < kSlots; ++s) {
            const uint32_t id = slots[s];
            if (id != kEmpty && static_cast<size_t>(id) < n) {
                fallback_tag[id] = cur_tag;
            }
        }
        overflowed = true;
    }

    bool fallback_test_and_set(uint32_t id) noexcept {
        if (fallback_tag[id] == cur_tag) {
            return true;
        }
        fallback_tag[id] = cur_tag;
        ++count;
        return false;
    }
};

}  // namespace bitstrata
