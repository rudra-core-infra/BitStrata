#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "aligned_alloc.hpp"

namespace bitstrata {

// GINGER-style delta-varint (LEB128) compressed CSR adjacency store for cold graph vertices.
// Each vertex's neighbor list is sorted ascending and encoded as (n_0, n_1-n_0, n_2-n_1, ...).
class CompressedCSR {
public:
    CompressedCSR() = default;

    void build(const std::vector<std::vector<uint32_t>>& adj) {
        const size_t n = adj.size();
        num_nodes_ = n;
        offsets_.allocate(n + 1);
        degrees_.allocate(n);

        std::vector<uint8_t> temp_arena;
        size_t raw_edges = 0;
        std::vector<uint32_t> sorted_ids;

        for (size_t u = 0; u < n; ++u) {
            offsets_[u] = static_cast<uint64_t>(temp_arena.size());
            if (adj[u].empty()) {
                degrees_[u] = 0;
                continue;
            }
            sorted_ids.assign(adj[u].begin(), adj[u].end());
            std::sort(sorted_ids.begin(), sorted_ids.end());
            sorted_ids.erase(std::unique(sorted_ids.begin(), sorted_ids.end()), sorted_ids.end());

            const size_t deg = std::min<size_t>(sorted_ids.size(), 255);
            degrees_[u] = static_cast<uint8_t>(deg);
            raw_edges += deg;

            uint32_t prev = 0;
            for (size_t j = 0; j < deg; ++j) {
                const uint32_t nid = sorted_ids[j];
                const uint32_t delta = (j == 0) ? nid : (nid - prev);
                prev = nid;
                encode_varint(delta, temp_arena);
            }
        }
        offsets_[n] = static_cast<uint64_t>(temp_arena.size());

        raw_adj_bytes_ = raw_edges * sizeof(uint32_t);
        arena_.allocate(temp_arena.size());
        if (!temp_arena.empty()) {
            std::memcpy(arena_.data(), temp_arena.data(), temp_arena.size());
        }
        compressed_adj_bytes_ = temp_arena.size();
        meta_bytes_ = (n + 1) * sizeof(uint64_t) + n * sizeof(uint8_t);
    }

    // Zero-allocation inline decoder. Caller provides out_ids buffer of size >= degree(u).
    uint32_t decode_neighbors(uint32_t u, uint32_t* out_ids) const noexcept {
        const uint32_t deg = static_cast<uint32_t>(degrees_[u]);
        if (deg == 0) {
            return 0;
        }
        const uint8_t* ptr = arena_.data() + offsets_[u];
        uint32_t prev = 0;
        for (uint32_t j = 0; j < deg; ++j) {
            uint32_t delta = 0;
            uint32_t shift = 0;
            while (true) {
                const uint8_t byte_val = *ptr++;
                delta |= static_cast<uint32_t>(byte_val & 0x7FU) << shift;
                if ((byte_val & 0x80U) == 0U) {
                    break;
                }
                shift += 7;
            }
            const uint32_t nid = (j == 0) ? delta : (prev + delta);
            out_ids[j] = nid;
            prev = nid;
        }
        return deg;
    }

    uint32_t degree(uint32_t u) const noexcept {
        return static_cast<uint32_t>(degrees_[u]);
    }

    size_t num_nodes() const noexcept { return num_nodes_; }
    size_t raw_adj_bytes() const noexcept { return raw_adj_bytes_; }
    size_t compressed_adj_bytes() const noexcept { return compressed_adj_bytes_; }
    size_t total_bytes() const noexcept { return compressed_adj_bytes_ + meta_bytes_; }

    double csr_compression_ratio() const noexcept {
        if (compressed_adj_bytes_ == 0) {
            return 1.0;
        }
        return static_cast<double>(raw_adj_bytes_) / static_cast<double>(compressed_adj_bytes_);
    }

    template <typename OStream>
    void write_binary(OStream& os) const {
        const uint64_t hdr[4] = {
            static_cast<uint64_t>(num_nodes_),
            static_cast<uint64_t>(raw_adj_bytes_),
            static_cast<uint64_t>(compressed_adj_bytes_),
            static_cast<uint64_t>(meta_bytes_),
        };
        os.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        offsets_.write_binary(os);
        degrees_.write_binary(os);
        arena_.write_binary(os);
    }

    template <typename IStream>
    void read_binary(IStream& is, uint64_t remaining_bytes = UINT64_MAX,
                     size_t expected_nodes = 0) {
        uint64_t hdr[4] = {0, 0, 0, 0};
        if (remaining_bytes < sizeof(hdr) ||
            !is.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) {
            throw std::runtime_error("Truncated CompressedCSR header");
        }
        if (expected_nodes > 0 && hdr[0] != static_cast<uint64_t>(expected_nodes)) {
            throw std::runtime_error("Corrupt CompressedCSR node count mismatch");
        }
        if (hdr[0] > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            throw std::runtime_error("Corrupt CompressedCSR node count exceeds uint32_t");
        }
        num_nodes_ = static_cast<size_t>(hdr[0]);
        raw_adj_bytes_ = static_cast<size_t>(hdr[1]);
        compressed_adj_bytes_ = static_cast<size_t>(hdr[2]);
        meta_bytes_ = static_cast<size_t>(hdr[3]);

        uint64_t rem = remaining_bytes - sizeof(hdr);
        offsets_.read_binary(is, rem);
        if (offsets_.size() != num_nodes_ + 1) {
            throw std::runtime_error("Corrupt CompressedCSR offsets size");
        }
        const uint64_t off_bytes = sizeof(uint64_t) + static_cast<uint64_t>(offsets_.size()) * sizeof(uint64_t);
        rem = (rem >= off_bytes) ? (rem - off_bytes) : 0;

        degrees_.read_binary(is, rem);
        if (degrees_.size() != num_nodes_) {
            throw std::runtime_error("Corrupt CompressedCSR degrees size");
        }
        const uint64_t deg_bytes = sizeof(uint64_t) + static_cast<uint64_t>(degrees_.size());
        rem = (rem >= deg_bytes) ? (rem - deg_bytes) : 0;

        arena_.read_binary(is, rem);
        if (compressed_adj_bytes_ != arena_.size()) {
            throw std::runtime_error("Corrupt CompressedCSR compressed_adj_bytes mismatch");
        }

        validate_structure();
    }

    void attach_views(size_t num_nodes,
                      const uint64_t* offsets_ptr, size_t offsets_count,
                      const uint8_t* degrees_ptr, size_t degrees_count,
                      const uint8_t* arena_ptr, size_t arena_bytes,
                      size_t raw_adj_bytes) {
        if (offsets_count != num_nodes + 1) {
            throw std::runtime_error("Corrupt BSTRv500 CSR offsets size");
        }
        if (degrees_count != num_nodes) {
            throw std::runtime_error("Corrupt BSTRv500 CSR degrees size");
        }
        num_nodes_ = num_nodes;
        raw_adj_bytes_ = raw_adj_bytes;
        compressed_adj_bytes_ = arena_bytes;
        meta_bytes_ = (num_nodes + 1) * sizeof(uint64_t) + num_nodes * sizeof(uint8_t);
        offsets_.attach_view(offsets_ptr, offsets_count);
        degrees_.attach_view(degrees_ptr, degrees_count);
        arena_.attach_view(arena_ptr, arena_bytes);
        validate_structure();
    }

    const AlignedBuffer<uint64_t>& offsets_buf() const noexcept { return offsets_; }
    const AlignedBuffer<uint8_t>& degrees_buf() const noexcept { return degrees_; }
    const AlignedBuffer<uint8_t>& arena_buf() const noexcept { return arena_; }

    void validate_structure() const {
        // Strict untrusted-file verification of CSR offsets, LEB128 varints, and neighbor IDs.
        // Zero overhead in hot decode_neighbors() loop!
        if (offsets_.size() != num_nodes_ + 1) {
            throw std::runtime_error("Corrupt CompressedCSR offsets size");
        }
        if (degrees_.size() != num_nodes_) {
            throw std::runtime_error("Corrupt CompressedCSR degrees size");
        }
        if (compressed_adj_bytes_ != arena_.size()) {
            throw std::runtime_error("Corrupt CompressedCSR compressed_adj_bytes mismatch");
        }
        const uint64_t arena_sz = static_cast<uint64_t>(arena_.size());
        if (offsets_[0] != 0 || offsets_[num_nodes_] > arena_sz) {
            throw std::runtime_error("Corrupt CompressedCSR offset bounds");
        }
        for (size_t u = 0; u < num_nodes_; ++u) {
            const uint64_t start = offsets_[u];
            const uint64_t end = offsets_[u + 1];
            if (end < start || end > arena_sz) {
                throw std::runtime_error("Corrupt CompressedCSR non-monotonic offset");
            }
            const uint32_t deg = static_cast<uint32_t>(degrees_[u]);
            if (deg == 0) {
                if (end != start) {
                    throw std::runtime_error("Corrupt CompressedCSR unexpected bytes for zero-degree node");
                }
                continue;
            }
            if (deg > 64U) {
                throw std::runtime_error("Corrupt CompressedCSR node degree exceeds 64");
            }
            uint64_t pos = start;
            uint32_t prev = 0;
            for (uint32_t j = 0; j < deg; ++j) {
                uint32_t delta = 0;
                uint32_t shift = 0;
                bool terminated = false;
                while (pos < end) {
                    const uint8_t byte_val = arena_[static_cast<size_t>(pos++)];
                    if (shift > 28U || (shift == 28U && (byte_val & 0x70U) != 0U)) {
                        throw std::runtime_error("Corrupt CompressedCSR LEB128 varint overflow");
                    }
                    delta |= static_cast<uint32_t>(byte_val & 0x7FU) << shift;
                    if ((byte_val & 0x80U) == 0U) {
                        terminated = true;
                        break;
                    }
                    shift += 7U;
                }
                if (!terminated) {
                    throw std::runtime_error("Corrupt CompressedCSR truncated LEB128 varint");
                }
                if (j > 0 && delta > (std::numeric_limits<uint32_t>::max() - prev)) {
                    throw std::runtime_error("Corrupt CompressedCSR neighbor ID overflow");
                }
                const uint32_t nid = (j == 0) ? delta : (prev + delta);
                if (static_cast<size_t>(nid) >= num_nodes_) {
                    throw std::runtime_error("Corrupt CompressedCSR out-of-range neighbor ID");
                }
                prev = nid;
            }
            if (pos != end) {
                throw std::runtime_error("Corrupt CompressedCSR trailing bytes in adjacency list");
            }
        }
    }

private:
    static void encode_varint(uint32_t value, std::vector<uint8_t>& out) {
        while (value >= 0x80U) {
            out.push_back(static_cast<uint8_t>((value & 0x7FU) | 0x80U));
            value >>= 7;
        }
        out.push_back(static_cast<uint8_t>(value));
    }

    size_t num_nodes_ = 0;
    size_t raw_adj_bytes_ = 0;
    size_t compressed_adj_bytes_ = 0;
    size_t meta_bytes_ = 0;
    AlignedBuffer<uint64_t> offsets_;
    AlignedBuffer<uint8_t> degrees_;
    AlignedBuffer<uint8_t> arena_;
};

}  // namespace bitstrata
