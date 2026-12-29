#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace bitstrata {

inline constexpr size_t kCacheLineBytes = 64;

inline constexpr size_t round_up_alignment(size_t bytes, size_t alignment) noexcept {
    if (bytes == 0) {
        return 0;
    }
    const size_t rem = bytes % alignment;
    return rem == 0 ? bytes : (bytes + (alignment - rem));
}

template <typename T, size_t Alignment = kCacheLineBytes>
class AlignedBuffer {
    static_assert(std::is_trivially_copyable_v<T>,
                  "AlignedBuffer<T> requires trivially copyable T");
    static_assert((Alignment & (Alignment - 1)) == 0 && Alignment >= alignof(void*),
                  "Alignment must be a power of two >= alignof(void*)");

public:
    AlignedBuffer() noexcept = default;

    explicit AlignedBuffer(size_t count) {
        allocate(count);
    }

    ~AlignedBuffer() noexcept {
        reset();
    }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : data_(other.data_), size_(other.size_), alloc_bytes_(other.alloc_bytes_) {
        other.data_ = nullptr;
        other.size_ = 0;
        other.alloc_bytes_ = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = other.data_;
            size_ = other.size_;
            alloc_bytes_ = other.alloc_bytes_;
            other.data_ = nullptr;
            other.size_ = 0;
            other.alloc_bytes_ = 0;
        }
        return *this;
    }

    void allocate(size_t count) {
        reset();
        if (count == 0) {
            return;
        }
        if (count > (static_cast<size_t>(-1) - Alignment) / sizeof(T)) {
            throw std::overflow_error("AlignedBuffer allocation size overflow");
        }
        const size_t raw_bytes = count * sizeof(T);
        const size_t aligned_bytes = round_up_alignment(raw_bytes, Alignment);
        void* ptr = std::aligned_alloc(Alignment, aligned_bytes);
        if (ptr == nullptr) {
            throw std::bad_alloc();
        }
        std::memset(ptr, 0, aligned_bytes);
        data_ = static_cast<T*>(ptr);
        size_ = count;
        alloc_bytes_ = aligned_bytes;
    }

    void reset() noexcept {
        if (data_ != nullptr) {
            std::free(data_);
            data_ = nullptr;
            size_ = 0;
            alloc_bytes_ = 0;
        }
    }

    void zero() noexcept {
        if (data_ != nullptr && alloc_bytes_ > 0) {
            std::memset(data_, 0, alloc_bytes_);
        }
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }

    size_t size() const noexcept { return size_; }
    size_t size_bytes() const noexcept { return size_ * sizeof(T); }
    size_t capacity_bytes() const noexcept { return alloc_bytes_; }
    bool empty() const noexcept { return size_ == 0; }

    T& operator[](size_t idx) noexcept { return data_[idx]; }
    const T& operator[](size_t idx) const noexcept { return data_[idx]; }

    T* begin() noexcept { return data_; }
    const T* begin() const noexcept { return data_; }
    T* end() noexcept { return data_ + size_; }
    const T* end() const noexcept { return data_ + size_; }

    template <typename OStream>
    void write_binary(OStream& os) const {
        const uint64_t count = static_cast<uint64_t>(size_);
        os.write(reinterpret_cast<const char*>(&count), sizeof(uint64_t));
        if (count > 0) {
            os.write(reinterpret_cast<const char*>(data_),
                     static_cast<std::streamsize>(count * sizeof(T)));
        }
    }

    template <typename IStream>
    void read_binary(IStream& is, uint64_t remaining_bytes = UINT64_MAX) {
        uint64_t count = 0;
        if (remaining_bytes < sizeof(uint64_t) ||
            !is.read(reinterpret_cast<char*>(&count), sizeof(uint64_t))) {
            throw std::runtime_error("Truncated AlignedBuffer count header");
        }
        const uint64_t payload_limit = remaining_bytes - sizeof(uint64_t);
        if (count > payload_limit / sizeof(T)) {
            throw std::runtime_error("Corrupt AlignedBuffer count exceeds remaining file size");
        }
        if (count > static_cast<uint64_t>(static_cast<size_t>(-1) / sizeof(T))) {
            throw std::runtime_error("Corrupt AlignedBuffer count overflows size_t");
        }
        const uint64_t payload_bytes = count * sizeof(T);
        if (payload_bytes > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
            throw std::runtime_error("Corrupt AlignedBuffer payload exceeds streamsize");
        }
        allocate(static_cast<size_t>(count));
        if (count > 0) {
            if (!is.read(reinterpret_cast<char*>(data_),
                         static_cast<std::streamsize>(payload_bytes))) {
                reset();
                throw std::runtime_error("Truncated AlignedBuffer payload");
            }
        }
    }

private:
    T* data_ = nullptr;
    size_t size_ = 0;
    size_t alloc_bytes_ = 0;
};

}  // namespace bitstrata
