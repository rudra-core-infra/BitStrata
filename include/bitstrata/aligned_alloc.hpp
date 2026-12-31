#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#define BITSTRATA_HAS_POSIX_MMAP 1
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace bitstrata {

inline constexpr size_t kCacheLineBytes = 64;

inline constexpr size_t round_up_alignment(size_t bytes, size_t alignment) noexcept {
    if (bytes == 0) {
        return 0;
    }
    const size_t rem = bytes % alignment;
    return rem == 0 ? bytes : (bytes + (alignment - rem));
}

// RAII read-only memory-mapped file region with POSIX mmap + clean heap fallback.
class MmapRegion {
public:
    MmapRegion() noexcept = default;

    ~MmapRegion() noexcept {
        close();
    }

    MmapRegion(const MmapRegion&) = delete;
    MmapRegion& operator=(const MmapRegion&) = delete;

    MmapRegion(MmapRegion&& other) noexcept
        : data_(other.data_), size_(other.size_), is_mmap_(other.is_mmap_) {
        other.data_ = nullptr;
        other.size_ = 0;
        other.is_mmap_ = false;
    }

    MmapRegion& operator=(MmapRegion&& other) noexcept {
        if (this != &other) {
            close();
            data_ = other.data_;
            size_ = other.size_;
            is_mmap_ = other.is_mmap_;
            other.data_ = nullptr;
            other.size_ = 0;
            other.is_mmap_ = false;
        }
        return *this;
    }

    void open_read_only(const std::string& path) {
        close();
#if defined(BITSTRATA_HAS_POSIX_MMAP)
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("Failed to open file for mmap: " + path);
        }
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size < 0) {
            ::close(fd);
            throw std::runtime_error("Failed to stat file for mmap: " + path);
        }
        const size_t sz = static_cast<size_t>(st.st_size);
        if (sz == 0) {
            ::close(fd);
            throw std::runtime_error("Cannot mmap empty file: " + path);
        }
        void* addr = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (addr == MAP_FAILED) {
            throw std::runtime_error("mmap() failed for file: " + path);
        }
        data_ = static_cast<const uint8_t*>(addr);
        size_ = sz;
        is_mmap_ = true;
#else
        std::ifstream is(path, std::ios::binary | std::ios::ate);
        if (!is) {
            throw std::runtime_error("Failed to open file for read fallback: " + path);
        }
        const std::streamoff end_pos = is.tellg();
        if (end_pos <= 0) {
            throw std::runtime_error("Cannot map empty file: " + path);
        }
        const size_t sz = static_cast<size_t>(end_pos);
        const size_t aligned_sz = round_up_alignment(sz, kCacheLineBytes);
        void* buf = std::aligned_alloc(kCacheLineBytes, aligned_sz);
        if (buf == nullptr) {
            throw std::bad_alloc();
        }
        is.seekg(0, std::ios::beg);
        if (!is.read(reinterpret_cast<char*>(buf), static_cast<std::streamsize>(sz))) {
            std::free(buf);
            throw std::runtime_error("Short read in MmapRegion fallback: " + path);
        }
        data_ = static_cast<const uint8_t*>(buf);
        size_ = sz;
        is_mmap_ = false;
#endif
    }

    void advise_willneed(size_t offset, size_t length) const noexcept {
#if defined(BITSTRATA_HAS_POSIX_MMAP) && defined(MADV_WILLNEED)
        if (is_mmap_ && data_ != nullptr && offset < size_ && length > 0) {
            const size_t clamped = (length > size_ - offset) ? (size_ - offset) : length;
            const size_t page_sz = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
            const size_t base_off = (page_sz > 0) ? (offset & ~(page_sz - 1)) : offset;
            const size_t adj_len = clamped + (offset - base_off);
            (void)::madvise(const_cast<uint8_t*>(data_ + base_off), adj_len, MADV_WILLNEED);
        }
#else
        (void)offset;
        (void)length;
#endif
    }

    void advise_random(size_t offset, size_t length) const noexcept {
#if defined(BITSTRATA_HAS_POSIX_MMAP) && defined(MADV_RANDOM)
        if (is_mmap_ && data_ != nullptr && offset < size_ && length > 0) {
            const size_t clamped = (length > size_ - offset) ? (size_ - offset) : length;
            const size_t page_sz = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
            const size_t base_off = (page_sz > 0) ? (offset & ~(page_sz - 1)) : offset;
            const size_t adj_len = clamped + (offset - base_off);
            (void)::madvise(const_cast<uint8_t*>(data_ + base_off), adj_len, MADV_RANDOM);
        }
#else
        (void)offset;
        (void)length;
#endif
    }

    void close() noexcept {
        if (data_ != nullptr) {
#if defined(BITSTRATA_HAS_POSIX_MMAP)
            if (is_mmap_) {
                (void)::munmap(const_cast<uint8_t*>(data_), size_);
            } else {
                std::free(const_cast<uint8_t*>(data_));
            }
#else
            std::free(const_cast<uint8_t*>(data_));
#endif
            data_ = nullptr;
            size_ = 0;
            is_mmap_ = false;
        }
    }

    const uint8_t* data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    bool is_open() const noexcept { return data_ != nullptr; }
    bool is_posix_mmap() const noexcept { return is_mmap_; }

private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    bool is_mmap_ = false;
};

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
        : data_(other.data_),
          size_(other.size_),
          alloc_bytes_(other.alloc_bytes_),
          external_view_(other.external_view_) {
        other.data_ = nullptr;
        other.size_ = 0;
        other.alloc_bytes_ = 0;
        other.external_view_ = false;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = other.data_;
            size_ = other.size_;
            alloc_bytes_ = other.alloc_bytes_;
            external_view_ = other.external_view_;
            other.data_ = nullptr;
            other.size_ = 0;
            other.alloc_bytes_ = 0;
            other.external_view_ = false;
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
        external_view_ = false;
    }

    // Attach a non-owning read-only view (e.g., into an MmapRegion).
    void attach_view(const T* ptr, size_t count) noexcept {
        reset();
        if (count == 0 || ptr == nullptr) {
            return;
        }
        data_ = const_cast<T*>(ptr);
        size_ = count;
        alloc_bytes_ = count * sizeof(T);
        external_view_ = true;
    }

    void materialize_copy() {
        if (!external_view_ || data_ == nullptr || size_ == 0) {
            return;
        }
        const T* src = data_;
        const size_t count = size_;
        if (count > (static_cast<size_t>(-1) - Alignment) / sizeof(T)) {
            throw std::overflow_error("AlignedBuffer materialize overflow");
        }
        const size_t raw_bytes = count * sizeof(T);
        const size_t aligned_bytes = round_up_alignment(raw_bytes, Alignment);
        void* ptr = std::aligned_alloc(Alignment, aligned_bytes);
        if (ptr == nullptr) {
            throw std::bad_alloc();
        }
        std::memcpy(ptr, src, raw_bytes);
        if (aligned_bytes > raw_bytes) {
            std::memset(static_cast<uint8_t*>(ptr) + raw_bytes, 0, aligned_bytes - raw_bytes);
        }
        data_ = static_cast<T*>(ptr);
        alloc_bytes_ = aligned_bytes;
        external_view_ = false;
    }

    void reset() noexcept {
        if (data_ != nullptr) {
            if (!external_view_) {
                std::free(data_);
            }
            data_ = nullptr;
            size_ = 0;
            alloc_bytes_ = 0;
            external_view_ = false;
        }
    }

    void zero() noexcept {
        if (data_ != nullptr && alloc_bytes_ > 0 && !external_view_) {
            std::memset(data_, 0, alloc_bytes_);
        }
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }

    size_t size() const noexcept { return size_; }
    size_t size_bytes() const noexcept { return size_ * sizeof(T); }
    size_t capacity_bytes() const noexcept { return alloc_bytes_; }
    bool empty() const noexcept { return size_ == 0; }
    bool is_external_view() const noexcept { return external_view_; }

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
    bool external_view_ = false;
};

}  // namespace bitstrata
