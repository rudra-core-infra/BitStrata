# BitStrata v6.1 (Public Release v3.0.0)
CXX       ?= g++
CXXFLAGS  := -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Wshadow -Werror -Iinclude -pthread
LTO_FLAGS := $(shell $(CXX) -flto=auto -x c++ -c /dev/null -o /dev/null 2>/dev/null && echo -flto=auto || true)
BUILD_DIR := build

ifeq ($(PORTABLE),1)
  ARCH_FLAGS := -mavx2 -mfma -mpopcnt
else ifeq ($(SCALAR),1)
  ARCH_FLAGS := -DBITSTRATA_FORCE_SCALAR
else
  ARCH_FLAGS := -march=native
endif

HEADERS := $(wildcard include/bitstrata/*.hpp) include/bitstrata/c_api.h

.PHONY: all portable asan tsan scalar shared shared-portable test bench clean

all: $(BUILD_DIR)/test_bitstrata $(BUILD_DIR)/bench_bitstrata

portable:
	$(MAKE) PORTABLE=1 all

scalar:
	$(MAKE) SCALAR=1 all

shared: $(BUILD_DIR)/libbitstrata.so

$(BUILD_DIR)/libbitstrata.so: src/bitstrata_c_api.cpp $(HEADERS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(LTO_FLAGS) -march=native -fPIC -shared src/bitstrata_c_api.cpp -o $@

# GCC 12 lto1 drops #pragma GCC diagnostic ignored inside target("avx512*") intrinsics headers.
shared-portable: src/bitstrata_c_api.cpp $(HEADERS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -fPIC -shared -DBITSTRATA_RUNTIME_DISPATCH src/bitstrata_c_api.cpp -o $(BUILD_DIR)/libbitstrata.so

asan:
	@mkdir -p $(BUILD_DIR)
	$(CXX) -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
		-Wall -Wextra -Wpedantic -Wshadow -Werror -Iinclude -pthread \
		tests/test_bitstrata.cpp src/bitstrata_c_api.cpp -o $(BUILD_DIR)/test_bitstrata_asan
	ASAN_OPTIONS=detect_leaks=1 ./$(BUILD_DIR)/test_bitstrata_asan

tsan:
	@mkdir -p $(BUILD_DIR)
	$(CXX) -std=c++20 -O1 -g -fsanitize=thread -fno-omit-frame-pointer \
		-Wall -Wextra -Wpedantic -Wshadow -Werror -Iinclude -pthread \
		tests/test_bitstrata.cpp src/bitstrata_c_api.cpp -o $(BUILD_DIR)/test_bitstrata_tsan
	./$(BUILD_DIR)/test_bitstrata_tsan

$(BUILD_DIR)/test_bitstrata: tests/test_bitstrata.cpp src/bitstrata_c_api.cpp $(HEADERS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(ARCH_FLAGS) tests/test_bitstrata.cpp src/bitstrata_c_api.cpp -o $@

$(BUILD_DIR)/bench_bitstrata: src/bench_bitstrata.cpp $(HEADERS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(LTO_FLAGS) $(ARCH_FLAGS) src/bench_bitstrata.cpp -o $@

test: $(BUILD_DIR)/test_bitstrata
	./$(BUILD_DIR)/test_bitstrata

bench: $(BUILD_DIR)/bench_bitstrata
	./$(BUILD_DIR)/bench_bitstrata --shootout

clean:
	rm -rf $(BUILD_DIR)
