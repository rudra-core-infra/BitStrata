CXX       ?= g++
CXXFLAGS  := -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Wshadow -Iinclude -pthread
BUILD_DIR := build

ifeq ($(PORTABLE),1)
  ARCH_FLAGS := -mavx2 -mfma -mpopcnt
else ifeq ($(SCALAR),1)
  ARCH_FLAGS :=
else
  ARCH_FLAGS := -march=native
endif

HEADERS := $(wildcard include/bitstrata/*.hpp)

.PHONY: all portable asan scalar test bench clean

all: $(BUILD_DIR)/test_bitstrata $(BUILD_DIR)/bench_bitstrata

portable:
	$(MAKE) PORTABLE=1 all

scalar:
	$(MAKE) SCALAR=1 all

asan:
	@mkdir -p $(BUILD_DIR)
	$(CXX) -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
		-Wall -Wextra -Wpedantic -Wshadow -Iinclude -pthread \
		tests/test_bitstrata.cpp -o $(BUILD_DIR)/test_bitstrata_asan
	./$(BUILD_DIR)/test_bitstrata_asan

$(BUILD_DIR)/test_bitstrata: tests/test_bitstrata.cpp $(HEADERS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(ARCH_FLAGS) tests/test_bitstrata.cpp -o $@

$(BUILD_DIR)/bench_bitstrata: src/bench_bitstrata.cpp $(HEADERS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(ARCH_FLAGS) src/bench_bitstrata.cpp -o $@

test: $(BUILD_DIR)/test_bitstrata
	./$(BUILD_DIR)/test_bitstrata

bench: $(BUILD_DIR)/bench_bitstrata
	./$(BUILD_DIR)/bench_bitstrata --shootout

clean:
	rm -rf $(BUILD_DIR)
