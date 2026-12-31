CXX ?= clang++
UNAME := $(shell uname)
# ARM compilers take -mcpu=native, x86 compilers take -march=native.
NATIVE := $(if $(filter arm64 aarch64,$(shell uname -m)),-mcpu=native,-march=native)
CXXFLAGS ?= -O3 -std=c++17 -fPIC -Wall -Wextra $(NATIVE)
EXT := $(if $(filter Darwin,$(UNAME)),dylib,so)

all: build/libvecdb.$(EXT)

build/libvecdb.$(EXT): src/vecdb.cpp src/vecdb.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -shared -o $@ src/vecdb.cpp -lpthread

# Same code with the thread and memory checkers switched on (used by `make check`).
build/libvecdb_tsan.$(EXT): src/vecdb.cpp src/vecdb.h
	@mkdir -p build
	$(CXX) -O1 -g -std=c++17 -fPIC -fsanitize=thread -shared -o $@ src/vecdb.cpp -lpthread
build/stress_tsan: tests/stress.cpp src/vecdb.cpp src/vecdb.h
	@mkdir -p build
	$(CXX) -O1 -g -std=c++17 -fsanitize=thread -o $@ tests/stress.cpp src/vecdb.cpp -lpthread
build/stress_asan: tests/stress.cpp src/vecdb.cpp src/vecdb.h
	@mkdir -p build
	$(CXX) -O1 -g -std=c++17 -fsanitize=address,undefined -o $@ tests/stress.cpp src/vecdb.cpp -lpthread

test: all
	.venv/bin/python -m pytest -q tests

check: build/stress_tsan build/stress_asan
	./build/stress_tsan
	./build/stress_asan

clean:
	rm -rf build
.PHONY: all test check clean
