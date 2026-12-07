CXX      := g++
MPICXX   := mpicxx
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra

BUILD_DIR := build

SEQ_BINS := $(BUILD_DIR)/triangle_seq $(BUILD_DIR)/floyd_warshall_seq $(BUILD_DIR)/sssp_seq $(BUILD_DIR)/cc_seq
MPI_BINS := $(BUILD_DIR)/triangle_mpi $(BUILD_DIR)/floyd_warshall_mpi $(BUILD_DIR)/cc_mpi

.PHONY: all seq mpi clean test

all: seq mpi

seq: $(SEQ_BINS)

mpi: $(MPI_BINS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/triangle_seq: src/seq/triangle_seq.cpp src/common/graph_io.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(BUILD_DIR)/floyd_warshall_seq: src/seq/floyd_warshall_seq.cpp src/common/graph_io.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(BUILD_DIR)/sssp_seq: src/seq/sssp_seq.cpp src/common/graph_io.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(BUILD_DIR)/cc_seq: src/seq/cc_seq.cpp src/common/graph_io.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(BUILD_DIR)/triangle_mpi: src/mpi/triangle_mpi.cpp src/common/graph_io.hpp | $(BUILD_DIR)
	$(MPICXX) $(CXXFLAGS) -o $@ $<

$(BUILD_DIR)/floyd_warshall_mpi: src/mpi/floyd_warshall_mpi.cpp src/common/graph_io.hpp | $(BUILD_DIR)
	$(MPICXX) $(CXXFLAGS) -o $@ $<

$(BUILD_DIR)/cc_mpi: src/mpi/cc_mpi.cpp src/common/graph_io.hpp | $(BUILD_DIR)
	$(MPICXX) $(CXXFLAGS) -o $@ $<

test: all
	pytest -v tests/

clean:
	rm -rf $(BUILD_DIR)
