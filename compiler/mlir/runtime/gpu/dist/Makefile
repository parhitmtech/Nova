# Collectives across GPUs (docs/DISTRIBUTED.md, P1 and P5)
#   make check         the schedules on the CPU (any machine with a C compiler; CI runs it)
#   make               ./dist_bench, one node's GPUs against NCCL (needs nvcc: build it on SOL)
#   make nodes_bench   several nodes against NCCL (needs nvcc, and MPI's mpicxx)
CC     ?= cc
NVCC   ?= nvcc
MPICXX ?= mpicxx
ARCH   ?= sm_80
CHECK   = $(CC) -std=c11 -O2 -Wall -Wextra -Werror

.PHONY: all check clean

all: dist_bench

ring_check: ring.c ring_check.c ring.h
	$(CHECK) ring.c ring_check.c -o $@

rail_check: rail.c ring.c rail_check.c rail.h ring.h
	$(CHECK) rail.c ring.c rail_check.c -o $@

dist_bench: dist_bench.cu dist.cu dist.h ring.c ring.h
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) dist_bench.cu dist.cu ring.c -o $@ -ldl

nodes_bench: nodes_bench.cc nodes.cc nodes.h dist.cu dist.h rail.c rail.h ring.c ring.h
	$(NVCC) -ccbin $(MPICXX) -O3 -std=c++17 -arch=$(ARCH) nodes_bench.cc nodes.cc dist.cu rail.c ring.c -o $@ -ldl -lpthread

check: ring_check rail_check
	./ring_check
	./rail_check

clean:
	rm -f ring_check rail_check dist_bench nodes_bench
