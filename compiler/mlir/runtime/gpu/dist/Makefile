## collectives across a node's GPUs (docs/DISTRIBUTED.md, P1)
##  make check      the ring's schedule on the CPU (any machine with a C compiler; CI runs it)
##   make           ./dist_bench, the ring against NCCL on the GPUs (needs nvcc: build it on SOL)
CC   ?= cc 

NVCC  ?= nvcc
ARCH  ?= sm_80

.PHONY: all check clean

all: dist_bench

ring_check: ring.c ring_check.c ring.h
		$(CC) -std=c11 -O2 -Wall -Wextra -Werror ring.c ring_check.c -o $@

dist_bench: dist_bench.cu dist.cu dist.h ring.c ring.h
		 $(NVCC) -O3 -std=c++17 -arch=$(ARCH) dist_bench.cu dist.cu ring.c -o $@ -ldl

check: ring_check
		 ./ring_check

clean:
		 rm -f ring_check dist_bench
