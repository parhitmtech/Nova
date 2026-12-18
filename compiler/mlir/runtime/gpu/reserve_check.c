// The state allocated once against grown a qubit at a time (docs/MEMORY_BUDGETS.md, Q1). Growing copies the state into
// one twice its size, so for a moment both are in memory: 1.5 times the final state. A compiled program whose qubits
// the compiler counted calls nova_q_reserve first, and the state is allocated once.
//
//   ./reserve_check_gpu 32          grown: 32 GiB and 64 GiB at once, 96 GiB, more than an 80 GB A100 has
//   ./reserve_check_gpu 32 reserve  allocated once: 64 GiB
//
// It prints the time, and the state's probabilities on the last qubit (after h: a half each), or the runtime's error.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void nova_q_reserve(int32_t n);
int32_t nova_q_alloc(void);
void nova_q_h(int32_t q);
void nova_q_probs(int32_t n, int32_t q0, int32_t q1, int32_t q2, int32_t q3, int32_t q4, int32_t q5, int32_t q6,
                  int32_t q7, int32_t q8, int32_t q9, int32_t q10, int32_t q11);

int main(int argc, char** argv)
{
    int32_t n = argc > 1 ? atoi(argv[1]) : 20;
    int reserve = argc > 2 && strcmp(argv[2], "reserve") == 0;
    printf("%d qubits, %s:\n", n, reserve ? "reserved, then allocated" : "grown a qubit at a time");
    fflush(stdout);
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    if (reserve) nova_q_reserve(n);
    int32_t last = 0;
    for (int32_t i = 0; i < n; i++) last = nova_q_alloc();
    nova_q_h(last);
    clock_gettime(CLOCK_MONOTONIC, &end);
    nova_q_probs(1, last, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    printf("  %.2f s\n", (double)(end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9);
    return 0;
}
