#ifndef NOVA_LM_H
#define NOVA_LM_H
// The lm_* built-ins (lm.cc): NovaLM language models as int handles. Each stops the program with R0014 on failure.

#include <string>

int lm_open(const std::string& path, int line);
std::string lm_generate(int lm, const std::string& prompt, int max_tokens, int line);
int lm_embed(int lm, const std::string& text, int line);  // a 1 x hidden tensor
int lm_tokens(int lm, const std::string& text, int line);
int lm_budget_tokens(int lm, double bytes, int line);
void lm_free(int lm, int line);
void lm_write_tiny(const std::string& path, int seed, int line);

#endif
