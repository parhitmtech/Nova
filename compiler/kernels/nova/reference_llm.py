"""PyTorch decoding SmolLM2-135M on the same GPU: the reference for NovaLM's Nova kernels (L7).

    python reference_llm.py [--model HuggingFaceTB/SmolLM2-135M or a local directory] [--tokens 64]

The same prompt and greedy decoding as `novalm gpu-check`, in f32 and in bf16, four ways:

  transformers, eager     Hugging Face's model.generate as most people run it: eager PyTorch, a dynamic KV cache.
  PyTorch step, eager     one decoding step written out in PyTorch as gpt-fast writes it, on the same weights: a
                          static KV cache written in place, RoPE tables indexed by the position, attention over the
                          cache with later positions masked, and the next token chosen on the GPU.
  ... one CUDA graph      that step captured once as a CUDA graph and replayed each token, as NovaLM does.
  ... torch.compile       the step compiled by TorchInductor (its own Triton kernels), then captured as a CUDA graph:
                          the strongest single-sequence PyTorch path.

transformers' own compiled path (a static cache and torch.compile with mode="reduce-overhead") fails on torch 2.6 with
transformers 4.57: its cache update counts as a mutated input, so CUDA graphs are skipped, and generate keeps an output
a later replay overwrites. Writing the step out avoids both, and is what fast PyTorch decoders do.

Rates are per decoding step. For transformers, from the difference of generating N tokens and 1, so prefill is not
counted; for the step, from N steps after the prompt. NovaLM feeds its prompt one step at a time, each costing a
decoding step, so its rate is per step too. Each configuration's tokens are compared with transformers' in the same
precision (f32 should also be gpu-check's text).
"""
import argparse
import math
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = "The lighthouse keeper climbed the stairs every evening, and"


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def best_time(fn, device, reps=3):
    best, out = float("inf"), None
    for _ in range(reps):
        sync(device)
        t = time.perf_counter()
        out = fn()
        sync(device)
        best = min(best, time.perf_counter() - t)
    return best, out


class Step(torch.nn.Module):
    """One decoding step of a Llama model in plain PyTorch, on a Hugging Face model's weights. Its state is on the
    device (the token, the position, the caches, the tokens chosen so far), so a step needs nothing from the host and
    can be captured as a CUDA graph."""

    def __init__(self, hf, max_len):
        super().__init__()
        c = hf.config
        self.hf = hf
        self.L, self.H, self.KV = c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads
        self.D = getattr(c, "head_dim", None) or c.hidden_size // self.H
        self.eps = c.rms_norm_eps
        w = next(hf.parameters())
        dev, dt = w.device, w.dtype
        # RoPE's frequencies from the model's own rotary embedding (transformers 5 moved rope_theta in the config)
        inv = hf.model.rotary_emb.inv_freq.to(device=dev, dtype=torch.float32)
        ang = torch.arange(max_len, device=dev, dtype=torch.float32)[:, None] * inv[None, :]
        ang = torch.cat([ang, ang], -1)  # as transformers' Llama: rotate_half on the two halves
        self.register_buffer("cos", ang.cos().to(dt))
        self.register_buffer("sin", ang.sin().to(dt))
        self.register_buffer("kc", torch.zeros(self.L, self.KV, max_len, self.D, device=dev, dtype=dt))
        self.register_buffer("vc", torch.zeros(self.L, self.KV, max_len, self.D, device=dev, dtype=dt))
        self.register_buffer("token", torch.zeros(1, dtype=torch.long, device=dev))
        self.register_buffer("pos", torch.zeros(1, dtype=torch.long, device=dev))
        self.register_buffer("out", torch.zeros(max_len, dtype=torch.long, device=dev))
        self.register_buffer("ar", torch.arange(max_len, device=dev))

    def rms(self, x, weight):  # as transformers' LlamaRMSNorm: in f32, then back
        x32 = x.float()
        return weight * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)

    @staticmethod
    def rotate(x, cos, sin):
        half = x.shape[-1] // 2
        return x * cos + torch.cat([-x[..., half:], x[..., :half]], -1) * sin

    def reset(self):
        self.kc.zero_()
        self.vc.zero_()
        self.pos.zero_()

    def forward(self):
        m = self.hf.model
        x = F.embedding(self.token, m.embed_tokens.weight)  # (1, hidden)
        cos, sin = self.cos[self.pos], self.sin[self.pos]  # (1, D)
        live = self.ar <= self.pos  # the positions up to this one
        for l, layer in enumerate(m.layers):
            a = layer.self_attn
            h = self.rms(x, layer.input_layernorm.weight)
            q = self.rotate(a.q_proj(h).view(self.H, self.D), cos, sin)
            k = self.rotate(a.k_proj(h).view(self.KV, self.D), cos, sin)
            v = a.v_proj(h).view(self.KV, self.D)
            self.kc[l].index_copy_(1, self.pos, k[:, None, :])
            self.vc[l].index_copy_(1, self.pos, v[:, None, :])
            keys = self.kc[l].repeat_interleave(self.H // self.KV, 0)  # (H, max_len, D)
            values = self.vc[l].repeat_interleave(self.H // self.KV, 0)
            s = (keys @ q[:, :, None]).squeeze(-1) / math.sqrt(self.D)  # (H, max_len)
            p = s.masked_fill(~live, float("-inf")).softmax(-1)
            x = x + a.o_proj((p[:, None, :] @ values).reshape(1, self.H * self.D))
            mlp = layer.mlp
            h = self.rms(x, layer.post_attention_layernorm.weight)
            x = x + mlp.down_proj(F.silu(mlp.gate_proj(h)) * mlp.up_proj(h))
        logits = self.hf.lm_head(self.rms(x, m.norm.weight))
        self.token.copy_(logits.argmax(-1))
        self.out.index_copy_(0, self.pos, self.token)
        self.pos.add_(1)


def run_step(step, run, prompt, n, device):
    """The prompt fed one step at a time, then n - 1 generated steps; returns (seconds for those, the tokens)"""
    step.reset()
    for t in prompt:
        step.token.fill_(t)
        run()
    sync(device)
    t0 = time.perf_counter()
    for _ in range(n - 1):
        run()
    sync(device)
    return time.perf_counter() - t0, step.out[len(prompt) - 1:len(prompt) - 1 + n].tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--device", default="cuda", help="cuda; cpu only to try the script where there is no GPU")
    a = p.parse_args()
    n = a.tokens
    import transformers
    transformers.utils.logging.disable_progress_bar()
    where = torch.cuda.get_device_name() if a.device == "cuda" else a.device
    print("torch %s, transformers %s, %s" % (torch.__version__, transformers.__version__, where))
    tok = AutoTokenizer.from_pretrained(a.model)
    enc = tok(PROMPT, return_tensors="pt").to(a.device)
    ids = enc.input_ids
    prompt = ids[0].tolist()
    for dtype, dname in ((torch.float32, "f32"), (torch.bfloat16, "bf16")):
        # loaded, then converted: the same on every transformers version (torch_dtype became dtype)
        model = AutoModelForCausalLM.from_pretrained(a.model).to(device=a.device, dtype=dtype).eval()
        reference = None
        name = "%s, transformers, eager" % dname
        try:
            kw = dict(do_sample=False, pad_token_id=tok.eos_token_id, attention_mask=enc.attention_mask)
            gen = lambda k: model.generate(ids, max_new_tokens=k, min_new_tokens=k, **kw)
            with torch.no_grad():
                gen(n), gen(1)  # warm-up
                t1, _ = best_time(lambda: gen(1), a.device)
                tn, out = best_time(lambda: gen(n), a.device)
            reference = out[0, ids.shape[1]:].tolist()
            each = (tn - t1) / (n - 1)
            print("%s: %.1f tokens/s decoding (%.2f ms a step)" % (name, 1 / each, each * 1e3))
            print("  generated: %r" % tok.decode(reference))
        except Exception as e:  # report and go on: one configuration failing should not hide the others
            print("%s: failed: %s" % (name, ("%s: %s" % (type(e).__name__, e)).splitlines()[0][:300]))

        step = Step(model, len(prompt) + n)
        ways = [("PyTorch step, eager", lambda: step)]
        if a.device == "cuda":
            ways += [("PyTorch step, one CUDA graph", lambda: step),
                     ("PyTorch step, torch.compile, one CUDA graph", lambda: torch.compile(step))]
        for way, make in ways:
            name = "%s, %s" % (dname, way)
            try:
                with torch.no_grad():
                    fn = make()
                    if "CUDA graph" in way:
                        # warmed up (and compiled) on a side stream, then captured once; the capture does not run
                        side = torch.cuda.Stream()
                        side.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(side):
                            step.reset()
                            for _ in range(3):
                                fn()
                        torch.cuda.current_stream().wait_stream(side)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            fn()
                        run = graph.replay
                    else:
                        run = fn
                    run_step(step, run, prompt, n, a.device)  # warm-up
                    secs = min(run_step(step, run, prompt, n, a.device)[0] for _ in range(3))
                    _, tokens = run_step(step, run, prompt, n, a.device)
                same = "" if reference is None else (", the same tokens as transformers" if tokens == reference else
                                                     ", DIFFERENT tokens from transformers")
                each = secs / (n - 1)
                print("%s: %.1f tokens/s decoding (%.2f ms a step)%s" % (name, 1 / each, each * 1e3, same))
                if tokens != reference:
                    print("  generated: %r" % tok.decode(tokens))
            except Exception as e:
                print("%s: failed: %s" % (name, ("%s: %s" % (type(e).__name__, e)).splitlines()[0][:300]))
        del step, model
        if a.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
