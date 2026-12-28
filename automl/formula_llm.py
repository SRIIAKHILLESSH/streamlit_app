"""CPU-only Qwen suggestions for the FunSearch development prompt.

Install automl/llm-requirements.txt in the training environment. Set
FORMULA_GGUF to a local Qwen2.5-Coder-0.5B-Instruct GGUF for a fully offline
run. Otherwise only the public model download uses the network. All decoding
is in-process. The search still validates every expression with equation_math.
"""
from contextlib import closing
import os

REPO = "Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF"
REVISION = "ebb2015119c907b064c512bf053e945850b5875f"

# Force three bounded expressions with distinct starting structures. The
# model chooses the operands, operators and coefficients. Denominators are
# nonzero literals. No statements, attribute access or arbitrary calls.
GRAMMAR = r'''
root ::= lag sign term sign term "\n" "(" lag sign lag ")" scale sign term "\n" func "(" lag sign feature ")" scale sign term "\n"
term ::= lag | feature scale | "(" lag sign feature ")" scale | func "(" lag sign feature ")" scale
lag ::= "X" | "Y" | "Z" | "L7" | "L14"
feature ::= "D" | "M" | "W" | "T" | "S" | "R" | "H" | "G"
sign ::= " + " | " - "
func ::= "sin" | "cos" | "abs"
scale ::= (" * " | " / " | " % ") [1-9] [0-9]?
'''


def _weights():
    path = os.environ.get("FORMULA_GGUF")
    if path:
        return path
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf",
                           revision=REVISION, token=False)


def propose(prompt: str, seed: int) -> list[str]:
    """Return candidate expression strings only. Never execute generated code."""
    from llama_cpp import Llama, LlamaGrammar

    examples = prompt.encode("utf-8")[-1152:].decode("utf-8", errors="ignore")
    request = (
        "<|im_start|>system\nYou are a Python formula designer.<|im_end|>\n"
        "<|im_start|>user\nImprove these candidate formulas for a 0 to 999 time series. "
        "X Y Z L7 L14 are prior values at lags 1 2 3 7 14. D M W T are calendar "
        "day, month, weekday, year index. S is session, R is a prior high, H is "
        "holiday and G is the current rising run length. Round the result modulo 1000.\n"
        f"{examples}\nWrite three different arithmetic expressions, one per line. "
        "No comments or return statements.<|im_end|>\n<|im_start|>assistant\n"
    )
    threads = min(4, os.cpu_count() or 1)
    with closing(Llama(model_path=_weights(), n_ctx=2048, n_threads=threads,
                       n_threads_batch=threads, n_gpu_layers=0, verbose=False)) as model:
        answer = model.create_completion(
            prompt=request, grammar=LlamaGrammar.from_string(GRAMMAR, verbose=False),
            seed=int(seed), max_tokens=192, temperature=1.05, top_p=.98,
            repeat_penalty=1.08, stream=False,
        )
    lines = answer["choices"][0]["text"].strip().splitlines()
    if len(lines) != 3:
        raise RuntimeError("Incomplete formula generation")
    return lines
