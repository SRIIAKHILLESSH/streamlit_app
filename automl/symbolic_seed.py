"""Generate PySR candidates from a training-only CSV for later independent scoring.

Run with Python 3.12 and symbolic-requirements.txt in a separate environment.
JuliaCall uses the available Julia 1.11 installation or provisions its own.
No history, evaluation data, or application artifacts are loaded implicitly.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path

FEATURES = "X Y Z L7 L14 D M W T S R H G".split()
# Use neutral symbols in Julia/SymPy to avoid e.g. SymPy's built-in S.
SYMBOLS = {f"feat{i}": name for i, name in enumerate(FEATURES)}


def translate(equation: str) -> str:
    """Allow only the search grammar and map Julia feature aliases to CSV names."""
    if len(equation) > 1024:
        raise ValueError("Oversized expression")
    tree = ast.parse(equation.replace("^", "**"), mode="eval")

    def check(node):
        if isinstance(node, ast.Name) and node.id in SYMBOLS:
            node.id = SYMBOLS[node.id]
        elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not math.isfinite(node.value):
                raise ValueError("Nonfinite constant")
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            check(node.operand)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            check(node.left)
            check(node.right)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in {"sin", "cos", "abs"} and len(node.args) == 1 and not node.keywords):
            check(node.args[0])
        else:
            raise ValueError("Unknown symbol or operator")

    check(tree.body)
    return ast.unparse(tree)


def discover(path: Path, seed: int) -> dict:
    # Keep the search serial and bound package compilation separately.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "JULIA_NUM_THREADS", "PYTHON_JULIACALL_THREADS"):
        os.environ[key] = "1"
    os.environ["JULIA_NUM_PRECOMPILE_TASKS"] = "2"

    raw = path.read_bytes()
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    if next(reader, None) != FEATURES + ["actual"]:
        raise ValueError("Unexpected training columns")
    rows = [[int(n) for n in row] for row in reader]
    if not rows or any(len(row) != len(FEATURES) + 1 or not 0 <= row[-1] < 1000 for row in rows):
        raise ValueError("Missing or invalid training values")

    import numpy as np
    import pysr
    from juliacall import Main as jl

    data = np.asarray(rows, dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite features")
    # The circular objective approximates distance on a 1,000-value ring. Neither
    # loss measures held-out success. The external scorer rounds and reduces mod 1000.
    objectives = {
        "squared": None,
        "circular": "loss(p, y) = isfinite(p) ? abs2(sin((p-y)*0.0031415927f0)) : one(y)",
    }
    options = dict(
        niterations=12, populations=6, population_size=30, ncycles_per_iteration=80,
        maxsize=17, binary_operators=["+", "-", "*", "/"], unary_operators=["sin", "cos", "abs"],
        parallelism="serial", deterministic=True, precision=32, batching=True, batch_size=256,
        timeout_in_seconds=120, temp_equation_file=True, progress=False, verbosity=0,
    )
    equations = []
    runs = []
    for i, (name, loss) in enumerate(objectives.items()):
        print(f"Searching {name} loss using {len(rows)} training examples", flush=True)
        model = pysr.PySRRegressor(**options, random_state=seed+i, elementwise_loss=loss)
        model.fit(data[:, :-1], data[:, -1], variable_names=list(SYMBOLS))
        found = []
        for raw_equation in model.equations_["equation"]:
            expression = translate(str(raw_equation))
            found.append(expression)
            if expression not in equations:
                equations.append(expression)
        runs.append({"loss": name, "seed": seed+i, "equations": found})
        print(f"{name} search returned {len(found)} expressions", flush=True)
    if not equations:
        raise RuntimeError("No PySR equations were found")
    return {
        "equations": equations, "seed": seed, "pysr_version": pysr.__version__,
        "julia_version": str(jl.seval("string(VERSION)")), "training_rows": len(rows),
        "training_sha256": hashlib.sha256(raw).hexdigest(), "search": options, "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    result = discover(args.input, args.seed)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(result['equations'])} distinct PySR expressions to {args.output}")


if __name__ == "__main__":
    main()
