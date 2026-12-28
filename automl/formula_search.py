"""FunSearch evolutionary database with a restricted formula sampler and genetic operators."""
import ast
import datetime as dt
import random
import re
from types import SimpleNamespace

import numpy as np
from funsearch.implementation import code_manipulation as code, config, programs_database

from automl.calendar_formulas import WEEK, calendar_expressions
from automl.equation_math import INPUTS, OFFSETS, assess, inputs, metrics

# Upstream inspects function docstrings with ast.Str, removed in 3.14.
# Limit the compatibility alias to its module. Our functions contain returns
# and string docstrings only.
if not hasattr(ast, "Str"):
    code.ast = SimpleNamespace(**vars(ast), Str=ast.Constant)

# These hypotheses use only pre-draw information. In the strict reset, B forces
# the forecast back into 000-100 after a completed climb from the low range.
RESET = "(1-B)*(X+abs(X-Y)/(1+G))+B*((X-Y+L14)%101)"
SEEDS = {
    "Center": "500", "Previous draw": "X", "Weekly lag": "L14",
    "Strict cycle": RESET,
    "After a high": "(1-R)*X+R*(Y%101)",
    "Five draw window": "(1-F)*X+F*((L7+D)%101)",
    "After a low": "X+P*(100+(Y%799))",
    "Trend and phase": "X+(X-Y)/(1+G)+100*sin((W+M+T)*0.523599)-900*R",
    "Weekday switch": "C",
}
ARGS = ", ".join(INPUTS)
ERRORS = (ValueError, SyntaxError, FloatingPointError, OverflowError, RecursionError)


def propose_child(a, b, rng, mutation):
    left = ast.parse(a, mode="eval")
    def nodes(tree):
        return [n for n in ast.walk(tree) if isinstance(n, ast.expr)
                and not (isinstance(n, ast.Name) and n.id not in INPUTS)]
    spot = rng.choice(nodes(left))
    if rng.random() < mutation:
        label = "Mutation"
        old = ast.unparse(spot)
        new = rng.choice([rng.choice(INPUTS), str(rng.randint(1, 999)),
                          f"({old}){rng.choice(['+', '-', '*'])}{rng.choice(INPUTS)}",
                          f"{rng.choice(['sin', 'cos', 'abs'])}({old})",
                          f"({old})+{rng.randint(-100, 100)}"])
        insert = ast.parse(new, mode="eval").body
    else:
        label = "Crossover"
        insert = rng.choice(nodes(ast.parse(b, mode="eval")))

    class Replace(ast.NodeTransformer):
        def visit(self, node):
            return insert if node is spot else super().visit(node)

    return ast.unparse(Replace().visit(left)), label


def search(frame, seed, pysr, carry, mutation, generations=8, batch=64, llm=None):
    if frame.date.max() >= "2024-01-01":
        raise ValueError("Search must end before the independent replay")
    rng = random.Random(seed)
    np.random.seed(seed)
    cols = inputs(frame, WEEK)
    n_fit = int((frame.date < "2022-01-01").sum())
    y = frame.actual.to_numpy(dtype=int)
    y_fit, y_select = y[:n_fit], y[n_fit:]
    if not n_fit or not len(y_select):
        raise ValueError("Both fit and selection data are required")
    template = code.Program("", [code.Function("formula", ARGS, "  return X")])
    db = programs_database.ProgramsDatabase(
        config.ProgramsDatabaseConfig(num_islands=5, cluster_sampling_temperature_init=1.15),
        template, "formula")
    results, progress, ai = {}, [], []
    rejected = 0
    # The official database clusters and samples functions by per-year fitness.
    # Offset type is stored as a comment, never executed.
    year_cut = int((frame.date < "2023-01-01").sum()) - n_fit

    def evaluate(expr, kind, origin, generation, island=None, parent=None):
        nonlocal rejected
        try:
            if not isinstance(expr, str) or len(expr) > 240:
                raise ValueError
            expr = ast.unparse(ast.parse(expr, mode="eval"))
            key = (expr, kind)
            if key in results:
                return False
            pred, offsets, size = assess(expr, kind, cols, y_fit)
        except ERRORS:
            rejected += 1
            return False
        valid_pred = pred[n_fit:]
        stats = metrics(y_select, valid_pred)
        fitness = stats["hits"] + .5*stats["score"] - .002*(size+len(offsets))
        reward = fitness-parent["fitness"] if parent else None
        record = dict(expr=expr, kind=kind, origin=origin, generation=generation,
                      offsets=offsets, select=stats, fitness=fitness, reward=reward,
                      parent=[parent["expr"], parent["kind"]] if parent else None)
        results[key] = record
        program = code.Function("formula", ARGS, f"  return {expr}  # {kind}")
        db.register_program(program, island, {
            "2022": float(np.sum(valid_pred[:year_cut] == y_select[:year_cut])),
            "2023": float(np.sum(valid_pred[year_cut:] == y_select[year_cut:])),
            "fitness": fitness})
        return True

    for name, expr in {**SEEDS, **calendar_expressions()}.items():
        evaluate(expr, "none", name, 0)
    for expr in pysr:
        evaluate(expr, "none", "PySR", 0)
        evaluate(expr, "global", "PySR", 0)
    for item in carry:
        evaluate(item["expr"], item["kind"], "Previous run", 0)
    # Explore a different calendar rule and coefficients each UTC day.
    day = dt.datetime.strptime(str(seed), "%Y%m%d")
    evaluate(f"({WEEK[day.weekday()]})+{rng.randint(1,999)}*T+{rng.randint(1,99)}*M",
             "weekday", "Daily variant", 0)
    if llm is not None:
        for expr in llm(db.get_prompt().code, seed):
            if evaluate(expr, "none", "Language model", 0):
                ai.append(expr)

    def log(gen, start):
        winner = max(results.values(), key=lambda r: r["fitness"])
        rewards = [r["reward"] for r in list(results.values())[start:] if r["reward"] is not None]
        progress.append(dict(generation=gen, count=len(results)-start, best=winner["select"],
                             expr=winner["expr"], kind=winner["kind"],
                             gains=sum(v > 0 for v in rewards), losses=sum(v < 0 for v in rewards),
                             points=sum(rewards)))

    log(0, 0)
    for gen in range(1, generations+1):
        start = len(results)
        for _ in range(batch*7):
            prompt = db.get_prompt()
            keys = re.findall(r"return (.+?)  # (\w+)", prompt.code)
            parent = results[keys[-1]]
            child, label = propose_child(keys[-1][0], keys[0][0], rng, mutation)
            kind = rng.choice(list(OFFSETS)) if rng.random() < mutation else parent["kind"]
            evaluate(child, kind, label, gen, int(prompt.island_id), parent)
            if len(results)-start >= batch:
                break
        log(gen, start)
        if gen % 4 == 0 and gen < generations:
            db.reset_islands()
    ranked = sorted(results.values(), key=lambda r: -r["fitness"])
    return ranked, progress, ai, rejected
