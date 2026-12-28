"""A bounded expression language for evaluating numerical candidates without eval."""
import ast
import operator
import numpy as np

from automl.equation_data import COLUMNS

INPUTS = COLUMNS + ["B", "P", "F", "C"]
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: np.divide, ast.Mod: np.remainder}
FUNCTIONS = {"sin": np.sin, "cos": np.cos, "abs": np.abs, "exp": np.exp}
OFFSETS = {"none": (None, 0), "global": (None, 1), "weekday": ("W", 7),
           "month": ("M", 12), "session": ("S", 2)}


def calculate(expr, columns, *, replay=False):
    """Only bounded finite arithmetic, predeclared inputs and unary functions."""
    if not isinstance(expr, str) or not 0 < len(expr) <= 240:
        raise ValueError("Invalid length")
    tree = ast.parse(expr, mode="eval")
    size = sum(isinstance(n, ast.expr) for n in ast.walk(tree))
    if size > 39:
        raise ValueError("Too many terms")

    def visit(node):
        if isinstance(node, ast.Name) and node.id in INPUTS:
            return columns[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (int, float) and abs(node.value) <= 1e6:
            return np.float64(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        if isinstance(node, ast.BinOp):
            if type(node.op) in OPS:
                return OPS[type(node.op)](visit(node.left), visit(node.right))
            if (isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant)
                    and node.right.value in (2, 3)):
                return np.power(visit(node.left), int(node.right.value))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in FUNCTIONS and len(node.args) == 1 and not node.keywords):
            return FUNCTIONS[node.func.id](visit(node.args[0]))
        raise ValueError("Outside formula language")

    with np.errstate(all="ignore"):
        raw = np.broadcast_to(visit(tree.body), columns["X"].shape)
    invalid = ~np.isfinite(raw) | (np.abs(raw) > 1e12)
    if np.any(invalid) and not replay:
        raise ValueError("Calculation out of range")
    # Never discard a difficult evaluation row. Use a fixed fallback before offsets.
    if replay:
        raw = np.where(invalid, 500., raw)
    return raw, size


def inputs(df, week):
    cols = {k: df[k].to_numpy(dtype=float) for k in INPUTS if k != "C"}
    cols["C"] = np.choose(cols["W"].astype(int)-1, [calculate(e, cols)[0] for e in week])
    return cols


def group_ids(cols, kind):
    name, n = OFFSETS[kind]
    if name is None:
        return np.zeros(len(cols["X"]), dtype=int)
    return cols[name].astype(int) - int(name != "S")


def fit(base, cols, y_fit, kind):
    """Find the most frequent modular residual per group using only the fit prefix."""
    n = OFFSETS[kind][1]
    if not n:
        return []
    ids = group_ids(cols, kind)[:len(y_fit)]
    diff = (y_fit - base[:len(y_fit)]) % 1000
    counts = np.bincount(ids*1000 + diff, minlength=n*1000)
    return counts.reshape(n, 1000).argmax(axis=1).tolist()


def predict(base, cols, kind, offsets):
    if kind == "none":
        return base
    return (base + np.take(offsets, group_ids(cols, kind))) % 1000


def metrics(y, pred):
    delta = y.astype(float) - pred
    rmse = float(np.sqrt(np.mean(delta**2)))
    hits = int(np.count_nonzero(delta == 0))
    return dict(n=len(y), hits=hits, exact=hits/len(y), mae=float(np.mean(abs(delta))),
                rmse=rmse, score=1-rmse/999)


def assess(expr, kind, cols, y_fit):
    raw, size = calculate(expr, cols)
    base = np.rint(raw).astype(np.int64) % 1000
    offsets = fit(base, cols, y_fit, kind)
    return predict(base, cols, kind, offsets), offsets, size


def replay_formula(item, cols, y_fit):
    raw, _ = calculate(item["expr"], cols, replay=True)
    base = np.rint(raw).astype(np.int64) % 1000
    offsets = item["offsets"] if y_fit is None else fit(base, cols, y_fit, item["kind"])
    return predict(base, cols, item["kind"], offsets), offsets


def passed(stats):
    return stats["exact"] >= .8 and stats["score"] >= .8
