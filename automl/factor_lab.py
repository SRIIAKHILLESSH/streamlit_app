"""AutoML 6. Test 100 pre-draw rules and a fixed combination against fair draws."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import binomtest

from automl.equation_data import ROOT, history
from automl.factor_rules import GROUPS, History, rules

FOLDER = ROOT / "artifacts/automl6"
TILTS = np.array([.5, .8, .95, 1/.95, 1.25, 2.])
COUNT = 100
FIRST = "2011-01-01"
SPLIT = "2024-01-01"
ALPHA = .05
RIDGE = 25.


def summarize(sizes, hit):
    """A predictable target set of size k has null probability k/1000.

    Overlapping windows change future k. The whole-path likelihood ratio for
    a fixed odds multiplier is a nonnegative martingale under fair independent
    draws. Mix the six ratios once, then invert for a conservative p-value.
    """
    on = sizes >= 0
    p = np.where(on, sizes / 1000., 0.)
    if np.any((hit & (p == 0)) | (~hit & (p == 1))):
        raise ValueError("Impossible outcome for a target set")
    totals = hit.sum(axis=0)
    expected = p.sum(axis=0)
    log_lr = [totals*np.log(r) - np.log1p(p*(r-1)).sum(axis=0) for r in TILTS]
    log_e = logsumexp(log_lr, axis=0)-np.log(len(TILTS))
    raw = np.exp(-np.maximum(log_e,0))
    order = np.argsort(raw)
    adjusted = np.empty_like(raw)
    adjusted[order] = np.minimum(1,np.maximum.accumulate(raw[order]*np.arange(len(raw),0,-1)))
    variance = (p*(1-p)).sum(axis=0)
    return pd.DataFrame(dict(draws=on.sum(axis=0), hits=totals, expected=expected,
                             excess=totals-expected, variation=variance, p=raw, holm=adjusted))


def fit_weights(exploration):
    # A single ridge-regularized Newton step for each rule's log odds at zero.
    # Dampen overlap by dividing by sqrt(number of hypotheses).
    return (exploration.excess/(exploration.variation+RIDGE)).to_numpy()/np.sqrt(COUNT)


def evaluate(hist, indices, weights=None, batch=256):
    """Generate all 1,000 predictions before using each label for scoring."""
    sizes = np.empty((len(indices),COUNT), dtype=np.int16)
    hits = np.zeros_like(sizes,dtype=bool)
    metadata = []
    scores = []
    rng = np.random.default_rng(20240101)
    for start in range(0,len(indices),batch):
        ix = indices[start:start+batch]
        w = hist.windows(ix)
        block = slice(start,start+len(ix))
        y = hist.numbers[ix]
        score = np.zeros((len(ix),1000)) if weights is not None else None
        details = []
        for j,(name,desc,mask,active) in enumerate(rules(w)):
            if mask.shape != (len(ix),1000) or mask.dtype != bool:
                raise ValueError(f"Unexpected membership array for {name}")
            details.append(dict(id=j+1, group=GROUPS[j//10], name=name, definition=desc))
            k = mask.sum(axis=1)
            observed = mask[np.arange(len(ix)),y]
            if active is not None:
                k = np.where(active,k,-1)
                observed &= active
            sizes[block,j] = k
            hits[block,j] = observed
            if score is not None:
                if active is None:
                    score += weights[j]*mask
                else:
                    score += weights[j]*(mask & active[:,None])
        if len(details) != COUNT or (metadata and metadata != details):
            raise ValueError("Factor definitions changed within replay")
        metadata = details
        if score is not None:
            # Use independently seeded permutations to break ties without looking at y.
            shuffle = rng.permuted(np.broadcast_to(np.arange(1000),score.shape),axis=1)
            values = np.take_along_axis(score,shuffle,axis=1)
            idx = np.argpartition(-values,99,axis=1)[:,:100]
            top = np.take_along_axis(shuffle,idx,axis=1)
            covered = np.any(top == y[:,None],axis=1)
            loss = logsumexp(score,axis=1) - score[np.arange(len(ix)),y]
            scores.append(pd.DataFrame(dict(hit=covered,loss=loss)))
    stats = summarize(sizes,hits)
    if np.any(stats.draws == 0):
        raise ValueError("A trigger had no observations in this period")
    return pd.DataFrame(metadata),stats,pd.concat(scores,ignore_index=True) if scores else None


def summary(scores):
    n = len(scores)
    k = int(scores.hit.sum())
    return dict(n=n,hits=k,rate=k/n,expected=n/10,
                p=float(binomtest(k,n,.1,alternative="greater").pvalue),
                log_loss=float(scores.loss.mean()),uniform=float(np.log(1000)))


def experiment(rows):
    if rows.date.max() > "2025-12-31" or rows.date.min() < "2010-01-01":
        raise ValueError("Factor experiment is restricted to 2010–2025")
    train = np.flatnonzero((rows.date >= FIRST) & (rows.date < SPLIT))
    replay = np.flatnonzero(rows.date >= SPLIT)
    # The fit sees no records after December 2023, even for its feature inputs.
    meta,dev,_ = evaluate(History(rows.iloc[:replay[0]]),train)
    weights = fit_weights(dev)
    labels,test,scores = evaluate(History(rows),replay,weights)
    if not labels.equals(meta) or meta.name.nunique() != COUNT:
        raise ValueError("Expected 100 distinct matching definitions")
    table = pd.concat([meta,dev.add_prefix("fit_"),test.add_prefix("replay_")],axis=1)
    table["weight"] = weights
    table["same_direction"] = dev.excess*test.excess > 0
    table["supported"] = table.same_direction & (test.holm < ALPHA)
    result = dict(warmup=int(train[0]), fit=len(train), replay=len(replay),
                  first=rows.date.iloc[0], through=rows.date.iloc[-1], count=len(meta),
                  supported=int(table.supported.sum()), model=summary(scores))
    return table,result


def inspect_draw(rows, index, number):
    """For the website only. Discard the outcome and all later rows before inspection."""
    if not 0 <= number <= 999:
        raise ValueError("Use a number from 000 to 999")
    before = rows.iloc[:index+1].copy()
    before.iloc[-1,before.columns.get_loc("actual")] = -1
    w = History(before).windows([index])
    result = []
    for j,(name,desc,mask,active) in enumerate(rules(w)):
        applies = active is None or bool(active[0])
        status = ("Yes" if mask[0,number] else "No") if applies else "Inactive"
        result.append(dict(id=j+1,name=name,group=GROUPS[j//10],definition=desc,
                           matches=status,eligible=int(mask[0].sum()) if applies else None))
    _,prev = w.positions(7)
    last = before.iloc[:-1].loc[lambda t: t.actual==number]
    previous = None if last.empty else [last.iloc[-1].date, int(last.iloc[-1].S)]
    return pd.DataFrame(result),prev.tolist(),previous


def build(output=FOLDER):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    table,result = experiment(history(year=2025))
    table.to_csv(output/"factors.csv",index=False,float_format="%.10g",lineterminator="\n")
    (output/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    build()
