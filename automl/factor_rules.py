"""Binary hypotheses about the next Daily 3 result. One column per possible value."""
import numpy as np
import pandas as pd

from automl.factor_relations import relation_rules

N = np.arange(1000)
DIGITS = np.stack([N // 100, N // 10 % 10, N % 10], axis=1)
A, B, C = DIGITS.T
TOTAL = A+B+C
REVERSE = 100*C+10*B+A
BOX = np.unique(np.sort(DIGITS, axis=1), axis=0, return_inverse=True)[1].reshape(-1)
PLACES = ("Hundreds", "Tens", "Ones")
GROUPS = ("Exact numbers", "Related numbers", "Rare digits", "Frequent digits",
          "Digit pairs", "Underrepresented groups", "Calendar and session",
          "Digit carryover", "Movement and reset", "Digit patterns")


class History:
    """At evening, allow for today's midday plus 365 complete prior days."""
    def __init__(self, frame):
        dates = pd.DatetimeIndex(frame.date)
        self.days = dates.to_numpy(dtype="datetime64[D]").astype("int32")
        self.dom = dates.day.to_numpy()
        self.sessions = frame.S.to_numpy()
        self.numbers = frame.actual.to_numpy(dtype=int)
        self.keys = self.days*2 + self.sessions
        if not np.all(np.diff(self.keys) > 0):
            raise ValueError("Expected chronological, unique draw slots")

    def windows(self, idx):
        return Windows(self, np.asarray(idx))


class Windows:
    def __init__(self, hist, idx):
        if np.any(idx < 14):
            raise ValueError("Need at least 14 prior draws")
        self.n = len(idx)
        prev = idx[:,None] - np.arange(1,732)
        past = np.maximum(prev,0)
        self.days = hist.days[idx]
        self.dom = hist.dom[idx]
        self.past = hist.numbers[past]
        self.age = self.days[:,None] - hist.days[past]
        self.valid = (prev >= 0) & (self.age > 0)
        self.same = hist.sessions[idx,None] == hist.sessions[past]
        self.same_dom = self.dom[:,None] == hist.dom[past]
        self.cache = {}

    def positions(self, days, scope="both"):
        key = (days,scope)
        if key not in self.cache:
            mask = self.valid & (self.age <= days)
            if scope == "same":
                mask &= self.same
            elif scope == "other":
                mask &= ~self.same
            elif scope == "weekly":
                mask &= self.same & (self.age % 7 == 0)
            elif scope == "monthly":
                mask &= self.same_dom
            elif scope == "rolling":
                mask = np.broadcast_to(np.arange(self.past.shape[1]) < days, self.past.shape)
            elif scope != "both":
                raise ValueError(scope)
            i,j = np.nonzero(mask)
            self.cache[key] = i, self.past[i,j]
        return self.cache[key]

    def counts(self, mapping, days, scope="both"):
        i,x = self.positions(days, scope)
        k = int(mapping.max())+1
        return np.bincount(i*k + mapping[x], minlength=self.n*k).reshape(self.n,k)

    def extreme(self, mapping, days, scope="both", high=False):
        counts = self.counts(mapping, days, scope)
        edge = (np.max if high else np.min)(counts, axis=1, keepdims=True)
        return (counts == edge)[:,mapping]


def history_rules(w):
    # 01–10. Days always means complete calendar dates before the target date.
    seven = w.counts(N,7)
    yield "Absent for 7 days", "The exact number did not appear in either draw on the previous seven calendar dates.", seven == 0
    yield "Absent for 7 days at this draw time", "No appearance at the same draw time over the previous seven dates.", w.counts(N,7,"same") == 0
    yield "Absent for 14 draws", "Missing from the last 14 recorded results, including today's midday draw if known.", w.counts(N,14,"rolling") == 0
    yield "Absent at the other draw time", "Missing from the opposite draw time over seven days.", w.counts(N,7,"other") == 0
    yield "At least twice in 30 days", "Appeared at least twice in 30 days.", w.counts(N,30) >= 2
    yield "Last seen 8–30 days ago", "Appeared in 30 days but never in the most recent seven dates.", (seven == 0) & (w.counts(N,30)>0)
    yield "Absent for 90 days", "No appearances in either session in 90 days.", w.counts(N,90) == 0
    annual = w.counts(N,365)
    yield "Absent for 365 days", "No appearances in either session in 365 days.", annual == 0
    yield "Only once in 365 days", "Appeared exactly once in 365 days.", annual == 1
    yield "Frequent over 365 days", "Appeared three or more times in 365 days.", annual >= 3

    # 11–20. Neighbors are clipped at the boundaries, without wraparound.
    yield "New digit combination", "No ordering of the same three digits appeared in seven days.", w.counts(BOX,7)[:,BOX] == 0
    yield "Repeated digit combination", "The same three digits in any order appeared at least twice in 30 days.", w.counts(BOX,30)[:,BOX] >= 2
    yield "Reversed recent number", "Reversing all three digits produces a number drawn in seven days.", seven[:,REVERSE] > 0
    yield "Complement of a recent number", "Subtracting the candidate from 999 produces a number drawn in seven days.", seven[:,999-N] > 0
    for gap in (1,10,100):
        nearby = np.zeros_like(seven, dtype=bool)
        nearby[:,gap:] |= seven[:,:-gap] > 0
        nearby[:,:-gap] |= seven[:,gap:] > 0
        yield f"Exactly {gap} away", f"Absolute difference from a number drawn in seven days equals {gap}.", nearby
    yield "Missing digit sum", "No draw in seven days had this sum of digits.", w.counts(TOTAL,7)[:,TOTAL] == 0
    yield "Unseen digit spread", "Largest digit minus smallest digit has not occurred in seven days.", w.counts(np.ptp(DIGITS,axis=1),7)[:,np.ptp(DIGITS,axis=1)] == 0
    yield "Missing parity pattern", "The ordered pattern of odd and even digits has not appeared in seven days.", w.counts(4*(A%2)+2*(B%2)+C%2,7)[:,4*(A%2)+2*(B%2)+C%2] == 0

    # 21–40. All tied digits qualify, including multiple zero counts.
    for high in (False, True):
        label = "most" if high else "least"
        for days,scope in [(7,"both"), (30,"both"), (30,"same")]:
            at = " at the same draw time" if scope == "same" else ""
            for i,place in enumerate(PLACES):
                yield (f"{place} · {label} common in {days} days{at}",
                       f"The {place.lower()} digit is among the {label} frequent in its position over {days} days{at}. Ties count.",
                       w.extreme(DIGITS[:,i],days,scope,high))
        counts = sum(w.counts(d,7) for d in DIGITS.T)
        extreme = (np.max if high else np.min)(counts,axis=1,keepdims=True)
        match = counts == extreme
        yield (f"Contains a {label} common digit", f"At least one digit is among the {label} frequent across all positions in seven days. Ties count.",
               match[:,A] | match[:,B] | match[:,C])

    # 41–50. A pair is ordered and includes leading zeroes.
    pairs = [("First two",10*A+B),("Last two",10*B+C),("Outer",10*A+C)]
    missing = np.ones_like(seven,dtype=bool)
    for name,mapping in pairs:
        short = w.counts(mapping,7)[:,mapping]
        month = w.counts(mapping,30)[:,mapping]
        missing &= month == 0
        yield f"{name} digits absent", f"{name} digits have not appeared as an ordered pair in their positions over seven days.",short == 0
        yield f"{name} digits repeated", f"{name} digits appeared together in their positions at least twice in 30 days.",month >= 2
        yield f"{name} digits rare at this time", f"{name} digits appeared together in their positions at most once in 90 days at the same draw time.", w.counts(mapping,90,"same")[:,mapping] <= 1
    yield "Three new pairs", "None of the three ordered position pairs appeared in 30 days.", missing

    # 51–60. Compare each category with its true size among 000–999.
    unique_count = 1+(A!=B).astype(int)+((C!=A)&(C!=B)).astype(int)
    attrs = [
        ("50-number bands", N//50, "50-number band, starting with 000–049"),
        ("Quarter of the range", N//250, "250-number band, starting with 000–249"),
        ("Sum of digits", TOTAL, "digit sum"),
        ("Digit spread", np.ptp(DIGITS,axis=1), "difference between highest and lowest digit"),
        ("Largest digit", np.max(DIGITS,axis=1), "largest digit"),
        ("Smallest digit", np.min(DIGITS,axis=1), "smallest digit"),
        ("Odd digit count", (DIGITS%2).sum(axis=1), "number of odd digits"),
        ("Distinct digit count", unique_count, "number of distinct digits"),
        ("High digit count", (DIGITS>=5).sum(axis=1), "number of digits from 5 through 9"),
        ("Digit order", 3*np.sign(A-B)+np.sign(B-C)+4, "pair of up, down or equal steps between neighboring digits"),
    ]
    for name,mapping,what in attrs:
        counts = w.counts(mapping,30)
        under = 1000*counts < counts.sum(axis=1,keepdims=True)*np.bincount(mapping)
        yield (name + " below expectation", f"The candidate’s {what} appeared less often in 30 days than its share of 000–999 predicts.", under[:,mapping])

    # 61–70. Calendar-conditioned history and direct calendar matches.
    for scope,what in [("weekly","same weekday and session"),("monthly","same day of the month")]:
        for i,place in enumerate(PLACES):
            yield (f"{place} · rare on the {what}",
                   f"The {place.lower()} digit is among the least frequent in its position on the {what} over 365 days. Ties count.",
                   w.extreme(DIGITS[:,i],365,scope))
    yield "Day as the last two digits", "The last two digits equal the calendar day from 01 to 31.", N%100 == w.dom[:,None]
    yield "Weekday digit", "At least one digit equals the weekday, with Monday 1 through Sunday 7.", np.logical_or.reduce([d == ((w.days[:,None]+3)%7+1) for d in DIGITS.T])
    yield "Same weekday repeat", "The number appeared on the same weekday at this draw time in the last 365 days.", w.counts(N,365,"weekly") > 0
    yield "Same date repeat", "The number appeared on this day of the month in either session over the last 365 days.", w.counts(N,365,"monthly") > 0


def rules(w):
    for title,description,mask in history_rules(w):
        yield title,description,mask,None
    yield from relation_rules(w.past[:,:14])
