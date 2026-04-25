
from fractions import Fraction

import numpy as np

from abcvoting import misc
from abcvoting.preferences import Profile
from abcvoting.randomized import Candidate, WeightedCandidateSet
import cvxpy as cp


def compute_lindahl_equilibrium(profile: Profile, committee_size: int):

    profile.convert_to_unit_weights()

    n = len(profile)
    m = len(profile.candidates)

    v = 2
    B_i = committee_size / n

    b = cp.Variable((n, m), nonneg=True)

    # total funding per project
    x = cp.sum(b, axis=0)

    constraints = []

    # budget constraints
    for i in range(n):
        constraints.append(cp.sum(b[i, :]) <= B_i)

    # cap constraints
    for j in range(m):
        constraints.append(x[j] <= 1)

    # enforce approvals (important!)
    for i in range(n):
        for j in range(m):
            if j not in profile[i].approved:
                constraints.append(b[i, j] == 0)

    # ---- Objective ----

    # total funding per project
    x = cp.sum(b, axis=0)

    # reshape for broadcasting
    x_row = cp.reshape(x, (1, m))
    x_tiled = cp.vstack([x_row] * n)

    # objective
    term1 = cp.sum(b) * np.log(v)
    term2 = cp.sum(cp.rel_entr(b, x_tiled))

    objective = cp.Maximize(term1 - term2)

    problem = cp.Problem(objective, constraints)
    result = problem.solve(solver=cp.MOSEK)

    b_val = b.value          # shape (n, m)
    x_val = b_val.sum(axis=0)   # total funding per candidate

    committee:list[tuple[int, Fraction]] = []

    for j, candidate in enumerate(profile.candidates):
        committee.append((candidate, misc.rounded_fraction(Fraction(x_val[j]), WeightedCandidateSet.default_max_denominator_digits)))
        print(f"{candidate}: {x_val[j]:.4f}")

    # caps respected
    print((x_val <= 1 + 1e-6).all())

    # budgets respected
    print((b_val.sum(axis=1) <= B_i + 1e-6).all())

    
    print(result)
    return committee
