"""
Functions and classes for randomized voting rules.
"""

from fractions import Fraction
from typing import Literal

import abcvoting.misc as misc
import functools as functools
import random as random
from collections import Counter
from collections.abc import Callable
import math

type Candidate = int


class WeightedCandidateSet():
    """A set of candidates with associated weights, that is a CandidateSet and a float.

    Parameters
    ----------
    candidateSet : candidateSet or iterable
        A set of candidates.
    weight: Fraction
        A weight associated with the candidate set.
        Must be a positive Fraction.
    """

    default_max_denominator_digits = 6

    def __init__(self, candidateSet: misc.CandidateSet, weight: Fraction, max_denominator_digits: int | None=default_max_denominator_digits):

        if weight < 0:
            raise ValueError(f"Weight must be a non-negative Fraction. Received weight={weight}.")

        self.max_denominator_digits: int | None = max_denominator_digits
        weight = misc.rounded_fraction(weight, denominator_digits=max_denominator_digits)

        self.weight: Fraction = weight

        if (isinstance(candidateSet, misc.CandidateSet)):
            self.candidateSet: misc.CandidateSet = candidateSet
        else:
            self.candidateSet: misc.CandidateSet = misc.CandidateSet(candidateSet)

    def __str__(self):
        return f"(w {misc.safe_str(self.weight)}: {self.candidateSet.str_with_names()})"
    
    def str_with_names(self, cand_names=None):
        return f"(w {misc.safe_str(self.weight)}: {self.candidateSet.str_with_names(cand_names=cand_names)})"
    


_VALUES_FOR_COMMITTEE_SORT = ('committee', 'weight')

RANDOMIZATOIN_ALGORITHM_NAMES = {
    "py-choice": "Python random package choice function",
    "apportion-largest-remainder": "Apportionment using Largest Remainder method"
}

def sorted_weighted_committees(weighted_committees: list[WeightedCandidateSet], sort_by='committee') -> list[WeightedCandidateSet]:
    """Sorts a list of WeightedCandidateSet objects.

    Parameters
    ----------
    weighted_committees : list of WeightedCandidateSet
        A list of WeightedCandidateSet objects to be sorted.
    sort_by : str
        The criterion to sort by. Must be one of 'committee' or 'weight'.
        On 'committee', they will be sorted on the CandidateSet.
        On 'weight', they will be sorted on the weight.

    Returns
    -------
    list of WeightedCandidateSet
        The sorted list of WeightedCandidateSet objects.
    """

    if sort_by not in _VALUES_FOR_COMMITTEE_SORT:
        raise ValueError(f"sort_by must be one of {_VALUES_FOR_COMMITTEE_SORT}. Received sort_by={sort_by}.")

    if sort_by == 'committee':
        return sorted(weighted_committees, key=lambda x: x.candidateSet)
    else:  # sort_by == 'weight'
        return sorted(weighted_committees, key=lambda x: x.weight, reverse= True)

_sentinel = object()
def combined_weighted_committees(weighted_committees: list[WeightedCandidateSet], max_denominator_digits: int | None | object = _sentinel) -> list[WeightedCandidateSet]:
    """Combines weights of identical CandidateSets in a list of WeightedCandidateSet objects.

    Parameters
    ----------
    weighted_committees : list of WeightedCandidateSet
        A list of WeightedCandidateSet objects.
    max_denominator_digits : int or None, optional
        If int, the weights of the combined committees will be rounded to a fraction with at most max_denominator_digits digits in the denominator. 
        If None, no rounding will be applied. 
        if nothing is provided, the weighted_committees' max_denominator_digits will be used, i.e. the maximum max_denominator_digits of any weighted committee

    Returns
    -------
    list of WeightedCandidateSet
        A list of WeightedCandidateSet objects with combined weights for identical CandidateSets.
    """
    if isinstance(max_denominator_digits, object):
        if any(wc.max_denominator_digits is None for wc in weighted_committees):
            max_denominator_digits = None
        else:
            max_denominator_digits = max([wc.max_denominator_digits for wc in weighted_committees if wc.max_denominator_digits is not None], default=WeightedCandidateSet.default_max_denominator_digits)

    combined_dict: dict[frozenset[misc.CandidateSet], Fraction] = {}
    for wc in weighted_committees:
        candset = frozenset(wc.candidateSet)
        if candset in combined_dict:
            combined_dict[candset] = misc.rounded_fraction(combined_dict[candset] + wc.weight, denominator_digits=max_denominator_digits)
        else:
            combined_dict[candset] = wc.weight

    return [WeightedCandidateSet(misc.CandidateSet(set(cand_set)), weight) for cand_set, weight in combined_dict.items()]
    


def str_sets_of_weighted_committees(weighted_committees, cand_names=None):
    """
    Nicely formated set of WeightedCandidateSets.

    Parameters
    ----------
        weighted_committees : iterable of WeightedCandidateSet
            An iterable of WeightedCandidateSets.
        cand_names : list of str or str, optional
            List of symbolic names for every candidate.

    Returns
    -------
        str
    """
    if not all(isinstance(weighted_committee, WeightedCandidateSet) for weighted_committee in weighted_committees):
        raise ValueError("All elements of weighted_committees must be of type WeightedCandidateSet.")
    str_sets = [weighted_committee.str_with_names(cand_names=cand_names) for weighted_committee in weighted_committees]
    return " " + "\n ".join(str_sets) + "\n"

def unweighted_candidate_set(weighted_candidate_set: WeightedCandidateSet) -> misc.CandidateSet:
    """
    Converts a WeightedCandidateSet to a CandidateSet by dropping the weight.

    Parameters
    ----------
    weighted_candidate_set : WeightedCandidateSet
        A WeightedCandidateSet.

    Returns
    -------
    CandidateSet
        The CandidateSet contained in the WeightedCandidateSet.
    """
    if not isinstance(weighted_candidate_set, WeightedCandidateSet):
        raise ValueError("weighted_candidate_set must be of type WeightedCandidateSet.")
    return weighted_candidate_set.candidateSet

def unweighted_sets_of_candidate_set(weighted_candidate_sets: list[WeightedCandidateSet]) -> list[misc.CandidateSet]:
    """
    Converts a list of WeightedCandidateSets to a list of CandidateSets by dropping the weights.

    Parameters
    ----------
    weighted_candidate_sets : iterable of WeightedCandidateSet
        An iterable of WeightedCandidateSets.

    Returns
    -------
    list of CandidateSet
        The CandidateSets contained in the WeightedCandidateSets.
    """
    if not all(isinstance(weighted_candidate_set, WeightedCandidateSet) for weighted_candidate_set in weighted_candidate_sets):
        raise ValueError("All elements of weighted_candidate_sets must be of type WeightedCandidateSet.")
    return [unweighted_candidate_set(weighted_candidate_set) for weighted_candidate_set in weighted_candidate_sets]


class UnknownRandomizationAlgorithm(ValueError):
    """
    Error: unknown randomization algorithm

    Parameters
    ----------
        algorithm : str
            The unknown algorithm.
    """

    def __init__(self, algorithm):
        message = f"Algorithm {algorithm} not specified."
        super().__init__(message)

def get_randomization_algorithm(randomization_algorithm_id, seed=None
    ) -> Callable[
        [list[Candidate], list[Fraction], int],
        list[tuple[Candidate, int]]]:
    """
    Returns the randomization algorithm function given its name
    
    Parameters
    ----------
        randomization_algorithm_id : str
            A string identifying the randomization algorithm.
            
    Returns
    -------
        function
        The corresponding randomization algorithm function.
    """
    if randomization_algorithm_id not in RANDOMIZATOIN_ALGORITHM_NAMES:
        raise UnknownRandomizationAlgorithm(randomization_algorithm_id)

    if randomization_algorithm_id == "py-choice":
        if seed is not None:
            random.seed(seed)
        else:
            random.seed()
        return py_sample_fnc
    if randomization_algorithm_id == "apportion-largest-remainder":
        return apportion_largest_remainder_normalized
    else:
        raise UnknownRandomizationAlgorithm(randomization_algorithm_id)
    

def py_sample_fnc(
        candidates: list[Candidate], 
        weights: list[Fraction], 
        num_samples: int
        ) -> list[tuple[Candidate, int]]:
    choices = random.choices(population=candidates, weights=weights, k=num_samples)
    return [(candidate, Counter(choices)[candidate]) for candidate in candidates]


def apportion_largest_remainder_normalized(
    candidates: list[Candidate],
    weights: list[Fraction],
    num_samples: int
) -> list[tuple[Candidate, int]]:
    """
    Apportion seats using the Largest Remainder (Hamilton) method

    Steps:
    1. Normalize entitlements to quotas
    2. Apply deterministic Largest Remainder allocation

    Deterministic tie-breaking: by entitlement size, then by index order.

    Returns:
    - List[tuple[Candidate, int]]: list of (candidate, number of samples) pairs
    """
    n: int = len(weights)

    total_entitlement: Fraction | Literal[0]  = sum(weights)
    if total_entitlement <= 0 or total_entitlement == Literal[0]:
        raise ValueError("Total entitlement must be positive.")
    

    # Normalize to quotas
    quotas: list[Fraction] = [
        (entitlement * num_samples) / total_entitlement
        for entitlement in weights
    ]

    # Integer parts
    seats: list[int] = [math.floor(q) for q in quotas]

    # Fractional remainders
    remainders: list[Fraction] = [
        q - f for q, f in zip(quotas, seats)
    ]
    remaining: int = num_samples - sum(seats)

    # Deterministic ordering: remainder DESC, entitlement DESC, index ASC
    order: list[int] = sorted(
        range(n),
        key=lambda i: (-remainders[i], weights[i], i)
    )
    for i in order[:remaining]:
        seats[i] += 1

    return [(candidates[i], seats[i]) for i in range(n)]