"""
Functions and classes for randomized voting rules.
"""

import abcvoting.misc as misc
import functools as functools
import random as random
from collections import Counter
from collections.abc import Callable

type Candidate = int


class WeightedCandidateSet():
    """A set of candidates with associated weights, that is a CandidateSet and a float.

    Parameters
    ----------
    candidates : candidateSet or iterable
        A set of candidates.
    weight: float
        A weight associated with the candidate set.
        Must be a positive float.
    """

    def __init__(self, candidates, weight):

        if weight <= 0:
            raise ValueError(f"Weight must be a positive float. Received weight={weight}.")

        self.weight = weight

        if (isinstance(candidates, misc.CandidateSet)):
            self.candidateSet = candidates
        else:
            self.candidateSet = misc.CandidateSet(candidates)

    def __str__(self):
        return f"(w {self.weight}: {self.candidateSet.str_with_names()})"
    
    def str_with_names(self, cand_names=None):
        return f"(w {self.weight}: {self.candidateSet.str_with_names(cand_names=cand_names)})"
    


_VALUES_FOR_COMMITTEE_SORT = ('committee', 'weight')

RANDOMIZATOIN_ALGORITHM_NAMES = {
    "py-choice": "Python random package choice function",
}

def sorted_weighted_committees(weighted_committees, sort_by='committee'):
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

def combined_weighted_committees(weighted_committees):
    """Combines weights of identical CandidateSets in a list of WeightedCandidateSet objects.

    Parameters
    ----------
    weighted_committees : list of WeightedCandidateSet
        A list of WeightedCandidateSet objects.

    Returns
    -------
    list of WeightedCandidateSet
        A list of WeightedCandidateSet objects with combined weights for identical CandidateSets.
    """

    combined_dict = {}
    for wc in weighted_committees:
        candset = frozenset(wc.candidateSet)
        if candset in combined_dict:
            combined_dict[candset] += wc.weight
        else:
            combined_dict[candset] = wc.weight

    return [WeightedCandidateSet(set(cand_set), weight) for cand_set, weight in combined_dict.items()]
    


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

def unweighted_candidate_set(weighted_candidate_set):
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

def unweighted_sets_of_candidate_set(weighted_candidate_sets):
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
        [list[Candidate], list[float], float],
        list[tuple[Candidate, float]]]:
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
    else:
        raise UnknownRandomizationAlgorithm(randomization_algorithm_id)
    

def py_sample_fnc(candidates: list[Candidate], weights: list[float], num_samples: float
        ) -> list[tuple[Candidate, float]]:
    num_samples = int(num_samples)
    choices = random.choices(population=candidates, weights=weights, k=num_samples)
    return [(candidate, Counter(choices)[candidate]) for candidate in candidates]
