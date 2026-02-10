
import math
from abcvoting.preferences import Profile
from abcvoting.misc import CandidateSet
from abcvoting.randomized import Candidate, WeightedCandidateSet

from fractions import Fraction

def profileCandidateApprovalFractions(profile: Profile
                                      ) -> list[tuple[Candidate, Fraction]]:
    output: list[tuple[Candidate, Fraction]] = []
    for candidate in profile.candidates:
        total_weight: int = 0
        for voter in enumerate(profile):
            if candidate in voter[1].approved:
                total_weight += voter[1].weight
        output.append((candidate, Fraction(total_weight, profile.total_weight())))
    return output

def fractionalCommittee(profile: Profile,
                         result: list[WeightedCandidateSet]
                         ) -> list[tuple[Candidate, Fraction]]:
    output = []
    for candidate in profile.candidates:
        total_weight = Fraction(0)
        for weighted_committee in result:
            if candidate in weighted_committee.candidateSet:
                total_weight += weighted_committee.weight
        output.append((candidate, total_weight))
    return output

def orderd_fractional_committee(profile: Profile,
                                 result: list[WeightedCandidateSet],
                                 descending: bool = True
                                 ) -> list[tuple[Candidate, Fraction]]:
    fractional_committee = fractionalCommittee(profile, result)
    return _sort_fractional_committee_by_weight(fractional_committee, descending=descending)

def _sort_fractional_committee_by_weight(committee: list[tuple[Candidate, Fraction]],
                                         descending: bool = True
                                        ):
        return sorted(committee, key=lambda x: x[1], reverse=descending)

def _sort_fractional_committee_by_candidate(committee: list[tuple[Candidate, Fraction]],
                                            descending: bool = False
                                            ):
        return sorted(committee, key=lambda x: x[0], reverse=descending)


def fractional_committees_l1_distance(committee1: list[tuple[Candidate, Fraction]], 
                                      committee2: list[tuple[Candidate, Fraction]]
                                      ) -> Fraction:
    return fractional_committees_ln_distance(committee1, committee2, 1)

def fractional_committees_l2_distance(committee1: list[tuple[Candidate, Fraction]], 
                                      committee2: list[tuple[Candidate, Fraction]]
                                      ) -> Fraction:
    return fractional_committees_ln_distance(committee1, committee2, 2)

def fractional_committees_ln_distance(committee1: list[tuple[Candidate, Fraction]], 
                                      committee2: list[tuple[Candidate, Fraction]],
                                      n: int
                                      ) -> Fraction:
    candidates_list = []
    candidates1 = {}
    for cand in committee1:
        candidates1[cand[0]] = cand[1]
        candidates_list.append(cand[0])
    candidates2 = {}
    for cand in committee2:
        candidates2[cand[0]] = cand[1]
        if cand[0] not in candidates_list:
            candidates_list.append(cand[0])
    
    distance = Fraction(0)
    for cand in candidates_list:
        frac1 = candidates1.get(cand, Fraction(0))
        frac2 = candidates2.get(cand, Fraction(0))
        distance += (frac1 - frac2) ** n
    return Fraction(distance**(1/n))

def ordered_committee_swapdistance(committee1: list[tuple[Candidate, Fraction]], 
                                    committee2: list[tuple[Candidate, Fraction]],
                                   ) -> int:
    
    # Ensure both committees are sorted by weight in descending order
    sorted_committee1 = _sort_fractional_committee_by_weight(committee1, descending=True)
    sorted_committee2 = _sort_fractional_committee_by_weight(committee2, descending=True)

    # Create a mapping from candidate to its position in each committee
    positions1 = {cand: i for i, (cand, _) in enumerate(sorted_committee1)}
    positions2 = {cand: i for i, (cand, _) in enumerate(sorted_committee2)}

    # Compute the swap distance
    swaps = 0
    n = len(sorted_committee1)
    
    for i in range(n):
        cand1 = sorted_committee1[i][0]
        if cand1 in positions2:
            j = positions2[cand1]
            if i != j:
                swaps += 1

    return swaps