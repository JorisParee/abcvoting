
import functools
import math
from typing import Callable
from abcvoting.preferences import Profile
from abcvoting.misc import CandidateSet
from abcvoting.randomized import Candidate, WeightedCandidateSet
from fractions import Fraction
from abcvoting.properties import check_EJR_plus, check_priceability

# Profile properties ----------------------------------------------

def profileCandidateApprovalFractions(profile: Profile
                                      ) -> list[tuple[Candidate, Fraction]]:
    output: list[tuple[Candidate, Fraction]] = []
    for candidate in profile.candidates:
        total_weight: int | Fraction = 0
        for voter in enumerate(profile):
            if candidate in voter[1].approved:
                total_weight += voter[1].weight
        output.append((candidate, Fraction(total_weight, profile.total_weight())))
    return output

def profileCandidateApprovalOrder(profile: Profile):
    candApprovalFractions = profileCandidateApprovalFractions(profile)
    candApprovalFractions.sort(key= lambda x: x[1], reverse=True)
    return [x[0] for x in candApprovalFractions]


#Lottery result  ----------------------------------------------------------

def normalizeLottery(result: list[WeightedCandidateSet]) -> list[WeightedCandidateSet]:
    total_weight = sum(wc.weight for wc in result)
    if total_weight == 0:
        raise ValueError("Total weight of the result is 0, cannot normalize lottery.")
    normalized_result = [WeightedCandidateSet(wc.candidateSet, wc.weight / total_weight) for wc in result]
    return normalized_result

#Fractional committee result --------------------------------------------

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



#Lottery properties -------------------------------------------------

def averager_committee_size(result:list[WeightedCandidateSet]):
    total_weight = sum(wc.weight for wc in result)
    
    if total_weight == 0:
        raise ValueError("Total weight of the result is 0, cannot calculate average comm size.")
    size = sum(wc.weight * len(wc.candidateSet) for wc in result)
    return size/total_weight


def property_overlap_fraction(result: list[WeightedCandidateSet], 
                              property: Callable[[CandidateSet], bool]
                              ) -> Fraction:
    result = normalizeLottery(result)
    overlap_weight = sum(wc.weight for wc in result if (len(wc.candidateSet) != 0 and property(wc.candidateSet)))
    return Fraction(overlap_weight)


def EJRplus_fraction(result: list[WeightedCandidateSet],
                     profile: Profile
                     ) -> Fraction:
    return property_overlap_fraction(result, functools.partial(check_EJR_plus, profile))

def priceable_fraction(result: list[WeightedCandidateSet],
                       profile: Profile) -> Fraction:
    return property_overlap_fraction(result, functools.partial(check_priceability, profile))


def overlap_fraction_weights(result1: list[WeightedCandidateSet],
                            result2: list[WeightedCandidateSet]
                     ) -> Fraction:
    '''Return the fraction of the total weight that is in both result1 and result2, i.e., the fraction of the weight that is in the overlap of the two results.'''
    result1 = normalizeLottery(result1)
    result2 = normalizeLottery(result2)
    overlap_weight = sum(min(wc1.weight, wc2.weight) for wc1 in result1 for wc2 in result2 if wc1.candidateSet == wc2.candidateSet)
    return Fraction(overlap_weight)

def subset_fraction(result1: list[WeightedCandidateSet],
                    result2: list[WeightedCandidateSet]
                    ) -> Fraction:
    '''Returns the fraction of the total weight of result1 that is also in result2, i.e., the fraction of the weight of result1 that is a subset of result2.'''
    result1 = normalizeLottery(result1)
    result2 = normalizeLottery(result2)
    subset_weight = sum(wc1.weight for wc1 in result1 if any(wc1.candidateSet == wc2.candidateSet for wc2 in result2))
    return Fraction(subset_weight)

def shannon_entropy(result: list[WeightedCandidateSet]) -> float:
    result = normalizeLottery(result)
    entropy = 0.0
    for wc in result:
        p = float(wc.weight)
        if p > 0:
            entropy -= p * math.log2(p)
    return entropy


#Fractional committee interrule properties ----------------------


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
        distance += abs(frac1 - frac2) ** n
    return Fraction(distance**(1/n))

def normalized_swap_distance_KendallTau(profile: Profile, 
                            frac_committee1: list[tuple[Candidate, Fraction]], 
                            frac_committee2: list[tuple[Candidate, Fraction]]
                           ) -> Fraction:
    distance = 0
    for vi, _ in enumerate(profile):
        for vj, _ in enumerate(profile):
            if vi >= vj:
                continue
        odds_i_1 = frac_committee1[vi][1]
        odds_i_2 = frac_committee2[vi][1]
        odds_j_1 = frac_committee1[vj][1]
        odds_j_2 = frac_committee2[vj][1]
        if (odds_i_1 > odds_j_1) != (odds_i_2 > odds_j_2):
            distance += profile[vi].weight * profile[vj].weight
    return Fraction(2 * distance, profile.total_weight() * (profile.total_weight() - 1))




