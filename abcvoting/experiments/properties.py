
import functools
import math
from typing import Callable, Literal
from abcvoting.abcrules import Rule
from abcvoting.experiments.calculate_lindahl import compute_lindahl_equilibrium
from abcvoting.preferences import Profile
from abcvoting.misc import CandidateSet
from abcvoting.randomized import Candidate, WeightedCandidateSet
from fractions import Fraction
from abcvoting.properties import check_EJR_plus, check_priceability
from abcvoting.scores import thiele_score
from abcvoting.properties import check_FJR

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


def profileLindahlEqualibrium(profile: Profile, committee_size: int):
    return compute_lindahl_equilibrium(profile, committee_size)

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


def average_committee_size_from_fractional(frac_com: list[tuple[Candidate, Fraction]]):
    return float(sum([w for c, w in frac_com]))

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


def expected_PAV_score(result: list[WeightedCandidateSet], profile: Profile):
    total_weight = sum(wc.weight for wc in result)
    
    if total_weight == 0:
        raise ValueError("Total weight of the result is 0, cannot calculate average comm size.")
    PAVscore = sum(wc.weight * float(thiele_score("pav", profile, wc.candidateSet)) for wc in result)
    return float(PAVscore / total_weight)

def optimal_PAV_score(profile: Profile, committee_size: int):
    rule = Rule(rule_id="pav")
    optimal_comm: list[CandidateSet] = rule.compute(profile, committee_size, resolute=True)# type: ignore
    optimal_score = thiele_score(scorefct_id="pav", profile=profile, committee=optimal_comm[0])
    return float(optimal_score)

def expected_PAV_fraction_of_optimal(result: list[WeightedCandidateSet], profile: Profile, comm_size: int, optimal_score: float | None):
    total_weight = sum(wc.weight for wc in result)
    if optimal_score is None:
        optimal_score = float(optimal_PAV_score(profile, comm_size))

    if total_weight == 0:
        raise ValueError("Total weight of the result is 0, cannot calculate average comm size.")
    PAVscore = sum(wc.weight * float(thiele_score("pav", profile, wc.candidateSet)) for wc in result)
    PAVscore = float(PAVscore / total_weight)

    opt_fraction = PAVscore / optimal_score
    return opt_fraction

def minimal_PAV_fraction_of_optimal(result: list[WeightedCandidateSet], profile: Profile, comm_size: int, optimal_score: float | None):
    if optimal_score is None:
        optimal_score = float(optimal_PAV_score(profile, comm_size))

    PAVscore = min(float(thiele_score("pav", profile, wc.candidateSet)) for wc in result if wc.weight >= 0.01)

    min_fraction = PAVscore / optimal_score
    return min_fraction



def lottery_overlap_abs(result1: list[WeightedCandidateSet],
                            result2: list[WeightedCandidateSet]
                                      ) -> Fraction:
    committees = set([frozenset(comm.candidateSet) for comm in result1] + [frozenset(comm.candidateSet) for comm in result2])
    lottery1 = {frozenset(comm.candidateSet): comm.weight for comm in result1}
    lottery2 = {frozenset(comm.candidateSet): comm.weight for comm in result2}
    overlap = sum(min(lottery1.get(comm, 0), lottery2.get(comm, 0)) for comm in committees)
    return Fraction(overlap)

def lottery_overlap_share(result1: list[WeightedCandidateSet],
                            result2: list[WeightedCandidateSet]
                                      ) -> Fraction:
    abs_overlap = lottery_overlap_abs(result1=result1, result2=result2)
    total_1 = sum(comm.weight for comm in result1)
    return Fraction(abs_overlap, total_1)

def lottery_shared_candidates_abs(result1: list[WeightedCandidateSet],
                            result2: list[WeightedCandidateSet]
                                      ) -> Fraction:
    lottery1 = {frozenset(comm.candidateSet): comm.weight for comm in result1}
    lottery2 = {frozenset(comm.candidateSet): comm.weight for comm in result2}
    overlap = sum(lottery1.get(comm, 0) for comm in lottery2.keys() if lottery2[comm] > 0)
    return Fraction(overlap)

def lottery_shared_candidates_share(result1: list[WeightedCandidateSet],
                            result2: list[WeightedCandidateSet]
                                      ) -> Fraction:
    shared_abs = lottery_shared_candidates_abs(result1=result1, result2=result2)
    total_1 = sum(comm.weight for comm in result1)
    return Fraction(shared_abs, total_1)

def lottery_own_unique_abs(result1: list[WeightedCandidateSet],
                            result2: list[WeightedCandidateSet]
                                      ) -> Fraction:
    lottery1 = {frozenset(comm.candidateSet): comm.weight for comm in result1}
    lottery2 = {frozenset(comm.candidateSet): comm.weight for comm in result2}
    overlap = sum(lottery1[comm] for comm in lottery1.keys() if lottery2.get(comm, 0) == 0)
    return Fraction(overlap)

def lottery_own_unique_share(result1: list[WeightedCandidateSet],
                            result2: list[WeightedCandidateSet]
                                      ) -> Fraction:
    own_abs = lottery_own_unique_abs(result1=result1, result2=result2)
    total_1 = sum(comm.weight for comm in result1)
    return Fraction(own_abs, total_1)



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


def FJRplus_fraction(result: list[WeightedCandidateSet],
                     profile: Profile
                     ) -> Fraction:
    return property_overlap_fraction(result, functools.partial(check_FJR, profile))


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

def normalize_fractional_committee(frac_comm: list[tuple[Candidate, Fraction]]):
    total = average_committee_size_from_fractional(frac_comm)
    norm = [(cand, w/total) for cand, w in frac_comm]

    return norm

def shannon_entropy_fractionalcomm(frac_comm: list[tuple[Candidate, Fraction]]):
    norm = normalize_fractional_committee(frac_comm=frac_comm)

    entropy=0.0
    for cand, w in norm:
        p = float(w)
        if p > 0:
            entropy -= p * math.log2(p)
    return entropy

def shannon_entropy(result: list[WeightedCandidateSet]) -> float:
    result = normalizeLottery(result)
    entropy = 0.0
    for wc in result:
        p = float(wc.weight)
        if p > 0:
            entropy -= p * math.log2(p)
    return entropy

def effective_size_from_lottery(result: list[WeightedCandidateSet]) -> float:
    result = normalizeLottery(result)
    entropy = 0.0
    for wc in result:
        p = float(wc.weight)
        if p > 0:
            entropy -= p * math.log2(p)
    return 2**entropy

def effective_size(shannon: float):
    return 2**shannon

def x_percent_committee_weight(lottery: list[WeightedCandidateSet], x: float) -> float:
    if not lottery:
        raise ValueError('empty lottery does not work')
    sorted_weights = sorted((weighted_comm.weight for weighted_comm in lottery), reverse=True)
    cumulative_weight = 0.0
    threshold_weight = x * sum(sorted_weights)
    nr:float = 0.0
    for weight in sorted_weights:
        cumulative_weight += weight
        nr +=1
        if cumulative_weight >= threshold_weight:
            return nr
    return nr  # Return the smallest weight if threshold is not reached

#Fractional committee interrule properties ----------------------

def fractional_committee_overlap_abs(committee1: list[tuple[Candidate, Fraction]], 
                                      committee2: list[tuple[Candidate, Fraction]]
                                      ) -> Fraction:
    candidates = set([cand for cand, w in committee1] + [cand for cand, w in committee2])
    comm1 = {cand: w for cand, w in committee1}
    comm2 = {cand: w for cand, w in committee2}
    overlap = sum(min(comm1.get(cand, 0), comm2.get(cand, 0)) for cand in candidates)
    return Fraction(overlap)

def fractional_committee_overlap_share(committee1: list[tuple[Candidate, Fraction]], 
                                      committee2: list[tuple[Candidate, Fraction]]
                                      ) -> Fraction:
    abs_overlap = fractional_committee_overlap_abs(committee1=committee1, committee2=committee2)
    total_1 = sum(w for cand, w in committee1)
    if total_1 == 0:
        return Fraction(1)
    return Fraction(abs_overlap, total_1)

def fractional_committee_shared_candidates_abs(committee1: list[tuple[Candidate, Fraction]], 
                                      committee2: list[tuple[Candidate, Fraction]]
                                      ) -> Fraction:
    comm1 = {cand: w for cand, w in committee1}
    overlap = sum(comm1.get(cand, 0) for cand, w in committee2 if w > 0)
    return Fraction(overlap)

def fractional_committee_shared_candidates_share(committee1: list[tuple[Candidate, Fraction]], 
                                      committee2: list[tuple[Candidate, Fraction]]
                                      ) -> Fraction:
    shared_abs = fractional_committee_shared_candidates_abs(committee1=committee1, committee2=committee2)
    total_1 = sum(w for cand, w in committee1)
    if total_1 == 0:
        return Fraction(0)
    return Fraction(shared_abs, total_1)

def fractional_committee_accepted_candidates_abs(committee1: list[tuple[Candidate, Fraction]],
                                      committee2: list[tuple[Candidate, Fraction]]
                                      ) -> Fraction:
    comm1 = {cand: w for cand, w in committee1}
    overlap = sum(comm1.get(cand, 0) for cand, w in committee2 if w > 0)
    return Fraction(overlap)

def fractional_committee_accepted_candidates_share(committee1: list[tuple[Candidate, Fraction]],
                                      committee2: list[tuple[Candidate, Fraction]]) -> Fraction:
    accepted_abs = fractional_committee_accepted_candidates_abs(committee1=committee1, committee2=committee2)
    total_1 = sum(w for cand, w in committee1)
    if total_1 == 0:
        return Fraction(0)
    return Fraction(accepted_abs, total_1)

def fractional_committee_own_unique_abs(committee1: list[tuple[Candidate, Fraction]], 
                                      committee2: list[tuple[Candidate, Fraction]]
                                      ) -> Fraction:
    comm2 = {cand: w for cand, w in committee2}
    overlap = sum(w for cand, w in committee1 if comm2.get(cand, 0) == 0)
    return Fraction(overlap)

def fractional_committee_own_unique_share(committee1: list[tuple[Candidate, Fraction]], 
                                      committee2: list[tuple[Candidate, Fraction]]
                                      ) -> Fraction:
    own_abs = fractional_committee_own_unique_abs(committee1=committee1, committee2=committee2)
    total_1 = sum(w for cand, w in committee1)
    if total_1 == 0:
        return Fraction(0)
    return Fraction(own_abs, total_1)

    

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
    
    candidates = set([cand for cand, w in committee1] + [cand for cand, w in committee2])
    comm1 = {cand: w for cand, w in committee1}
    comm2 = {cand: w for cand, w in committee2}
    distance = sum(abs(comm1.get(cand, 0) - comm2.get(cand, 0)) for cand in candidates)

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


#Candidate corralations

def pointwiseMutualInformation(candidate1: Candidate, candidate2: Candidate, lottery: list[WeightedCandidateSet]):
    lottery = normalizeLottery(result=lottery)
    P_ab = 0
    P_a = 0
    P_b = 0
    for comm in lottery:
        if candidate1 in comm.candidateSet:
            P_a += comm.weight
        if candidate2 in comm.candidateSet:
            P_b += comm.weight
        if candidate1 in comm.candidateSet and candidate2 in comm.candidateSet:
            P_ab += comm.weight

    if P_a == 0 or P_b == 0:
        return float('nan')  # Cannot compute correlation if one candidate never appears
    if P_ab == 0:
        return -10.0  # Large negative value for perfect negative correlation
    return math.log2(P_ab / (P_a * P_b))

def normalized_pointwiseMutualInformation(candidate1: Candidate, candidate2: Candidate, lottery: list[WeightedCandidateSet]):
    lottery = normalizeLottery(result=lottery)

    P_ab = 0
    P_a = 0
    P_b = 0
    for comm in lottery:
        if candidate1 in comm.candidateSet:
            P_a += comm.weight
        if candidate2 in comm.candidateSet:
            P_b += comm.weight
        if candidate1 in comm.candidateSet and candidate2 in comm.candidateSet:
            P_ab += comm.weight
    if P_a == 0 or P_b == 0:
        return float('nan')  # Cannot compute correlation if one candidate never appears
    if P_ab == 0:
        return -1
    shannon_self_information = -math.log2(P_ab)
    if shannon_self_information == 0:
        return 0.0
    pmi = math.log2(P_ab / (P_a * P_b))
    return pmi / shannon_self_information


def relative_risk(candidate1: Candidate, candidate2: Candidate, lottery: list[WeightedCandidateSet]):
    lottery = normalizeLottery(result=lottery)

    P_ab = 0
    P_a = 0
    P_b = 0
    P_bnota = 0
    for comm in lottery:
        if candidate1 in comm.candidateSet:
            P_a += comm.weight
        if candidate2 in comm.candidateSet:
            P_b += comm.weight
            if candidate1 not in comm.candidateSet:
                P_bnota += comm.weight
        if candidate1 in comm.candidateSet and candidate2 in comm.candidateSet:
            P_ab += comm.weight

    if P_a == 0 or P_a == 1:
        return float('nan')
    
    P_b_given_a = P_ab / P_a
    P_nota = 1 - P_a
    P_b_given_nota = P_bnota / P_nota

    if P_b_given_nota == 0:
        return float('nan')  # Avoid division by zero
    
    return float(P_b_given_a / P_b_given_nota)

def RiskDifference(candidate1: Candidate, candidate2: Candidate, lottery: list[WeightedCandidateSet]):
    lottery = normalizeLottery(result=lottery)

    P_ab = 0
    P_a = 0
    P_b = 0
    P_bnota = 0
    for comm in lottery:
        if candidate1 in comm.candidateSet:
            P_a += comm.weight
        if candidate2 in comm.candidateSet:
            P_b += comm.weight
            if candidate1 not in comm.candidateSet:
                P_bnota += comm.weight
        if candidate1 in comm.candidateSet and candidate2 in comm.candidateSet:
            P_ab += comm.weight

    if P_a == 0 or P_a == 1:
        return float('nan')
    
    P_b_given_a = P_ab / P_a
    P_nota = 1 - P_a
    P_b_given_nota = P_bnota / P_nota

    return float(P_b_given_a - P_b_given_nota)


def Probability_difference(candidate1: Candidate, candidate2: Candidate, lottery: list[WeightedCandidateSet]):
    lottery = normalizeLottery(result=lottery)

    P_ab = 0
    P_a = 0
    P_b = 0
    for comm in lottery:
        if candidate1 in comm.candidateSet:
            P_a += comm.weight
        if candidate2 in comm.candidateSet:
            P_b += comm.weight
        if candidate1 in comm.candidateSet and candidate2 in comm.candidateSet:
            P_ab += comm.weight

    return float(4*(P_ab - P_a*P_b))


# FLOW DISTANCE CALCULATIONS -------------------------------------------------
import gurobipy as gp
from gurobipy import GRB
import numpy as np

def lottery_flow_distance(result1: list[WeightedCandidateSet], result2: list[WeightedCandidateSet]) -> float:
    if result1 == result2:
        return 0.0

    weight_list1 = [float(wc.weight) for wc in result1]
    weight_list2 = [float(wc.weight) for wc in result2]

    # normalize
    s1 = sum(weight_list1)
    s2 = sum(weight_list2)

    weight_list1 = [w / s1 for w in weight_list1]
    weight_list2 = [w / s2 for w in weight_list2]

    def _calculate_committee_distance(comm1: CandidateSet, comm2: CandidateSet) -> int:

        #Nr of candidates that are in comm1 but not in comm2 + Nr of candidates that are in comm2 but not in comm1
        #return len(comm1.symmetric_difference(comm2))
    
        #Nr of candidates that are in comm1 but not in comm2
        return len(comm1.difference(comm2))


    #calculate distances
    distance_matrix: list[list[int]] = [ [ _calculate_committee_distance(cs.candidateSet, cs2.candidateSet) 
                                            for cs2 in result2]
                                        for cs in result1]
    
    len_1 = len(weight_list1)
    len_2 = len(weight_list2)

    model = gp.Model()
    model.setParam('OutputFlag',0)

    flow = model.addVars(len_1, len_2, lb=0, name="flow")

    model.setObjective(
        gp.quicksum(flow[i, j] * distance_matrix[i][j] for i in range(len_1) for j in range(len_2)),
        GRB.MINIMIZE
    )

    for i in range(len_1):
        model.addConstr(gp.quicksum(flow[i, j] for j in range(len_2)) == weight_list1[i])

    for j in range(len_2):
        model.addConstr(gp.quicksum(flow[i, j] for i in range(len_1)) == weight_list2[j])

    model.optimize()

    
    return model.ObjVal