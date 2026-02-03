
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
    return sorted(fractional_committee, key=lambda x: x[1], reverse=descending)

