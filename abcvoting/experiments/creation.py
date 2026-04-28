from fractions import Fraction
from typing import Optional
from abcvoting.experiments.euclidean_creation import gen_profile_asymatric_gausian
from abcvoting.preferences import Profile, Voter
from prefsampling.approval import impartial, euclidean_threshold
from prefsampling.core.euclidean import EuclideanSpace
from abcvoting import abcrules, misc
from abcvoting.randomized import WeightedCandidateSet



def genProfile(num_voters, 
               num_candidates, 
               seed: Optional[int] = None, 
               type = "euclidean-2D") -> Profile:
    profile = Profile(num_candidates)

    if type == "impartial":
        votes =  impartial(num_voters=num_voters,
                           num_candidates=num_candidates,
                           p=.015,
                           seed=seed # type: ignore
                           )
        profile.add_voters(votes)
        return profile
    elif type == "asymetric-gausian":
        return gen_profile_asymatric_gausian(num_voters=num_voters, 
                                             num_candidates=num_candidates, 
                                             seed=seed,
                                             )[0]
    elif type == "euclidean-2D":
        votes = euclidean_threshold(num_voters=num_voters, 
                                    num_candidates=num_candidates, 
                                    num_dimensions=2, 
                                    threshold=3,
                                    voters_positions=EuclideanSpace.UNIFORM_BALL,
                                    candidates_positions=EuclideanSpace.UNIFORM_BALL,
                                    seed = seed # type: ignore
                                    )
        profile.add_voters(votes)
        return profile
    elif type == "euclidean-1D":
        votes = euclidean_threshold(num_voters=num_voters, 
                                    num_candidates=num_candidates, 
                                    num_dimensions=1, 
                                    threshold=3,
                                    voters_positions=EuclideanSpace.UNIFORM_BALL,
                                    candidates_positions=EuclideanSpace.UNIFORM_BALL,
                                    seed = seed # type: ignore
                                    )
        profile.add_voters(votes)
        return profile
    else:
        raise ValueError(f"Unknown profile type: {type}")

def genResult(profile, 
              committee_size, 
              rule_id,
              exhaustive: bool = False,
              seed: int | None = None,
              ) -> list[WeightedCandidateSet]:
    rule = abcrules.Rule(rule_id)

    if rule.is_randomized:
        result = rule.compute(
            profile= profile,
            committeesize= committee_size,
            max_num_of_committees = 1000 if not exhaustive else None,
            exhaustive = exhaustive,
            randomziation_seed = seed
        )
        return result # type: ignore
    else :
        result = rule.compute(
            profile= profile,
            committeesize= committee_size,
            max_num_of_committees = 1000,
            resolute = False,
        )
        weighted_result: list[WeightedCandidateSet] = [WeightedCandidateSet(candidateSet=committee, weight=Fraction(1)) for committee in result]
        return weighted_result
    

