from fractions import Fraction
from typing import Optional
from abcvoting.experiments.euclidean_creation import Point, gen_asymetric_distinct_gaussians_profile, gen_overlapping_squares_profile, gen_profile_asymatric_gausian, gen_uniform_square_profile
from abcvoting.preferences import Profile, Voter
from prefsampling.approval import disjoint_resampling, impartial, euclidean_threshold, resampling
from prefsampling.core.euclidean import EuclideanSpace
from abcvoting import abcrules, misc
from abcvoting.randomized import WeightedCandidateSet

euclidean_models =["asymetric-gausian", "uniform-square", "overlapping-squares", "uniform-square20", "overlapping-squares20", "asymetric-distinct-gaussians"]

def genEuclideanProfile(num_voters, 
                        num_candidates, 
                        seed: Optional[int] = None, 
                        type: str = "asymetric-gausian") -> tuple[Profile, tuple[list[tuple[int, Point]], list[tuple[int, Point]]]]:
    
    if type == "asymetric-gausian":
        return gen_profile_asymatric_gausian(num_voters=num_voters, 
                                             num_candidates=num_candidates, 
                                             seed=seed,
                                             )
    elif type == "uniform-square":
        return gen_uniform_square_profile(num_voters=num_voters, 
                                             num_candidates=num_candidates, 
                                             seed=seed,
                                             )
    elif type == "overlapping-squares":
        return gen_overlapping_squares_profile(num_voters=num_voters, 
                                             num_candidates=num_candidates, 
                                             seed=seed,
                                             )
    elif type == "uniform-square20":
        return gen_uniform_square_profile(num_voters=num_voters, 
                                             num_candidates=num_candidates, 
                                             seed=seed,
                                             r=2.38,
                                             )
    elif type == "overlapping-squares20":
        return gen_overlapping_squares_profile(num_voters=num_voters, 
                                             num_candidates=num_candidates, 
                                             seed=seed,
                                             r=2.38
                                             )
    elif type == "asymetric-distinct-gaussians":
        return gen_asymetric_distinct_gaussians_profile(num_voters=num_voters, 
                                             num_candidates=num_candidates, 
                                             seed=seed,
                                             )
    
    else:
        raise ValueError(f"Unknown euclidean profile type: {type}")



def genProfile(num_voters, 
               num_candidates, 
               seed: Optional[int] = None, 
               type = "asymetric-gausian") -> Profile:
    profile = Profile(num_candidates)

    if "impartial" in type:
        votes =  impartial(num_voters=num_voters,
                           num_candidates=num_candidates,
                           p=.4,
                           seed=seed # type: ignore
                           )
        profile.add_voters(votes)
        return profile
    if "disjoint-resampling" in type:
        votes = disjoint_resampling(num_voters=num_voters,
                           num_candidates=num_candidates,
                           phi=.5,
                           rel_size_central_vote=.4,
                           num_central_votes=2,
                           seed=seed # type: ignore
                           )
        profile.add_voters(votes)
        return profile
    if "resampling" in type:
        votes = resampling(num_voters=num_voters,
                           num_candidates=num_candidates,
                           phi=.5,
                           rel_size_central_vote=.4,
                           seed=seed # type: ignore
                           )
        profile.add_voters(votes)
        return profile
    
    return genEuclideanProfile(num_voters=num_voters, 
                              num_candidates=num_candidates, 
                              seed=seed, 
                              type=type)[0]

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
        weighted_result: list[WeightedCandidateSet] = [WeightedCandidateSet(candidateSet=committee, weight=Fraction(1))  # type: ignore
                                                       for committee in result]
        return weighted_result
    

