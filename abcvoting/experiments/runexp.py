from abcvoting.preferences import Profile, Voter
from prefsampling.approval import impartial
from abcvoting import abcrules, misc


def genProfile(num_voters, num_candidates):
    votes =  impartial(num_voters=num_voters,num_candidates=num_candidates,p=.5)
    profile = Profile(num_candidates)
    profile.add_voters(votes)
    return profile

def genResult(profile, committee_size, rule_id):
    rule = abcrules.Rule(rule_id)

    return rule.compute(
        profile= profile,
        committeesize= committee_size,
        max_num_of_committees = 1000# None if rule.exaustive_possible else 1000,
        #exaustive = rule.exaustive_possible,
    )
    

