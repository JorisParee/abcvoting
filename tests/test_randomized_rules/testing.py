from abcvoting import abcrules, misc
from abcvoting.preferences import Profile, Voter
from abcvoting.randomized import str_sets_of_weighted_committees
from itertools import combinations

rule_id = "randomized-softmax-gjcr"


#4 only once approved, to little to get chosen
approval_sets4 = [{0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3, 4}]
profile4 = Profile(5)
profile4.add_voters(approval_sets4)
committee_size4 = 4
expectedResult5 = {
    rule_id:  [{0, 1, 2, 3}],
}

result5 = abcrules.compute(
    rule_id= rule_id, 
    profile= profile4, 
    committeesize= 3,
    exaustive = True,
    max_num_of_committees = None)
print(str_sets_of_weighted_committees(result5))
