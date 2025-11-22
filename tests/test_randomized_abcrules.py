from abcvoting import abcrules, misc
from abcvoting.preferences import Profile, Voter
from abcvoting.randomized import str_sets_of_weighted_committees



approval_sets1 = [{0}, {1}]
profile1 = Profile(2)
profile1.add_voters(approval_sets1)
committee_size1 = 1
expectedResult1 = {
    "randomized-softmax-equal-shares": [{0}, {1}],
}

rule_id = "randomized-softmax-equal-shares"
result1 = abcrules.compute(
    rule_id= rule_id, 
    profile= profile1, 
    committeesize= committee_size1,
    #result=expectedResult1[rule_id],
    resolute = False,
    max_num_of_committees = 3)

print(str_sets_of_weighted_committees(result1))

result2 = abcrules.compute(
    rule_id= rule_id, 
    profile= profile1, 
    committeesize= committee_size1,
    #result=expectedResult1[rule_id],
    resolute = True,
    max_num_of_committees = None)

if (result2 not in expectedResult1[rule_id]):
    print("Test 2failed")
    print(result2)
else:
    print("Test 2 passed")
    print(result2)