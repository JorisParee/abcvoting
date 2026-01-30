from abcvoting import abcrules, misc
from abcvoting.preferences import Profile, Voter
from abcvoting.randomized import str_sets_of_weighted_committees
from itertools import combinations

rule_id = "randomized-softmax-gjcr"

approval_sets1 = [{0, 1}, {0, 1}]
profile1 = Profile(2)
profile1.add_voters(approval_sets1)
committee_size1 = 1
expectedResult1 = {
    rule_id: [{0}, {1}],
}

result1 = abcrules.compute(
    rule_id= rule_id, 
    profile= profile1, 
    committeesize= committee_size1,
    #result=expectedResult1[rule_id],
    resolute = False,
    randomziation_seed = 0,
    max_num_of_committees = 1000)

print("test1")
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




approval_sets3 = [{0, 1, 2, 3, 4}, {0, 1, 2, 3, 4}, {0, 1, 2, 3, 4}, {0, 1, 2, 3, 4}, {0, 1, 2, 3, 4}]
profile3 = Profile(5)
profile3.add_voters(approval_sets3)
committee_size3 = 3
expectedResult3 = {
    rule_id:  [
                set(committee)
                for committee in combinations(profile3.candidates, committee_size3)
            ],
}


result3 = abcrules.compute(
    rule_id= rule_id, 
    profile= profile3, 
    committeesize= committee_size3,
    #result=expectedResult1[rule_id],
    resolute = False,
    randomziation_seed = 0,
    max_num_of_committees = 1000)

print("test3")
print(str_sets_of_weighted_committees(result3))

result4 = abcrules.compute(
    rule_id= rule_id, 
    profile= profile3, 
    committeesize= committee_size3,
    #result=expectedResult1[rule_id],
    resolute = True,
    max_num_of_committees = None)

if (result4 not in expectedResult3[rule_id]):
    print("Test 4 failed")
    print(result4)
else:
    print("Test 4 passed")
    print(result4)



#4 only once approved, to little to get chosen
approval_sets4 = [{0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3, 4}]
profile4 = Profile(5)
profile4.add_voters(approval_sets4)
committee_size4 = 4
expectedResult5 = {
    rule_id:  [{0, 1, 2, 3}],
}

result4 = abcrules.compute(
    rule_id= rule_id, 
    profile= profile4, 
    committeesize= committee_size4,
    #result=expectedResult1[rule_id],
    resolute = False,
    randomziation_seed = 0,
    max_num_of_committees = 1000)

print("\n test5")
print(str_sets_of_weighted_committees(result4))

result5 = abcrules.compute(
    rule_id= rule_id, 
    profile= profile4, 
    committeesize= committee_size4,
    #result=expectedResult1[rule_id],
    resolute = True,
    max_num_of_committees = None)

if (result5 not in expectedResult5[rule_id]):
    print("Test 6 failed")
    print(result5)
else:
    print("Test 6 passed")
    print(result5)

result5 = abcrules.compute(
    rule_id= rule_id, 
    profile= profile4, 
    committeesize= 3,
    exaustive = True,
    max_num_of_committees = None)
print(str_sets_of_weighted_committees(result5))
