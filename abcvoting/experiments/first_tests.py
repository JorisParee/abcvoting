from abcvoting.preferences import Profile, Voter
from prefsampling.approval import impartial
from abcvoting import abcrules, misc


votes =  impartial(100,10,.5)

profile = Profile(10)
profile.add_voters(votes)

result = abcrules.compute(
    rule_id= "randomized-softmax-equal-shares",
    profile= profile,
    committeesize= 3,
    max_num_of_committees = 1000,
)

print("nr of committees:", len(result))

