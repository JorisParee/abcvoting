from abcvoting import abcrules, misc
from abcvoting.preferences import Profile, Voter
from abcvoting.randomized import WeightedCandidateSet, str_sets_of_weighted_committees
from itertools import combinations
import time

def printRed(x):
    return print(f"\033[91m{x}\033[0m")
def printGreen(x):
    return print(f"\033[92m{x}\033[0m")

MES_id = "randomized-softmax-equal-shares"
seq_phragmen_id = "randomized-softmax-sequential-phragmen"
gjcr_id = "randomized-softmax-gjcr"


all_tests = {}
profiles = {}

test_name = "1 candidate 1 of 1 approval"
profile = Profile(1)
profiles[test_name] = profile
approval_sets = [{0}]
profiles[test_name].add_voters(approval_sets)
all_tests[test_name] = {
    "committee_size": 1,
    "rules": {
        MES_id: [{0}],
        seq_phragmen_id: [{0}],
        gjcr_id: [{0}],
    }
}


test_name = "1 candidates 5 of 5 approvals"
profile = Profile(1)
profiles[test_name] = profile
approval_sets = [{0}, {0}, {0}, {0}, {0}]
profiles[test_name].add_voters(approval_sets)
all_tests[test_name] = {
    "committee_size": 1,
    "rules": {
        MES_id: [{0}],
        seq_phragmen_id: [{0}],
        gjcr_id: [{0}],
    }
}

test_name = "1 candidates 1 of 5 approvals"
profile = Profile(1)
profiles[test_name] = profile
approval_sets = [{0}, {}, {}, {}, {}]
profiles[test_name].add_voters(approval_sets)
all_tests[test_name] = {
    "committee_size": 1,
    "rules": {
        MES_id: [{}],
        seq_phragmen_id: [{0}],
        gjcr_id: [{}],
    }
}


test_name = "2 candidates 5 of 5 approvals"
profile = Profile(2)
profiles[test_name] = profile
approval_sets = [{0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}]
profiles[test_name].add_voters(approval_sets)
all_tests[test_name] = {
    "committee_size": 2,
    "rules": {
        MES_id: [{0, 1}],
        seq_phragmen_id: [{0, 1}],
        gjcr_id: [{0, 1}],
    }
}



test_name = "3 candidates 1 full approval two divided, k = 2"
profile = Profile(3)
profiles[test_name] = profile
approval_sets = [{0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 2}, {0, 2}, {0, 2}, {0, 2}, {0, 2}]
profiles[test_name].add_voters(approval_sets)
all_tests[test_name] = {
    "committee_size": 2,
    "rules": {
        MES_id: [{0, 1}, {0, 2}],
        seq_phragmen_id: [{0, 1}, {0, 2}],
        gjcr_id: [{0, 1}, {0, 2}],
    }
}

test_name = "3 candidates 1 full approval 2 medium and divided, k = 2"
profile = Profile(3)
profiles[test_name] = profile
approval_sets = [{0, 1}, {0, 1}, {0, 1}, {0, 1}, {0}, {0}, {0, 2}, {0, 2}, {0, 2}, {0, 2}]
profiles[test_name].add_voters(approval_sets)
all_tests[test_name] = {
    "committee_size": 2,
    "rules": {
        MES_id: [{0}],
        seq_phragmen_id: [{0, 1}, {0, 2}],
        gjcr_id: [{0}, {0, 1}, {0, 2}],
    }
}

test_name = "3 candidates 1 full approval 2 small and divided, k = 2"
profile = Profile(3)
profiles[test_name] = profile
approval_sets = [{0, 1}, {0, 1}, {0}, {0}, {0}, {0}, {0}, {0}, {0, 2}, {0, 2}]
profiles[test_name].add_voters(approval_sets)
all_tests[test_name] = {
    "committee_size": 2,
    "rules": {
        MES_id: [{0}],
        seq_phragmen_id: [{0, 1}, {0, 2}],
        gjcr_id: [{0}],
    }
}

test_name = "3 candidates 1 full approval two divided, k = 3"
profile = Profile(3)
profiles[test_name] = profile
approval_sets = [{0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 2}, {0, 2}, {0, 2}, {0, 2}, {0, 2}]
profiles[test_name].add_voters(approval_sets)
all_tests[test_name] = {
    "committee_size": 3,
    "rules": {
        MES_id: [{0, 1, 2}],
        seq_phragmen_id: [{0, 1, 2}],
        gjcr_id: [{0, 1, 2}],
    }
}

test_name = "2 candidates 1 full and 1 almost full, k = 1"
profile = Profile(3)
profiles[test_name] = profile
approval_sets = [{0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0}]
profiles[test_name].add_voters(approval_sets)
all_tests[test_name] = {
    "committee_size": 1,
    "rules": {
        MES_id: [{0}],
        seq_phragmen_id: [{0}],
        gjcr_id: [{0}, {1}],
    }
}

test_name = "2 candidates almost full, k = 1"
profile = Profile(3)
profiles[test_name] = profile
approval_sets = [{0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {1}, {0}]
profiles[test_name].add_voters(approval_sets)
all_tests[test_name] = {
    "committee_size": 1,
    "rules": {
        MES_id: [{}],
        seq_phragmen_id: [{0}, {1}],
        gjcr_id: [{0}, {1}],
    }
}


test_name = "2 candidates almost full, k = 2"
profile = Profile(3)
profiles[test_name] = profile
approval_sets = [{0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {1}, {0}]
profiles[test_name].add_voters(approval_sets)
all_tests[test_name] = {
    "committee_size": 2,
    "rules": {
        MES_id: [{0, 1}],
        seq_phragmen_id: [{0, 1}],
        gjcr_id: [{0, 1}],
    }
}



def test_randomized_rules():
    all_passed = True

    for test_name, test in all_tests.items():
        profile = profiles[test_name]
        committee_size = test["committee_size"]
        exhaustive = test.get("exhaustive", True)
        resolute = test.get("resolute", False)
        has_weights = test.get("has_weights", False)
        nr_of_committees = test.get("nr_of_committees", None)

        print(f"\n Running test: {test_name}")
        
        for rule_id, expected_result in test["rules"].items():
            start_time = time.time()
            result: list[WeightedCandidateSet] | WeightedCandidateSet = abcrules.compute(# type: ignore
                rule_id=rule_id,
                profile=profile,
                committeesize=committee_size,
                resolute=resolute,
                exhaustive=exhaustive,
                max_num_of_committees=nr_of_committees,
            )# type: ignore

            end_time = time.time()
            duration = end_time - start_time
            print(f"\n Computed rule: {rule_id}, Time taken: {duration:.4f} seconds")

            if resolute:
                result: WeightedCandidateSet = result # type: ignore
                if result not in expected_result:
                    printRed(f"Test failed for rule {rule_id}.")
                    print(f"Expected one of {expected_result}, got {result}")
                    all_passed = False
                else:
                    print(f"Test passed for rule {rule_id}. Result: {result}")
            else: 
                result: list[WeightedCandidateSet] = result # type: ignore

                if has_weights:
                    expected_sets = [misc.CandidateSet(committee) for committee, weight in expected_result]
                    expected_weights = [weight for committee, weight in expected_result]
                    result_weights = [weightedCandidateSet.weight for weightedCandidateSet in result]
                else:
                    expected_sets = [misc.CandidateSet(committee) for committee in expected_result]
                result_sets = [weightedCandidateSet.candidateSet for weightedCandidateSet in result]
                
                test_passed = True
                if not all(any(r == e for e in expected_sets) for r in result_sets):
                    printRed(f"Test failed for rule {rule_id}.")
                    print(f"Results that were not in expected sets. Result sets {result_sets}, expected sets {expected_sets}")
                    unexpected = [r for r in result_sets if all(r != e for e in expected_sets)]
                    print(f"Unexpected sets: {unexpected}")
                    all_passed = False
                    test_passed = False
                if exhaustive and not all(any(r == e for r in result_sets) for e in expected_sets):
                    printRed(f"Test failed for rule {rule_id}.")
                    print(f"Missing expected committees. Expected sets {expected_sets}, got {result_sets}")
                    missing = [e for e in expected_sets if all(r != e for r in result_sets)]
                    print(f"Missing sets: {missing}")
                    all_passed = False
                    test_passed = False

                if has_weights:
                    result_dict = {frozenset(committee): weight for committee, weight in result}
                    expected_dict = {frozenset(committee): weight for committee, weight in expected_result}
                    if result_dict != expected_dict:
                        printRed(f"Test failed for rule {rule_id}.")
                        print(f"Weights differ between committees. Expected weighted committees {expected_dict}, got {result_dict}")
                        all_passed = False
                        test_passed = False
                    else:
                        print(f"Test passed for rule {rule_id}. Result weighted committees: {result_dict}")


                if test_passed:
                    print(f"Test passed for rule {rule_id}. Result sets: {result_sets}")


    if not all_passed:
        printRed("Some tests failed in randomized rules.")
        #raise AssertionError("Some tests failed in randomized rules.")
    else:
        printGreen("All tests passed in randomized rules.")
    return all_passed


test_randomized_rules()
