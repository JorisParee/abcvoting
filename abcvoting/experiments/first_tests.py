from abcvoting.preferences import Profile, Voter
from prefsampling.approval import impartial
from abcvoting import abcrules
from abcvoting.experiments import store as store



models = [
    {
        "type": "impartial",
        "num_voters": 40,
        "num_candidates": 10,        
    },
    # {
    #     "type": "euclidean-2D",
    #     "num_voters":500,
    #     "num_candidates": 20,        
    # },
    {
        "type": "euclidean-2D",
        "num_voters": 40,
        "num_candidates": 10,
        "committee_sizes": [5,6]        
    },
]

default_algorithms = [
    "randomized-softmax-equal-shares",
    "randomized-softmax-sequential-phragmen",
    "randomized-softmax-gjcr",
]#abcrules.RANDOMIZED_RULE_IDS
default_committee_sizes = [6]

file_name = "testfile_1.json"


for model in models:
    print(f"Running model: {model}")
    input_name, input_seed_name = store.gen_input_and_save(gen_algorithm=model["type"],
                            num_voters=model["num_voters"],
                            num_candidates=model["num_candidates"],
                            filename=file_name)
    algs = model.get("algorithms", default_algorithms)
    comm_sizes = model.get("committee_sizes", default_committee_sizes)
    for alg in algs:
        for comm_size in comm_sizes:
            print(f"Running algorithm {alg} with committee size {comm_size} on model {model}")
            run_name = store.run_algorithm_and_save(input_name=input_name,
                                            input_seed_name=input_seed_name,
                                            alg=alg,
                                            comm_size=comm_size,
                                            filename=file_name)
            print(f"Finished running algorithm {alg} with committee size {comm_size} on model {model}. Result name: {run_name}")    
            if run_name is None:
                print(f"Error: run name is None for algorithm {alg} with committee size {comm_size} on model {model}. Skipping.")
                continue
            success = store.gen_result_properties_and_save(profile_id=input_name,
                                        profile_seed_id=input_seed_name,
                                        run_str=run_name,
                                        filename=file_name,)
            if success:
                print(f"Finished generating result properties for algorithm {alg} with committee size {comm_size} on model {model}. Result name: {run_name}")


    
    
