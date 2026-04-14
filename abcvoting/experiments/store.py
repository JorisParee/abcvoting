from datetime import datetime
from abcvoting.experiments.creation import genProfile, genResult
import math
import matplotlib.pyplot as plt
import numpy as np
from abcvoting.preferences import Profile, Voter
from abcvoting.experiments.properties import EJRplus_fraction, fractionalCommittee, orderd_fractional_committee, profileCandidateApprovalFractions, priceable_fraction, shannon_entropy
import abcvoting.abcrules
from abcvoting.experiments.plot import visualize_approval_profile, plot_single_rule_barchart, plot_grouped_rules_barchart, plot_fractional_committee
import time
import abcvoting.experiments.properties as experiment_properties
import random
from abcvoting.randomized import WeightedCandidateSet
from abcvoting import misc

from abcvoting.experiments.properties import normalizeLottery, orderd_fractional_committee

import json
import os
from fractions import Fraction

default_filename = "experiment_results.json"
result_array_name = "runs"
input_array_name = "seedings"


def serialize_profile(profile):
    """Convert a Profile object to a JSON-serializable dict."""
    return {
        "num_cand": profile.num_cand,
        "cand_names": profile.cand_names,
        "voters": [
            {
                "approved": list(voter.approved),
                "weight": str(voter.weight)  # Convert Fraction to string
            }
            for voter in profile
        ]
    }


def deserialize_profile(data) -> Profile:
    """Convert a dict back to a Profile object."""
    profile = Profile(num_cand=data["num_cand"], cand_names=data["cand_names"])
    for voter_data in data["voters"]:
        weight = Fraction(voter_data["weight"]) if voter_data["weight"] != "1" else 1
        profile.add_voter(Voter(voter_data["approved"], weight=weight))
    return profile


def serialize_weighted_candidate_set(wcs):
    """Convert a WeightedCandidateSet to a JSON-serializable dict."""
    return {
        "candidateSet": list(wcs.candidateSet),
        "weight": misc.safe_str(wcs.weight)  # Convert Fraction to string
    }


def deserialize_weighted_candidate_set(data):
    """Convert a dict back to a WeightedCandidateSet."""
    return WeightedCandidateSet(
        misc.CandidateSet(data["candidateSet"]),
        Fraction(data["weight"])
    )


def serialize_weighted_candidate_sets_list(wcs_list):
    """Convert a list of WeightedCandidateSet to JSON-serializable list of dicts."""
    return [serialize_weighted_candidate_set(wcs) for wcs in wcs_list]


def deserialize_weighted_candidate_sets_list(data):
    """Convert a list of dicts back to a list of WeightedCandidateSet."""
    return [deserialize_weighted_candidate_set(item) for item in data]


def init_file(filename):
    if not os.path.exists(filename):
        with open(filename, "w") as f:
            json.dump({}, f)

def load_file(filename):
    init_file(filename)
    with open(filename, "r") as f:
        data = json.load(f, cls=misc.CustomDecoder)
    return data

def save_to_file(filename, data):
    init_file(filename)
    with open(filename, "w") as f:
        json.dump(data, f, indent=4, cls=misc.CustomEndoder)

#--------------------------------------------------

def gen_input_and_save(num_voters: int,
                       num_candidates: int,
                       gen_algorithm: str,
                       seed: int| None = None,
                       filename: str = default_filename):
    
    if seed == None:
        seed = random.randint(0, 1000000)

    input = genProfile(num_voters=num_voters,
                       num_candidates=num_candidates,
                       type=gen_algorithm,
                       seed=seed)
    
    return save_input(input=input, 
               profile_gen_seed=seed, 
               gen_algorithm=gen_algorithm,
               filename=filename)

def save_input(input: Profile, 
               profile_gen_seed: int,
               gen_algorithm: str,
               filename: str = default_filename):
    input_params_object = {
        
        "profile_gen_algorithm": gen_algorithm,
        "profile_num_candidates": len(input.candidates),
        "profile_num_voters": len(input),
        }    
    input_params_name = f"profile_alg{gen_algorithm}cand{len(input.candidates)}_voters{len(input)}"

    seeded_input_object = {
        "profile_gen_seed": profile_gen_seed,
        "profile": serialize_profile(input),
        "saved_at": datetime.now().isoformat(),
    }
    seeded_input_name = f"seed{profile_gen_seed}"
    
    
    init_file(filename)

    data = load_file(filename)
    if input_params_name not in data:
        data[input_params_name] = input_params_object
    if input_array_name not in data[input_params_name]:
        data[input_params_name][input_array_name] = {}

    if seeded_input_name in data[input_params_name][input_array_name]:
        print(f"Input with name {seeded_input_name} already exists in file {filename}. Overwriting.")
    data[input_params_name][input_array_name][seeded_input_name] = seeded_input_object
    save_to_file(filename, data)
    return input_params_name, seeded_input_name

def run_algorithm_and_save(input_name: str,
                           alg: str,
                           comm_size: int,
                           input_seed_name: str,
                           seed: int|None = None,
                           exhaustive: bool = True,
                           filename: str = default_filename,
):
    if seed == None:
        seed = random.randint(0, 1000000)
    
    profile: Profile = load_profile(profile_id=input_name, seed_id=input_seed_name, filename=filename)
    
    result: list[WeightedCandidateSet] = genResult(profile=profile, 
                    committee_size=comm_size, 
                    rule_id=alg, 
                    seed=seed,
                    exhaustive=exhaustive)


    return save_result(result=result,
                algorithm_seed=seed,
                algorithm_name=alg,
                comm_size=comm_size,
                exhaustive=exhaustive,
                profile_id=input_name,
                profile_seed_id=input_seed_name,
                filename=filename)

def run_algorithm_for_all_seeds_and_save(input_name: str,
                           alg: str,
                           comm_size: int,
                           input_seed_name_array: list[str] | None,
                           seed: int|None = None,
                           exhaustive: bool = True,
                           filename: str = default_filename,
):
    
    data = load_file(filename)
    if input_name not in data:
        raise ValueError(f"Profile with id {input_name} not found in file {filename}.")
    if input_array_name not in data[input_name]:
        raise ValueError(f"No inputs found for profile {input_name} in file {filename}.")
    
    if seed == None:
        seed = random.randint(0, 1000000)

    if input_seed_name_array is None:
        input_seed_name_array = list(data[input_name][input_array_name].keys())
    
    run_list = []
    for input_seed_name in input_seed_name_array:
        profile: Profile = load_profile(profile_id=input_name, seed_id=input_seed_name, filename=filename)
        
        result: list[WeightedCandidateSet] = genResult(profile=profile, 
                        committee_size=comm_size, 
                        rule_id=alg, 
                        seed=seed,
                        exhaustive=exhaustive)


        run_list.append(save_result(result=result,
                    algorithm_seed=seed,
                    algorithm_name=alg,
                    comm_size=comm_size,
                    exhaustive=exhaustive,
                    profile_id=input_name,
                    profile_seed_id=input_seed_name,
                    filename=filename))
    return run_list

    
def save_result(result: list[WeightedCandidateSet], 
                algorithm_seed: int,
                algorithm_name: str,
                comm_size: int,
                exhaustive: bool,
                profile_id: str,
                profile_seed_id: str,
                filename: str = default_filename):

    result_name = f"result_alg{algorithm_name}_comm{comm_size}_seed{algorithm_seed}_exhaustive{exhaustive}"

    result_object = {
        "algorithm_seed": algorithm_seed,
        "algorithm_name": algorithm_name,
        "committee_size": comm_size,
        "exhaustive": exhaustive,
        "saved_at": datetime.now().isoformat(),
        "lottery": serialize_weighted_candidate_sets_list(result)
    }

    init_file(filename)


    data = load_file(filename)
    if profile_id not in data:
        print(f"Profile with id {profile_id} not found in file {filename}.")
        return
    if input_array_name not in data[profile_id]:
        print(f"No inputs found for profile {profile_id} in file {filename}.")
        return
    if profile_seed_id not in data[profile_id][input_array_name]:
        print(f"No inputs with seed_id {profile_seed_id} found for profile {profile_id} in file {filename}.")
        return
    if result_array_name not in data[profile_id][input_array_name][profile_seed_id]:
        data[profile_id][input_array_name][profile_seed_id][result_array_name] = {}
    if result_name in data[profile_id][input_array_name][profile_seed_id][result_array_name]:
        print(f"Result with name {result_name} already exists for profile {profile_id} in file {filename}. Overwriting.")
    data[profile_id][input_array_name][profile_seed_id][result_array_name][result_name] = result_object
    save_to_file(filename, data)
    return result_name

    
def gen_result_properties_and_save(profile_id: str,
                                   profile_seed_id: str,
                                   run_str:str,
                                   filename: str = default_filename):

    profile = load_profile(profile_id=profile_id, seed_id=profile_seed_id, filename=filename)
    result = load_result(profile_id=profile_id, seed_id=profile_seed_id, result_name=run_str, filename=filename)

    fractional_committee = fractionalCommittee(profile, result)
    ordered_fractional_committee = orderd_fractional_committee(profile, result)

    EJR_plus_fraction_value = EJRplus_fraction(result, profile)
    priceable_fraction_value = priceable_fraction(result, profile)
    shannon_entropy_value = shannon_entropy(result)

    result_properties = {
        "saved_at": datetime.now().isoformat(),
        #"fractional_committee": fractional_committee,
        "ordered_fractional_committee": ordered_fractional_committee,
        "EJR_plus_fraction": EJR_plus_fraction_value,
        "priceable_fraction": priceable_fraction_value,
        "shannon_entropy": shannon_entropy_value
    }
    return save_result_properties(result_properties=result_properties,
                           profile_str=profile_id,
                            profile_seed_id=profile_seed_id,
                           run_str=run_str,
                           filename=filename)

def save_result_properties(result_properties: dict,
                           profile_str: str,
                           profile_seed_id: str,
                           run_str: str,
                           filename: str = default_filename):

    init_file(filename)
    data = load_file(filename)
    if profile_str not in data:
        print(f"Profile with id {profile_str} not found in file {filename}.")
        return False
    if input_array_name not in data[profile_str]:
        print(f"No inputs found for profile {profile_str} in file {filename}.")
        return False
    if profile_seed_id not in data[profile_str][input_array_name]:
        print(f"No inputs with seed_id {profile_seed_id} found for profile {profile_str} in file {filename}.")
        return False
    if run_str not in data[profile_str][input_array_name][profile_seed_id][result_array_name]:
        print(f"Run with id {run_str} not found for profile {profile_str} in file {filename}.")
        return False
    data[profile_str][input_array_name][profile_seed_id][result_array_name]["properties"] = result_properties
    save_to_file(filename, data)
    return True


#--------------------------------------------------


def load_profile(profile_id: str, seed_id: str, filename: str = default_filename) -> Profile:
    """Load a profile from the file."""
    data = load_file(filename)
    if profile_id not in data:
        raise ValueError(f"Profile with id {profile_id} not found in file {filename}.")
    if seed_id not in data[profile_id][input_array_name]:
        raise ValueError(f"No inputs with seed_id {seed_id} found for profile {profile_id} in file {filename}.")
    return deserialize_profile(data[profile_id][input_array_name][seed_id]["profile"])


def load_result(profile_id: str, seed_id: str, result_name: str, filename: str = default_filename):
    """Load a result (list of WeightedCandidateSet) from the file."""
    data = load_file(filename)
    if profile_id not in data:
        raise ValueError(f"Profile with id {profile_id} not found in file {filename}.")
    if seed_id not in data[profile_id][input_array_name]:
        raise ValueError(f"No inputs with seed_id {seed_id} found for profile {profile_id} in file {filename}.")
    if result_array_name not in data[profile_id][input_array_name][seed_id]:
        raise ValueError(f"No results found for profile {profile_id} in file {filename}.")
    if result_name not in data[profile_id][input_array_name][seed_id][result_array_name]:
        raise ValueError(f"Result with name {result_name} not found for profile {profile_id} in file {filename}.")
    return deserialize_weighted_candidate_sets_list(data[profile_id][input_array_name][seed_id][result_array_name][result_name]["lottery"])

def load_result_with_properties(profile_id: str, seed_id: str, result_name: str, filename: str = default_filename):
    """Load a result along with its properties from the file."""
    data = load_file(filename)
    if profile_id not in data:
        raise ValueError(f"Profile with id {profile_id} not found in file {filename}.")
    if seed_id not in data[profile_id][input_array_name]:
        raise ValueError(f"No inputs with seed_id {seed_id} found for profile {profile_id} in file {filename}.")
    if result_array_name not in data[profile_id][input_array_name][seed_id]:
        raise ValueError(f"No results found for profile {profile_id} in file {filename}.")
    if result_name not in data[profile_id][input_array_name][seed_id][result_array_name]:
        raise ValueError(f"Result with name {result_name} not found for profile {profile_id} in file {filename}.")
    
    result_data = data[profile_id][result_array_name][result_name]
    result = deserialize_weighted_candidate_sets_list(result_data["lottery"])
    properties = result_data.get("properties", None)
    return result, properties

def get_profile_list(filename: str = default_filename):
    """Get a list of all profile ids stored in the file."""
    data = load_file(filename)
    return list(data.keys())

def get_input_seeds_list(profile_id: str, filename: str = default_filename):
    """Get a list of all input seed names for a given profile id."""
    data = load_file(filename)
    if profile_id not in data:
        raise ValueError(f"Profile with id {profile_id} not found in file {filename}.")
    if input_array_name not in data[profile_id]:
        return []
    return list(data[profile_id][input_array_name].keys())

def get_runs_list(profile_id: str, seed_id: str, filename: str = default_filename):
    """Get a list of all run names for a given profile id."""
    data = load_file(filename)
    if profile_id not in data:
        raise ValueError(f"Profile with id {profile_id} not found in file {filename}.")
    if seed_id not in data[profile_id][input_array_name]:
        raise ValueError(f"No inputs with seed_id {seed_id} found for profile {profile_id} in file {filename}.")
    if result_array_name not in data[profile_id][input_array_name][seed_id]:
        return []
    return list(data[profile_id][result_array_name].keys())
