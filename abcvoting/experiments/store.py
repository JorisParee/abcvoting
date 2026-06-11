"""
Store and retrieve experiment results with full type support.

This module manages persistence of voting experiments using JSON files with strong typing.
It provides functions to save and load profiles, algorithm results, and their properties,
with proper type hints and serialization support.
"""

from dataclasses import dataclass, field
from datetime import datetime
from math import ceil
import time
from typing import TypedDict, NotRequired, Optional, cast
from fractions import Fraction
import json
import os
import random

from abcvoting.experiments.creation import genEuclideanProfile, genProfile, genResult, euclidean_models
from abcvoting.experiments.euclidean_creation import Point
from abcvoting.experiments.euclidean_creation import Point
from abcvoting.experiments.properties import (
    EJRplus_fraction,
    averager_committee_size,
    expected_PAV_score,
    fractionalCommittee,
    orderd_fractional_committee,
    priceable_fraction,
    profileLindahlEqualibrium,
    shannon_entropy,
)
from abcvoting.preferences import Profile, Voter
from abcvoting.randomized import Candidate, WeightedCandidateSet
from abcvoting import misc

# ============================================================================
# Constants
# ============================================================================

DEFAULT_FILENAME = "experiment_results.json"
DEFAULT_FOLDER= "experiments/experiment_data/"
INPUT_SEEDINGS_KEY = "seedings"  # JSON key for seeded inputs
ALGORITHM_RESULTS_KEY = "algorithm_runs"  # JSON key for algorithm results

# ============================================================================
# Type Definitions - TypedDict for JSON Serialization
# ============================================================================


class VoterRecord(TypedDict):
    """Serialized representation of a voter inside a saved profile."""

    approved: list[int]
    weight: str


class SerializedProfileRecord(TypedDict):
    """Serialized representation of a Profile for JSON storage."""

    num_cand: int
    cand_names: list[str]
    voters: list[VoterRecord]


class WeightedCandidateSetRecord(TypedDict):
    """Serialized representation of a WeightedCandidateSet for JSON storage."""

    candidateSet: list[int]
    weight: str  # Fraction stored as string for JSON compatibility


class ResultPropertiesRecord(TypedDict, total=False):
    """
    Properties computed for an algorithm result.
    
    Uses total=False to allow extensibility - new properties can be added to the dict
    without updating this definition. This ensures backward compatibility when extending
    with new metrics.
    """

    saved_at: str
    ordered_fractional_committee: list[tuple[Candidate, Fraction]]
    EJR_plus_fraction: Fraction
    priceable_fraction: Fraction
    shannon_entropy: float
    expected_PAV: float
    expected_comm_size: Fraction


class FractionalCommitteeRecord(TypedDict):
    """Serialized representation of a portioning-rule fractional committee."""

    saved_at: str
    committee_size: int
    committee: list[tuple[Candidate, str]]


class CommitteeSizeRecord(TypedDict, total=False):
    """Bucket for a single committee size under a seeded input."""

    committee_size: int
    algorithm_runs: AlgorithmResultsDict
    portioning_runs: dict[str, FractionalCommitteeRecord]


AlgorithmResultsDict = dict[str, "AlgorithmResultRecord"]
AlgorithmResultsByCommitteeSize = dict[str, CommitteeSizeRecord]
InputSeedingsDict = dict[str, "InputSeedingRecord"]
StoredExperimentData = dict[str, "ProfileConfigRecord"]

class AlgorithmResultMetadataRecord(TypedDict):
    """Serialized metadata about an algorithm result for JSON storage."""

    algorithm_seed: int
    algorithm_name: str
    committee_size: int
    exhaustive: bool

class AlgorithmResultRecord(TypedDict):
    """Serialized representation of an algorithm result for JSON storage."""

    metadata: AlgorithmResultMetadataRecord
    lottery: list[WeightedCandidateSetRecord]
    properties: NotRequired[ResultPropertiesRecord]


class InputSeedingRecord(TypedDict):
    """Serialized representation of a seeded input for JSON storage."""

    profile_gen_seed: int
    profile: SerializedProfileRecord
    positions: tuple[list[tuple[int, Point]], list[tuple[int, Point]]]|None
    saved_at: str
    comm_size: AlgorithmResultsByCommitteeSize


class ProfileConfigRecord(TypedDict):
    """Metadata about a profile configuration for JSON storage."""

    profile_gen_algorithm: str
    profile_num_candidates: int
    profile_num_voters: int
    seedings: InputSeedingsDict


# ============================================================================
# Type Definitions - Dataclasses for Runtime Working
# ============================================================================


@dataclass
class ProfileMetadata:
    """Profile configuration metadata for runtime use."""

    gen_algorithm: str
    num_candidates: int
    num_voters: int


@dataclass
class InputSeeding:
    """A seeded input with profile data for runtime use."""

    seed: int
    profile: Profile
    saved_at: datetime
    positions: tuple[list[tuple[int, Point]], list[tuple[int, Point]]]|None


@dataclass
class ResultProperties:
    """
    Properties computed for an algorithm result.
    
    Extensible design: additional properties can be added to the 'extra' dict
    without changing the dataclass definition.
    """

    saved_at: datetime
    ordered_fractional_committee: Optional[list[tuple[Candidate, Fraction]]] = None
    EJR_plus_fraction: Optional[Fraction] = None
    priceable_fraction: Optional[Fraction] = None
    shannon_entropy: Optional[float] = None
    expected_PAV: Optional[float] = None
    expected_comm_size: Optional[Fraction] = None
    extra: dict = field(default_factory=dict)  # For extensibility

@dataclass
class AlgorithmResultMetadata:
    """Metadata about an algorithm result for runtime use."""

    algorithm_seed: int
    algorithm_name: str
    committee_size: int
    exhaustive: bool

@dataclass
class AlgorithmResult:
    """Result from running an algorithm on a seeded input for runtime use."""

    metadata: AlgorithmResultMetadata
    lottery: list[WeightedCandidateSet]
    properties: Optional[ResultProperties] = None


class FractionalCommitteeResult:
    """Serialized representation of a portioning-rule fractional committee."""

    saved_at: str
    committee_size: int
    committee: list[tuple[Candidate, str]]

# ============================================================================
# Serialization / Deserialization Functions
# ============================================================================


def serialize_profile(profile: Profile) -> SerializedProfileRecord:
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


def serialize_weighted_candidate_set(wcs: WeightedCandidateSet) -> WeightedCandidateSetRecord:
    """Convert a WeightedCandidateSet to a JSON-serializable dict."""
    return {
        "candidateSet": list(wcs.candidateSet),
        "weight": misc.safe_str(wcs.weight)  # Convert Fraction to string
    }


def deserialize_weighted_candidate_set(data: WeightedCandidateSetRecord) -> WeightedCandidateSet:
    """Convert a dict back to a WeightedCandidateSet."""
    return WeightedCandidateSet(
        misc.CandidateSet(data["candidateSet"]),
        Fraction(data["weight"])
    )


def serialize_weighted_candidate_sets_list(
    wcs_list: list[WeightedCandidateSet],
) -> list[WeightedCandidateSetRecord]:
    """Convert a list of WeightedCandidateSet to JSON-serializable list of dicts."""
    return [serialize_weighted_candidate_set(wcs) for wcs in wcs_list]


def deserialize_weighted_candidate_sets_list(
    data: list[WeightedCandidateSetRecord],
) -> list[WeightedCandidateSet]:
    """Convert a list of dicts back to a list of WeightedCandidateSet."""
    return [deserialize_weighted_candidate_set(item) for item in data]


def serialize_fractional_committee(
    fractional_committee: list[tuple[Candidate, Fraction]],
) -> list[tuple[Candidate, str]]:
    """Convert a fractional committee to JSON-serializable form."""
    return [(candidate, misc.safe_str(weight)) for candidate, weight in fractional_committee]


def deserialize_fractional_committee(
    data: list[tuple[Candidate, str]],
) -> list[tuple[Candidate, Fraction]]:
    """Convert a JSON-serialized fractional committee back to runtime form."""
    return [(candidate, Fraction(weight)) for candidate, weight in data]


def _get_experiment_folder(filename: str) -> str:
    """Get the folder path for experiment data (creates a folder per experiment file)."""
    return os.path.join(DEFAULT_FOLDER, filename.replace(".json", ""))


def _get_profile_config_file_path(filename: str, profile_config_id: str) -> str:
    """Get the file path for a specific profile config within an experiment folder."""
    folder = _get_experiment_folder(filename)
    return os.path.join(folder, f"{profile_config_id}.json")


def init_file(filename: str) -> None:
    """Initialize experiment folder structure if it doesn't exist."""
    folder = _get_experiment_folder(filename)
    os.makedirs(folder, exist_ok=True)


def _load_profile_config_file(filename: str, profile_config_id: str) -> ProfileConfigRecord | None:
    """Load a single profile config file. Returns None if file doesn't exist."""
    file_path = _get_profile_config_file_path(filename, profile_config_id)
    if not os.path.exists(file_path):
        return None
    with open(file_path, "r") as f:
        return json.load(f, cls=misc.CustomDecoder)


def _save_profile_config_file(filename: str, profile_config_id: str, profile_config: ProfileConfigRecord) -> None:
    """Save a single profile config file."""
    init_file(filename)
    file_path = _get_profile_config_file_path(filename, profile_config_id)
    try:
        with open(file_path, "w") as f:
            json.dump(profile_config, f, cls=misc.CustomEndoder)
    except PermissionError:
        time.sleep(500)
        with open(file_path, "w") as f:
            json.dump(profile_config, f, cls=misc.CustomEndoder)


def load_file(filename: str) -> StoredExperimentData:
    """Load all profile config files from the experiment folder and merge them."""
    init_file(filename)
    folder = _get_experiment_folder(filename)
    data: StoredExperimentData = {}
    
    # Load all .json files from the folder
    if os.path.exists(folder):
        for file in os.listdir(folder):
            if file.endswith(".json"):
                file_path = os.path.join(folder, file)
                try:
                    with open(file_path, "r") as f:
                        profile_config_data = json.load(f, cls=misc.CustomDecoder)
                        # Extract profile_config_id from the filename (remove .json)
                        profile_config_id = file[:-5]  # Remove .json extension
                        data[profile_config_id] = profile_config_data
                except json.JSONDecodeError as e:
                    print(f"Warning: Failed to load {file_path}: {e}")
    
    return cast(StoredExperimentData, data)


def save_to_file(filename: str, data: StoredExperimentData) -> None:
    """Save data to separate files, one per profile config."""
    init_file(filename)
    # Save each profile config to its own file
    for profile_config_id, profile_config_data in data.items():
        _save_profile_config_file(filename, profile_config_id, profile_config_data)


def _get_profile_config(
    data: StoredExperimentData,
    profile_config_id: str,
) -> ProfileConfigRecord:
    return data[profile_config_id]


def _get_input_seeding(
    profile_config: ProfileConfigRecord,
    input_seeding_id: str,
) -> InputSeedingRecord:
    return profile_config[INPUT_SEEDINGS_KEY][input_seeding_id]


def _get_seeding_results(
    input_seeding: InputSeedingRecord,
) -> AlgorithmResultsByCommitteeSize:
    algorithm_results = input_seeding.setdefault("comm_size", {})

    return algorithm_results

def _get_comm_size_record(
    input_seeding: InputSeedingRecord,
    comm_size: int,
) -> CommitteeSizeRecord:
    return _get_seeding_results(input_seeding).setdefault(str(comm_size), {"committee_size": comm_size})


def _get_algorithm_results_for_comm_size(
    input_seeding: InputSeedingRecord,
    comm_size: int,
) -> AlgorithmResultsDict:
    return _get_comm_size_record(input_seeding, comm_size).setdefault("algorithm_runs", {})


def _get_fractional_committees_for_comm_size(
    input_seeding: InputSeedingRecord,
    comm_size: int,
) -> dict[str, FractionalCommitteeRecord]:
    return _get_comm_size_record(input_seeding, comm_size).setdefault("portioning_runs", {})


def _find_algorithm_result_record(
    algorithm_results_by_size: AlgorithmResultsByCommitteeSize,
    algorithm_result_id: str,
) -> tuple[str, AlgorithmResultRecord]:
    for comm_size_key, comm_size_record in algorithm_results_by_size.items():
        algorithms = comm_size_record.get("algorithm_runs", {})
        if algorithm_result_id in algorithms:
            return comm_size_key, algorithms[algorithm_result_id]
    raise KeyError(algorithm_result_id)

def _get_algorithm_result(
    algorithm_results: AlgorithmResultsDict,
    algorithm_result_id: str,
) -> AlgorithmResultRecord:
    return algorithm_results[algorithm_result_id]

def _get_algorithm_result_lottery(
    algorithm_results: AlgorithmResultRecord,
) -> list[WeightedCandidateSetRecord]:
    return algorithm_results["lottery"]

# ============================================================================
# Profile Input Generation and Storage
# ============================================================================

def gen_input_and_save_from_config(
    config: ProfileMetadata,
    file_name: str = DEFAULT_FILENAME,
):
    return gen_input_and_save(
        num_voters=config.num_voters,
        num_candidates=config.num_candidates,
        gen_algorithm=config.gen_algorithm,       
        filename=file_name
    )

def gen_n_inputs_and_save_from_config(
    config: ProfileMetadata,
    number_of_runs,
    file_name: str = DEFAULT_FILENAME,
    start_runs:int = 0,
):
    return gen_n_inputs_and_save_batch(
        num_voters=config.num_voters,
        num_candidates=config.num_candidates,
        gen_algorithm=config.gen_algorithm, 
        number_of_runs=number_of_runs, 
        start_runs=start_runs,     
        filename=file_name
    )


def gen_n_inputs_and_save(
    num_voters: int,
    num_candidates: int,
    gen_algorithm: str,
    number_of_runs: int,
    start_runs:int = 0,
    filename: str = DEFAULT_FILENAME,
) -> list[tuple[str, str]]:
    response = []
    for x in range(start_runs, start_runs+number_of_runs):
        response.append(gen_input_and_save(
            num_voters=num_voters,
            num_candidates=num_candidates,
            gen_algorithm=gen_algorithm,
            seed = x,
            filename=filename
        ))
    return response


def gen_n_inputs_and_save_batch(
    num_voters: int,
    num_candidates: int,
    gen_algorithm: str,
    number_of_runs: int,
    start_runs:int = 0,
    filename: str = DEFAULT_FILENAME,
) -> list[tuple[str, str]]:
    """
    Generate multiple random profiles and save them in batch (load once, save once).
    
    Args:
        num_voters: Number of voters in the profile
        num_candidates: Number of candidates in the profile
        gen_algorithm: Algorithm to use for generation
        number_of_runs: Number of seeds to generate
        filename: File to save to
        
    Returns:
        List of (profile_config_id, input_seeding_id) tuples
    """
    init_file(filename)
    data = load_file(filename)
    
    response = []
    for x in range(start_runs, start_runs + number_of_runs):
        result = gen_input_and_save(
            num_voters=num_voters,
            num_candidates=num_candidates,
            gen_algorithm=gen_algorithm,
            seed=x,
            filename=filename,
            data=data,
        )
        if len(result) == 3:
            profile_config_id, input_seeding_id, data = result
        else:
            profile_config_id, input_seeding_id = result
        response.append((profile_config_id, input_seeding_id))
    
    save_to_file(filename, data)
    return response


def gen_input_and_save(
    num_voters: int,
    num_candidates: int,
    gen_algorithm: str,
    seed: int | None = None,
    filename: str = DEFAULT_FILENAME,
    data: StoredExperimentData | None = None,
) -> tuple[str, str] | tuple[str, str, StoredExperimentData]:
    """
    Generate a random profile and save it to file.
    
    Args:
        num_voters: Number of voters in the profile
        num_candidates: Number of candidates in the profile
        gen_algorithm: Algorithm to use for generation
        seed: Random seed; generated if not provided
        filename: File to save to
        data: Optional pre-loaded data dict; if provided, updates it and returns it without saving
        
    Returns:
        Tuple of (profile_config_id, input_seeding_id) or (profile_config_id, input_seeding_id, data) if data provided
    """
    if seed is None:
        seed = random.randint(0, 1000000)

    if gen_algorithm in euclidean_models:
        profile, positions = genEuclideanProfile(
            num_voters=num_voters,
            num_candidates=num_candidates,
            seed=seed,
            type=gen_algorithm
        )
    else:
        profile = genProfile(
            num_voters=num_voters,
            num_candidates=num_candidates,
            type=gen_algorithm,
            seed=seed,
        )
        positions = None

    return save_input(
        input=profile,
        profile_gen_seed=seed,
        gen_algorithm=gen_algorithm,
        positions=positions,
        filename=filename,
        data=data,
    )


def save_input(
    input: Profile,
    profile_gen_seed: int,
    gen_algorithm: str,
    positions: tuple[list[tuple[int, Point]], list[tuple[int, Point]]]|None = None,
    filename: str = DEFAULT_FILENAME,
    data: StoredExperimentData | None = None,
) -> tuple[str, str] | tuple[str, str, StoredExperimentData]:
    """
    Save a profile to file.
    
    Args:
        input: Profile object to save
        profile_gen_seed: Seed used to generate the profile
        gen_algorithm: Algorithm used for generation
        filename: File to save to
        data: Optional pre-loaded data dict; if provided, updates it and returns it without saving
        
    Returns:
        Tuple of (profile_config_id, input_seeding_id) or (profile_config_id, input_seeding_id, data) if data provided
    """
    profile_config_id = (
        f"profile_alg{gen_algorithm}cand{len(input.candidates)}"
        f"_voters{len(input)}"
    )

    profile_metadata: ProfileConfigRecord = {
        "profile_gen_algorithm": gen_algorithm,
        "profile_num_candidates": len(input.candidates),
        "profile_num_voters": len(input),
        INPUT_SEEDINGS_KEY: {},
    }

    input_seeding_id = f"seed{profile_gen_seed}"

    seeded_input: InputSeedingRecord = {
        "profile_gen_seed": profile_gen_seed,
        "profile": serialize_profile(input),
        "positions": positions,
        "saved_at": datetime.now().isoformat(),
        "comm_size": {},
    }

    if data is None:
        init_file(filename)
        data = load_file(filename)

    profile_config = data.setdefault(profile_config_id, profile_metadata)
    if INPUT_SEEDINGS_KEY not in profile_config:
        profile_config[INPUT_SEEDINGS_KEY] = {}

    seedings = profile_config[INPUT_SEEDINGS_KEY]
    existing_input = seedings.get(input_seeding_id)
    if existing_input is not None:
        print(
            f"Input with id {input_seeding_id} already exists "
            f"in '{profile_config_id}'. Overwriting."
        )
        seeded_input["comm_size"] = existing_input.get("comm_size", {})
        if seeded_input["positions"] is None:
            seeded_input["positions"] = existing_input.get("positions")

    seedings[input_seeding_id] = seeded_input
    
    if data is None:
        save_to_file(filename, data)
        return profile_config_id, input_seeding_id
    else:
        return profile_config_id, input_seeding_id, data


# ============================================================================
# Algorithm Execution and Storage
# ============================================================================

def run_algorithm_and_save_from_config(
        input_config_id:str,
        input_seeding_id:str,
        config: AlgorithmResultMetadata,
        file_name:str,
        data: StoredExperimentData | None = None,
) -> str | tuple[str, StoredExperimentData]:
    return run_algorithm_and_save(
        input_config_id=input_config_id,
        alg=config.algorithm_name,
        comm_size=config.committee_size,
        input_seeding_id=input_seeding_id,
        seed=config.algorithm_seed,
        exhaustive=config.exhaustive,
        filename=file_name,
        data=data,
    )

def run_algorithm_and_save(
    input_config_id: str,
    alg: str,
    comm_size: int,
    input_seeding_id: str,
    seed: int | None = None,
    exhaustive: bool = True,
    filename: str = DEFAULT_FILENAME,
    data: StoredExperimentData | None = None,
) -> str | tuple[str, StoredExperimentData]:
    """
    Run an algorithm on a seeded input and save the result.
    
    Args:
        input_config_id: Profile configuration ID
        alg: Algorithm name
        comm_size: Committee size
        input_seeding_id: Seeding ID for the input
        seed: Random seed for algorithm; generated if not provided
        exhaustive: Whether to use exhaustive search
        filename: File to save to
        data: Optional pre-loaded data dict; if provided, updates it and returns it without saving
        
    Returns:
        algorithm_result_id or (algorithm_result_id, data) if data provided
    """
    if seed is None:
        seed = random.randint(0, 1000000)
    
    if exhaustive:
        seed = 0  # Use fixed seed for exhaustive runs to avoid confusion

    profile: Profile = load_profile_from_data(
        profile_config_id=input_config_id,
        input_seeding_id=input_seeding_id,
        data=data if data is not None else load_file(filename),
    )

    result: list[WeightedCandidateSet] = genResult(
        profile=profile,
        committee_size=comm_size,
        rule_id=alg,
        seed=seed,
        exhaustive=exhaustive,
    )

    return save_result(
        result=result,
        algorithm_seed=seed,
        algorithm_name=alg,
        comm_size=comm_size,
        exhaustive=exhaustive,
        profile_config_id=input_config_id,
        input_seeding_id=input_seeding_id,
        filename=filename,
        data=data,
    )


def run_algorithms_and_save_batch(
    input_config_id: str,
    input_seeding_id: str,
    configs: list[AlgorithmResultMetadata],
    filename: str = DEFAULT_FILENAME,
) -> list[str]:
    """
    Run multiple algorithms on a seeded input and save the results in batch.
    
    Args:
        input_config_id: Profile configuration ID
        input_seeding_id: Seeding ID for the input
        configs: List of algorithm configurations
        filename: File to save to
        
    Returns:
        List of algorithm_result_ids
    """
    init_file(filename)
    data = load_file(filename)
    
    result_ids = []
    for config in configs:
        result = run_algorithm_and_save_from_config(
            input_config_id=input_config_id,
            input_seeding_id=input_seeding_id,
            config=config,
            file_name=filename,
            data=data,
        )
        if isinstance(result, tuple):
            alg_result_id, data = result
        else:
            alg_result_id = result
        result_ids.append(alg_result_id)
    
    save_to_file(filename, data)
    return result_ids


def save_result(
    result: list[WeightedCandidateSet],
    algorithm_seed: int,
    algorithm_name: str,
    comm_size: int,
    exhaustive: bool,
    profile_config_id: str,
    input_seeding_id: str,
    filename: str = DEFAULT_FILENAME,
    data: StoredExperimentData | None = None,
) -> str | tuple[str, StoredExperimentData]:
    """
    Save an algorithm result to file.
    
    Args:
        result: List of WeightedCandidateSet from an algorithm
        algorithm_seed: Seed used by algorithm
        algorithm_name: Name of algorithm
        comm_size: Committee size
        exhaustive: Whether exhaustive search was used
        profile_config_id: Profile configuration ID
        input_seeding_id: Seeding ID for the input
        filename: File to save to
        data: Optional pre-loaded data dict; if provided, updates it and returns it without saving
        
    Returns:
        algorithm_result_id or (algorithm_result_id, data) if data provided
    """

    algorithm_result_id = (
        f"result_alg{algorithm_name}_comm{comm_size}"
        f"_seed{algorithm_seed}_exhaustive{exhaustive}"
    )

    metadata: AlgorithmResultMetadataRecord = {
        "algorithm_seed": algorithm_seed,
        "algorithm_name": algorithm_name,
        "committee_size": comm_size,
        "exhaustive": exhaustive,
    }

    result_record: AlgorithmResultRecord = {
        "metadata": metadata,
        "lottery": serialize_weighted_candidate_sets_list(result),
    }

    if data is None:
        init_file(filename)
        data = load_file(filename)

    try:
        profile_config = _get_profile_config(data, profile_config_id)
        input_seeding = _get_input_seeding(profile_config, input_seeding_id)
    except KeyError as exc:
        raise ValueError(f"Saving result failed because of missing metadata: {exc}")

    algorithm_results = _get_algorithm_results_for_comm_size(input_seeding, comm_size)
    if algorithm_result_id in algorithm_results:
        print(
            f"Result with id '{algorithm_result_id}' already exists "
            f"for profile config '{profile_config_id}'. Overwriting."
        )

    algorithm_results[algorithm_result_id] = result_record
    
    if data is None:
        save_to_file(filename, data)
        return algorithm_result_id
    else:
        return algorithm_result_id, data

def gen_protioning_rules_and_save(
    profile_config_id: str,
    input_seeding_id: str,
    comm_size: int,
    filename: str = DEFAULT_FILENAME,):

    profile: Profile = load_profile(
        profile_config_id=profile_config_id,
        input_seeding_id=input_seeding_id,
        filename=filename,
    )

    lindahl_committee = profileLindahlEqualibrium(
                profile,
                comm_size
            )
    
    save_portioning_rule_fractional_committee(
                profile_config_id=profile_config_id,
                input_seeding_id=input_seeding_id,
                comm_size=comm_size,
                rule_name="lindahl_equilibrium",
                fractional_committee=lindahl_committee,
                filename=filename,
            )

def gen_protioning_rules_for_seeds_and_save(
    profile_config_id: str,
    input_seeding_ids: list[str],
    comm_size: int,
    filename: str = DEFAULT_FILENAME,
    doprint:bool = False):

    data = load_file(filename=filename)
    id_list = []
    if doprint: print(f"start portioning rules calculations for {profile_config_id} with seeds: ")
    for seed_id in input_seeding_ids:
        if doprint: print(f"{seed_id}", end= "")
        profile: Profile = load_profile_from_data(
            profile_config_id=profile_config_id,
            input_seeding_id=seed_id,
            data = data,
        )

        lindahl_committee = profileLindahlEqualibrium(
                    profile,
                    comm_size
                )
    
        data, fractional_committee_id = update_data_for_portioning_rule_fractional_committee(
                    profile_config_id=profile_config_id,
                    input_seeding_id=seed_id,
                    comm_size=comm_size,
                    rule_name="lindahl_equilibrium",
                    fractional_committee=lindahl_committee,
                    data=data,
                )
        id_list.append(fractional_committee_id)
    if doprint: print("")

    save_to_file(filename, data)
    if doprint: print(f"finished portioning rulels calculations with {profile_config_id}")
    return id_list
    

def update_data_for_portioning_rule_fractional_committee(
    profile_config_id: str,
    input_seeding_id: str,
    comm_size: int,
    rule_name: str,
    fractional_committee: list[tuple[Candidate, Fraction]],
    data: StoredExperimentData,
):
    """Save a fractional committee produced by a portioning rule under a committee size bucket."""
    fractional_committee_id = rule_name

    fractional_committee_record: FractionalCommitteeRecord = {
        "saved_at": datetime.now().isoformat(),
        "committee_size": comm_size,
        "committee": serialize_fractional_committee(fractional_committee),
    }

    try:
        profile_config = _get_profile_config(data, profile_config_id)
        input_seeding = _get_input_seeding(profile_config, input_seeding_id)
    except KeyError as exc:
        raise ValueError(f"Saving fractional committee failed because of missing metadata: {exc}")

    fractional_committees = _get_fractional_committees_for_comm_size(input_seeding, comm_size)
    fractional_committees[fractional_committee_id] = fractional_committee_record
    
    return (data, fractional_committee_id)

def save_portioning_rule_fractional_committee(
    profile_config_id: str,
    input_seeding_id: str,
    comm_size: int,
    rule_name: str,
    fractional_committee: list[tuple[Candidate, Fraction]],
    filename: str = DEFAULT_FILENAME,
) -> str:
    """Save a fractional committee produced by a portioning rule under a committee size bucket."""
    
    init_file(filename)
    data = load_file(filename)

    data, fractional_committee_id = update_data_for_portioning_rule_fractional_committee(
        profile_config_id,
        input_seeding_id,
        comm_size,
        rule_name,
        fractional_committee,
        data,
        )
    save_to_file(filename, data)
    return fractional_committee_id


#--------------------------------------------------


# ============================================================================
# Result Properties Computation and Storage
# ============================================================================


def gen_result_properties_and_save(
    profile_config_id: str,
    input_seeding_id: str,
    algorithm_result_id: str,
    filename: str = DEFAULT_FILENAME,
    data: StoredExperimentData | None = None,
):
    """
    Compute properties for an algorithm result and save them.
    
    Args:
        profile_config_id: Profile configuration ID
        input_seeding_id: Seeding ID for the input
        algorithm_result_id: Algorithm result ID
        filename: File to save to
        data: Optional pre-loaded data dict; if provided, updates it and returns it without saving
        
    Returns:
        None or data if data provided
    """
    profile = load_profile_from_data(
        profile_config_id=profile_config_id,
        input_seeding_id=input_seeding_id,
        data=data if data is not None else load_file(filename),
    )
    result = load_result_from_data(
        profile_config_id=profile_config_id,
        input_seeding_id=input_seeding_id,
        algorithm_result_id=algorithm_result_id,
        data=data if data is not None else load_file(filename),
    )

    ordered_fractional_committee_val = orderd_fractional_committee(profile, result.lottery)
    EJR_plus_fraction_value = EJRplus_fraction(result.lottery, profile)
    priceable_fraction_value = priceable_fraction(result.lottery, profile)
    shannon_entropy_value = shannon_entropy(result.lottery)
    expected_PAV = expected_PAV_score(result=result.lottery, profile=profile)
    expected_committee_size = averager_committee_size(result=result.lottery)

    result_properties: ResultPropertiesRecord = {
        "saved_at": datetime.now().isoformat(),
        "ordered_fractional_committee": ordered_fractional_committee_val,
        "EJR_plus_fraction": EJR_plus_fraction_value,
        "priceable_fraction": priceable_fraction_value,
        "shannon_entropy": shannon_entropy_value,
        "expected_PAV": expected_PAV,
        "expected_comm_size": expected_committee_size,
    }

    return save_result_properties(
        result_properties=result_properties,
        profile_config_id=profile_config_id,
        input_seeding_id=input_seeding_id,
        algorithm_result_id=algorithm_result_id,
        filename=filename,
        data=data,
    )

def run_algorithms_for_seeds_and_gen_properties_batch(
    input_config_id: str,
    input_seeding_ids: list[str],
    configs: list[AlgorithmResultMetadata],
    filename: str = DEFAULT_FILENAME,
    doprint: bool = False,
):
    """
    Run multiple algorithms on a seeded input, compute their properties, and save everything in batch.
    
    Args:
        input_config_id: Profile configuration ID
        input_seeding_id: Seeding ID for the input
        configs: List of algorithm configurations
        filename: File to save to
    """
    init_file(filename)

    algorithm_result_ids = []
    if doprint: print(f"do algorithm runs for {input_config_id} with seed {input_seeding_ids}")
    batch_size = 10
    for i in range(ceil(len(input_seeding_ids)/batch_size)):
        if doprint: print(f"{datetime.now().isoformat()} - start batch {i} with seeds: should be seeds: {input_seeding_ids[(i*batch_size): min(((i+1)*batch_size), len(input_seeding_ids))]}")

        data = load_file(filename)

        for seed_id in input_seeding_ids[(i*batch_size): min(((i+1)*batch_size), len(input_seeding_ids))]:
            if doprint: print(f"{seed_id}, ", end="")
            batch_result_ids = []

            for config in configs:

                result = run_algorithm_and_save_from_config(
                    input_config_id=input_config_id,
                    input_seeding_id=seed_id,
                    config=config,
                    file_name=filename,
                    data=data,
                )
                if isinstance(result, tuple):
                    alg_result_id, data = result
                else:
                    alg_result_id = result
                algorithm_result_ids.append(alg_result_id)
                batch_result_ids.append(alg_result_id)
            
            for algorithm_result_id in batch_result_ids:
                data = gen_result_properties_and_save(
                    profile_config_id=input_config_id,
                    input_seeding_id=seed_id,
                    algorithm_result_id=algorithm_result_id,
                    filename=filename,
                    data=data,
                )
        if doprint: print("")
            
        save_to_file(filename, data)
        if doprint: print(f"finished all seeds for {input_config_id}")


def run_algorithms_and_gen_properties_batch(
    input_config_id: str,
    input_seeding_id: str,
    configs: list[AlgorithmResultMetadata],
    filename: str = DEFAULT_FILENAME,
):
    """
    Run multiple algorithms on a seeded input, compute their properties, and save everything in batch.
    
    Args:
        input_config_id: Profile configuration ID
        input_seeding_id: Seeding ID for the input
        configs: List of algorithm configurations
        filename: File to save to
    """
    init_file(filename)
    data = load_file(filename)
    
    algorithm_result_ids = []
    for config in configs:
        result = run_algorithm_and_save_from_config(
            input_config_id=input_config_id,
            input_seeding_id=input_seeding_id,
            config=config,
            file_name=filename,
            data=data,
        )
        if isinstance(result, tuple):
            alg_result_id, data = result
        else:
            alg_result_id = result
        algorithm_result_ids.append(alg_result_id)
    
    for algorithm_result_id in algorithm_result_ids:
        data = gen_result_properties_and_save(
            profile_config_id=input_config_id,
            input_seeding_id=input_seeding_id,
            algorithm_result_id=algorithm_result_id,
            filename=filename,
            data=data,
        )
    
    save_to_file(filename, data)


def save_result_properties(
    result_properties: ResultPropertiesRecord,
    profile_config_id: str,
    input_seeding_id: str,
    algorithm_result_id: str,
    filename: str = DEFAULT_FILENAME,
    data: StoredExperimentData | None = None,
):
    """
    Save properties for an algorithm result.
    
    Args:
        result_properties: Properties to save
        profile_config_id: Profile configuration ID
        input_seeding_id: Seeding ID for the input
        algorithm_result_id: Algorithm result ID
        filename: File to save to
        data: Optional pre-loaded data dict; if provided, updates it and returns it without saving
        
    Returns:
        None or data if data provided
    """
    if data is None:
        init_file(filename)
        data = load_file(filename)

    try:
        profile_config = _get_profile_config(data, profile_config_id)
        input_seeding = _get_input_seeding(profile_config, input_seeding_id)
        algorithm_results = _get_seeding_results(input_seeding)
        _, algorithm_result = _find_algorithm_result_record(algorithm_results, algorithm_result_id)
    except KeyError as exc:
        raise ValueError(f"Saving result properties failed because of missing metadata: {exc}")

    algorithm_result["properties"] = result_properties
    
    if data is None:
        save_to_file(filename, data)
    else:
        return data




# ============================================================================
# Data Loading
# ============================================================================


def load_profile(
    profile_config_id: str,
    input_seeding_id: str,
    filename: str = DEFAULT_FILENAME,
) -> Profile:
    """
    Load a profile from the file.
    
    Args:
        profile_config_id: Profile configuration ID
        input_seeding_id: Seeding ID for the input
        filename: File to load from
        
    Returns:
        Profile object
    """
    data = load_file(filename)
    return load_profile_from_data(
        profile_config_id=profile_config_id,
        input_seeding_id=input_seeding_id,
        data=data,
    )

def load_profile_from_data(
    profile_config_id: str,
    input_seeding_id: str,
    data: StoredExperimentData,
) -> Profile:
    """
    Load a profile from the file.
    
    Args:
        profile_config_id: Profile configuration ID
        input_seeding_id: Seeding ID for the input
        filename: File to load from
        
    Returns:
        Profile object
    """
    try:
        profile_config = _get_profile_config(data, profile_config_id)
        input_seeding = _get_input_seeding(profile_config, input_seeding_id)
    except KeyError as exc:
        raise ValueError(
            f"Failed to load profile '{profile_config_id}/{input_seeding_id}' "
            f"from given data: {exc}"
        )

    return deserialize_profile(input_seeding["profile"])

def load_profile_positions(
    profile_config_id: str,
    input_seeding_id: str,
    filename: str = DEFAULT_FILENAME,
) -> Optional[tuple[list[tuple[int, Point]], list[tuple[int, Point]]]]:
    """
    Load candidate and voter positions for a profile if available.
    
    Args:
        profile_config_id: Profile configuration ID
        input_seeding_id: Seeding ID for the input
        filename: File to load from
        
    Returns:
        Tuple of (candidate positions, voter positions) or None if not available
    """
    data = load_file(filename)
    return load_profile_positions_from_data(
        profile_config_id=profile_config_id,
        input_seeding_id=input_seeding_id,
        data=data,
        )

def load_profile_positions_from_data(
    profile_config_id: str,
    input_seeding_id: str,
    data:StoredExperimentData,
) -> Optional[tuple[list[tuple[int, Point]], list[tuple[int, Point]]]]:
    """
    Load candidate and voter positions for a profile if available.
    
    Args:
        profile_config_id: Profile configuration ID
        input_seeding_id: Seeding ID for the input
        filename: File to load from
        
    Returns:
        Tuple of (candidate positions, voter positions) or None if not available
    """
    try:
        profile_config = _get_profile_config(data, profile_config_id)
        input_seeding = _get_input_seeding(profile_config, input_seeding_id)
        positions = input_seeding.get("positions")
    except KeyError as exc:
        raise ValueError(
            f"Failed to load profile positions for '{profile_config_id}/{input_seeding_id}' "
            f"from given data: {exc}"
        )

    return positions

def load_profile_metadata(
    profile_config_id: str,
    filename: str = DEFAULT_FILENAME,
) -> ProfileMetadata:
    """
    Load profile metadata from the file.
    
    Args:
        profile_config_id: Profile configuration ID
        filename: File to load from
        
    Returns:
        ProfileMetadata object
    """
    data = load_file(filename)
    if profile_config_id not in data:
        raise ValueError(
            f"Profile config '{profile_config_id}' not found in '{filename}'."
        )

    metadata = data[profile_config_id]
    return ProfileMetadata(
        gen_algorithm=metadata["profile_gen_algorithm"],
        num_candidates=metadata["profile_num_candidates"],
        num_voters=metadata["profile_num_voters"],
    )

def load_result(
    profile_config_id: str,
    input_seeding_id: str,
    algorithm_result_id: str,
    filename: str = DEFAULT_FILENAME,
) -> AlgorithmResult:
    """
    Load a result (metadata, lottery, and optional fractional committee) from the file.
    
    Args:
        profile_config_id: Profile configuration ID
        input_seeding_id: Seeding ID for the input
        algorithm_result_id: Algorithm result ID
        filename: File to load from
        
    Returns:
        AlgorithmResult object containing metadata and lottery
    """
    data = load_file(filename)
    return load_result_from_data(
    profile_config_id=profile_config_id,
    input_seeding_id=input_seeding_id,
    algorithm_result_id=algorithm_result_id,
    data=data,)

def load_result_from_data(
    profile_config_id: str,
    input_seeding_id: str,
    algorithm_result_id: str,
    data:StoredExperimentData,
    ):
    try:
        profile_config = _get_profile_config(data, profile_config_id)
        input_seeding = _get_input_seeding(profile_config, input_seeding_id)
        algorithm_results = _get_seeding_results(input_seeding)
        _, algorithm_result = _find_algorithm_result_record(algorithm_results, algorithm_result_id)
    except KeyError as exc:
        raise ValueError(
            f"Failed to load result '{profile_config_id}/{input_seeding_id}/"
            f"{algorithm_result_id}' from given data: {exc}"
        )
    
    metadata_record = algorithm_result["metadata"]

    lottery = []
    if "lottery" in algorithm_result:
        lottery = deserialize_weighted_candidate_sets_list(algorithm_result["lottery"])

    return AlgorithmResult(
        metadata=AlgorithmResultMetadata(
            algorithm_seed=metadata_record["algorithm_seed"],
            algorithm_name=metadata_record["algorithm_name"],
            committee_size=metadata_record["committee_size"],
            exhaustive=metadata_record["exhaustive"],
        ),
        lottery=lottery,
        properties=None,
    )


def load_portioning_rule_fractional_committee(
    profile_config_id: str,
    input_seeding_id: str,
    comm_size: int,
    rule_name: str,
    filename: str = DEFAULT_FILENAME,
) -> list[tuple[Candidate, Fraction]]:
    """Load a fractional committee generated by a portioning rule."""
    data = load_file(filename)
    return load_portioning_rule_fractional_committee_from_data(
            profile_config_id=profile_config_id,
            input_seeding_id=input_seeding_id,
            comm_size=comm_size,
            rule_name=rule_name,
            data=data,
        )

def load_portioning_rule_fractional_committee_from_data(
    profile_config_id: str,
    input_seeding_id: str,
    comm_size: int,
    rule_name: str,
    data:StoredExperimentData,
) -> list[tuple[Candidate, Fraction]]:
    """Load a fractional committee generated by a portioning rule."""
    try:
        profile_config = _get_profile_config(data, profile_config_id)
        input_seeding = _get_input_seeding(profile_config, input_seeding_id)
        fractional_committees = _get_fractional_committees_for_comm_size(input_seeding, comm_size)
        committee_record = fractional_committees[rule_name]
    except KeyError as exc:
        raise ValueError(
            f"Failed to load fractional committee '{profile_config_id}/{input_seeding_id}/"
            f"{comm_size}/{rule_name}' from given data: {exc}"
        )

    return deserialize_fractional_committee(committee_record["committee"])

def load_result_lottery(
    profile_config_id: str,
    input_seeding_id: str,
    algorithm_result_id: str,
    filename: str = DEFAULT_FILENAME,
) -> list[WeightedCandidateSet]:
    """
    Load a result lottery from the file.
    
    Args:
        profile_config_id: Profile configuration ID
        input_seeding_id: Seeding ID for the input
        algorithm_result_id: Algorithm result ID
        filename: File to load from
        
    Returns:
        List of WeightedCandidateSet objects
    """
    data = load_file(filename)
    return load_result_lottery_from_data(
        profile_config_id=profile_config_id,
        input_seeding_id=input_seeding_id,
        algorithm_result_id=algorithm_result_id,
        data=data,
    )

def load_result_lottery_from_data(
    profile_config_id: str,
    input_seeding_id: str,
    algorithm_result_id: str,
    data: StoredExperimentData,
) -> list[WeightedCandidateSet]:
    try:
        profile_config = _get_profile_config(data, profile_config_id)
        input_seeding = _get_input_seeding(profile_config, input_seeding_id)
        algorithm_results = _get_seeding_results(input_seeding)
        _, algorithm_result = _find_algorithm_result_record(algorithm_results, algorithm_result_id)
    except KeyError as exc:
        raise ValueError(
            f"Failed to load result lottery '{profile_config_id}/{input_seeding_id}/"
            f"{algorithm_result_id}' from given data: {exc}"
        )
    if "lottery" not in algorithm_result:
        raise ValueError(
            f"Algorithm result '{algorithm_result_id}' does not contain a lottery."
        )
    return deserialize_weighted_candidate_sets_list(algorithm_result["lottery"])



def load_result_with_properties(
    profile_config_id: str,
    input_seeding_id: str,
    algorithm_result_id: str,
    filename: str = DEFAULT_FILENAME,
) -> tuple[AlgorithmResult, Optional[ResultProperties]]:
    """
    Load a result along with its properties from the file.
    
    Args:
        profile_config_id: Profile configuration ID
        input_seeding_id: Seeding ID for the input
        algorithm_result_id: Algorithm result ID
        filename: File to load from
        
    Returns:
        Tuple of (AlgorithmResult, properties dict or None)
    """

    data = load_file(filename)
    return load_result_with_properties_from_data(
    profile_config_id=profile_config_id,
    input_seeding_id=input_seeding_id,
    algorithm_result_id=algorithm_result_id,
    data=data,
    )

def load_result_with_properties_from_data(
    profile_config_id: str,
    input_seeding_id: str,
    algorithm_result_id: str,
    data:StoredExperimentData,
    ):
    result = load_result_from_data(
        profile_config_id=profile_config_id,
        input_seeding_id=input_seeding_id,
        algorithm_result_id=algorithm_result_id,
        data=data,
    )
        
    profile_config = _get_profile_config(data, profile_config_id)
    input_seeding = _get_input_seeding(profile_config, input_seeding_id)
    algorithm_results = _get_seeding_results(input_seeding)
    _, algorithm_result = _find_algorithm_result_record(algorithm_results, algorithm_result_id)
    properties_record = algorithm_result.get("properties", None)

    saved_at_str = "0000-00-00T00:00:00" if properties_record is None else properties_record.get("saved_at")
    properties = ResultProperties(
        saved_at= datetime.fromisoformat(saved_at_str if saved_at_str is not None else "0000-00-00T00:00:00"),
        ordered_fractional_committee=properties_record.get("ordered_fractional_committee"),
        EJR_plus_fraction=properties_record.get("EJR_plus_fraction"),
        priceable_fraction=properties_record.get("priceable_fraction"),
        shannon_entropy=properties_record.get("shannon_entropy"),
        expected_PAV=properties_record.get("expected_PAV"),
        expected_comm_size=properties_record.get("expected_comm_size"),
        extra={k: v for k, v in properties_record.items() if k not in {
            "saved_at", "ordered_fractional_committee", "EJR_plus_fraction",
            "priceable_fraction", "shannon_entropy", "expected_PAV", "expected_comm_size"
        }}
    ) if properties_record is not None else None

    return result, properties


def get_profile_config_list(filename: str = DEFAULT_FILENAME) -> list[str]:
    """
    Get a list of all profile configuration IDs stored in the file.
    
    Args:
        filename: File to load from
        
    Returns:
        List of profile configuration IDs
    """
    data = load_file(filename)
    return list(data.keys())


def get_input_seeding_ids_list(
    profile_config_id: str,
    filename: str = DEFAULT_FILENAME,
) -> list[str]:
    """
    Get a list of all input seeding IDs for a given profile configuration.
    
    Args:
        profile_config_id: Profile configuration ID
        filename: File to load from
        
    Returns:
        List of seeding IDs
    """
    data = load_file(filename)
    return get_input_seeding_ids_list_from_data(
        profile_config_id=profile_config_id,
        data=data,
    )

def get_input_seeding_ids_list_from_data(
    profile_config_id: str,
    data:StoredExperimentData,
) -> list[str]:
    try:
        profile_config = _get_profile_config(data, profile_config_id)
    except KeyError as exc:
        raise ValueError(
            f"Failed to load profile config '{profile_config_id}' from given data: {exc}"
        )
    return list(profile_config[INPUT_SEEDINGS_KEY].keys())

def get_input_seeding_comm_size_list(
    profile_config_id: str,
    input_seeding_id: str | None = None,
    filename: str = DEFAULT_FILENAME,
    ) -> list[str]:
    data = load_file(filename)
    return get_input_seeding_comm_size_list_from_data(
        profile_config_id=profile_config_id,
        input_seeding_id=input_seeding_id,
        data=data,
    )

def get_input_seeding_comm_size_list_from_data(
    profile_config_id: str,
    data:StoredExperimentData,
    input_seeding_id: str | None = None,
    ) -> list[str]:
    try:
        profile_config = _get_profile_config(data, profile_config_id)
        if input_seeding_id == None:
            seeding_id_list = get_input_seeding_ids_list_from_data(profile_config_id=profile_config_id, data=data)
        else:
            seeding_id_list = [input_seeding_id]
        
        input_seeding_list = []
        for seeding_id in seeding_id_list:
            input_seeding_list.append(_get_input_seeding(profile_config, seeding_id))
    except KeyError as exc:
        raise ValueError(
            f"Failed to load input seeding '{profile_config_id}/{input_seeding_id}' "
            f"from given data: {exc}"
        )
    
    result_list:list[str] = []
    for input_seeding in input_seeding_list:
        algorithm_results = _get_seeding_results(input_seeding)
        result_list += [key for key in algorithm_results.keys()]
    return [x for x in set(result_list)]

def get_algorithm_result_ids_list(
    profile_config_id: str,
    input_seeding_id: str | None,
    comm_size_list: list[str] | None,
    filename: str = DEFAULT_FILENAME,
) -> list[tuple[str, AlgorithmResultMetadata]]:
    """
    Get a list of all algorithm result IDs with their metadata for a given seeding, if seeding is None, all alg runs are given.
    
    This allows filtering and sorting on metadata properties like committee_size and algorithm_name.
    
    Args:
        profile_config_id: Profile configuration ID
        input_seeding_id: Seeding ID for the input
        filename: File to load from
        
    Returns:
        List of tuples (algorithm_result_id, AlgorithmResultMetadata)
    """
    data = load_file(filename)
    try:
        profile_config = _get_profile_config(data, profile_config_id)
        if input_seeding_id == None:
            seeding_id_list = get_input_seeding_ids_list(profile_config_id=profile_config_id, filename=filename)
        else:
            seeding_id_list = [input_seeding_id]
        
        input_seeding_list = []
        for seeding_id in seeding_id_list:
            input_seeding_list.append(_get_input_seeding(profile_config, seeding_id))
    except KeyError as exc:
        raise ValueError(
            f"Failed to load input seeding '{profile_config_id}/{input_seeding_id}' "
            f"from '{filename}': {exc}"
        )
    
    result_list = []
    for input_seeding in input_seeding_list:
        algorithm_results = _get_seeding_results(input_seeding)
        comm_size_records = [algorithm_results[key] for key in algorithm_results.keys() if comm_size_list is None or key in comm_size_list ]
        for comm_size_record in comm_size_records:
        
            for result_id, result_record in comm_size_record.get("algorithm_runs", {}).items():
                metadata_record = result_record["metadata"]
                metadata = AlgorithmResultMetadata(
                    algorithm_seed=metadata_record["algorithm_seed"],
                    algorithm_name=metadata_record["algorithm_name"],
                    committee_size=metadata_record["committee_size"],
                    exhaustive=metadata_record["exhaustive"],
                )
                if (result_id, metadata) not in result_list:
                    result_list.append((result_id, metadata))
    return result_list

