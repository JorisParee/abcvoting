"""
Store and retrieve experiment results with full type support.

This module manages persistence of voting experiments using JSON files with strong typing.
It provides functions to save and load profiles, algorithm results, and their properties,
with proper type hints and serialization support.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import TypedDict, NotRequired, Optional, cast
from fractions import Fraction
import json
import os
import random

from abcvoting.experiments.creation import genProfile, genResult
from abcvoting.experiments.properties import (
    EJRplus_fraction,
    averager_committee_size,
    expected_PAV_score,
    fractionalCommittee,
    orderd_fractional_committee,
    priceable_fraction,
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
ALGORITHM_RESULTS_KEY = "runs"  # JSON key for algorithm results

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
    expected_PAV: Fraction
    expected_comm_size: Fraction


AlgorithmResultsDict = dict[str, "AlgorithmResultRecord"]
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
    saved_at: str
    runs: AlgorithmResultsDict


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
    expected_PAV: Optional[Fraction] = None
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


def init_file(filename: str) -> None:
    """Initialize a file with an empty dict if it doesn't exist."""
    if not os.path.exists(DEFAULT_FOLDER+filename):
        os.makedirs(DEFAULT_FOLDER, exist_ok=True)
        with open(DEFAULT_FOLDER+filename, "w") as f:
            json.dump({}, f)


def load_file(filename: str) -> StoredExperimentData:
    """Load and parse JSON file."""
    init_file(filename)
    with open(DEFAULT_FOLDER+filename, "r") as f:
        data = json.load(f, cls=misc.CustomDecoder)
    return cast(StoredExperimentData, data)


def save_to_file(filename: str, data: StoredExperimentData) -> None:
    """Save data to JSON file."""
    init_file(filename)
    with open(DEFAULT_FOLDER+filename, "w") as f:
        json.dump(data, f, indent=4, cls=misc.CustomEndoder)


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


def _get_algorithm_results(
    input_seeding: InputSeedingRecord,
) -> AlgorithmResultsDict:
    return input_seeding.setdefault(ALGORITHM_RESULTS_KEY, {})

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
):
    return gen_n_inputs_and_save(
        num_voters=config.num_voters,
        num_candidates=config.num_candidates,
        gen_algorithm=config.gen_algorithm, 
        number_of_runs=number_of_runs,      
        filename=file_name
    )


def gen_n_inputs_and_save(
    num_voters: int,
    num_candidates: int,
    gen_algorithm: str,
    number_of_runs: int,
    filename: str = DEFAULT_FILENAME,
) -> list[tuple[str, str]]:
    response = []
    for x in range(number_of_runs):
        response.append(gen_input_and_save(
            num_voters=num_voters,
            num_candidates=num_candidates,
            gen_algorithm=gen_algorithm,
            seed = x,
            filename=filename
        ))
    return response


def gen_input_and_save(
    num_voters: int,
    num_candidates: int,
    gen_algorithm: str,
    seed: int | None = None,
    filename: str = DEFAULT_FILENAME,
) -> tuple[str, str]:
    """
    Generate a random profile and save it to file.
    
    Args:
        num_voters: Number of voters in the profile
        num_candidates: Number of candidates in the profile
        gen_algorithm: Algorithm to use for generation
        seed: Random seed; generated if not provided
        filename: File to save to
        
    Returns:
        Tuple of (profile_config_id, input_seeding_id)
    """
    if seed is None:
        seed = random.randint(0, 1000000)

    profile = genProfile(
        num_voters=num_voters,
        num_candidates=num_candidates,
        type=gen_algorithm,
        seed=seed,
    )

    return save_input(
        input=profile,
        profile_gen_seed=seed,
        gen_algorithm=gen_algorithm,
        filename=filename,
    )


def save_input(
    input: Profile,
    profile_gen_seed: int,
    gen_algorithm: str,
    filename: str = DEFAULT_FILENAME,
) -> tuple[str, str]:
    """
    Save a profile to file.
    
    Args:
        input: Profile object to save
        profile_gen_seed: Seed used to generate the profile
        gen_algorithm: Algorithm used for generation
        filename: File to save to
        
    Returns:
        Tuple of (profile_config_id, input_seeding_id)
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
        "saved_at": datetime.now().isoformat(),
        "runs": {},
    }

    init_file(filename)
    data = load_file(filename)

    profile_config = data.setdefault(profile_config_id, profile_metadata)
    if INPUT_SEEDINGS_KEY not in profile_config:
        profile_config[INPUT_SEEDINGS_KEY] = {}

    seedings = profile_config[INPUT_SEEDINGS_KEY]
    if input_seeding_id in seedings:
        print(
            f"Input with id {input_seeding_id} already exists "
            f"in '{profile_config_id}'. Overwriting."
        )

    seedings[input_seeding_id] = seeded_input
    save_to_file(filename, data)

    return profile_config_id, input_seeding_id


# ============================================================================
# Algorithm Execution and Storage
# ============================================================================

def run_algorithm_and_save_from_config(
        input_config_id:str,
        input_seeding_id:str,
        config: AlgorithmResultMetadata,
        file_name:str,
) -> str:
    return run_algorithm_and_save(
        input_config_id=input_config_id,
        alg=config.algorithm_name,
        comm_size=config.committee_size,
        input_seeding_id=input_seeding_id,
        seed=config.algorithm_seed,
        exhaustive=config.exhaustive,
        filename=file_name,
    )

def run_algorithm_and_save(
    input_config_id: str,
    alg: str,
    comm_size: int,
    input_seeding_id: str,
    seed: int | None = None,
    exhaustive: bool = True,
    filename: str = DEFAULT_FILENAME,
) -> str:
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
        
    Returns:
        algorithm_result_id
    """
    if seed is None:
        seed = random.randint(0, 1000000)
    
    if exhaustive:
        seed = 0  # Use fixed seed for exhaustive runs to avoid confusion


    profile: Profile = load_profile(
        profile_config_id=input_config_id,
        input_seeding_id=input_seeding_id,
        filename=filename,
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
    )


def run_algorithm_for_all_seeds_and_save(
    input_config_id: str,
    alg: str,
    comm_size: int,
    input_seeding_id_array: list[str] | None = None,
    seed: int | None = None,
    exhaustive: bool = True,
    filename: str = DEFAULT_FILENAME,
) -> list[str]:
    """
    Run an algorithm on all seeded inputs for a profile and save results.
    
    Args:
        input_config_id: Profile configuration ID
        alg: Algorithm name
        comm_size: Committee size
        input_seeding_id_array: Seeding IDs to process; all if None
        seed: Random seed for algorithm; generated if not provided
        exhaustive: Whether to use exhaustive search
        filename: File to save to
        
    Returns:
        List of algorithm_result_ids
    """
    data = load_file(filename)

    try:
        profile_config = _get_profile_config(data, input_config_id)
        input_seedings = profile_config[INPUT_SEEDINGS_KEY]
    except KeyError as exc:
        print(f"Processing failed because of missing metadata: {exc}")
        return []


    if seed is None:
        seed = random.randint(0, 1000000)

    if exhaustive:
        seed = 0  # Use fixed seed for exhaustive runs to avoid confusion


    if input_seeding_id_array is None:
        input_seeding_id_array = list(input_seedings.keys())

    result_ids = []
    for input_seeding_id in input_seeding_id_array:
        profile: Profile = load_profile(
            profile_config_id=input_config_id,
            input_seeding_id=input_seeding_id,
            filename=filename,
        )

        result: list[WeightedCandidateSet] = genResult(
            profile=profile,
            committee_size=comm_size,
            rule_id=alg,
            seed=seed,
            exhaustive=exhaustive,
        )

        result_id = save_result(
            result=result,
            algorithm_seed=seed,
            algorithm_name=alg,
            comm_size=comm_size,
            exhaustive=exhaustive,
            profile_config_id=input_config_id,
            input_seeding_id=input_seeding_id,
            filename=filename,
        )
        result_ids.append(result_id)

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
) -> str:
    """
    Save an algorithm result to file.
    
    Args:
        result: List of WeightedCandidateSet from algorithm
        algorithm_seed: Seed used by algorithm
        algorithm_name: Name of algorithm
        comm_size: Committee size
        exhaustive: Whether exhaustive search was used
        profile_config_id: Profile configuration ID
        input_seeding_id: Seeding ID for the input
        filename: File to save to
        
    Returns:
        algorithm_result_id or None if save failed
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

    init_file(filename)
    data = load_file(filename)

    try:
        profile_config = _get_profile_config(data, profile_config_id)
        input_seeding = _get_input_seeding(profile_config, input_seeding_id)
    except KeyError as exc:
        raise ValueError(f"Saving result failed because of missing metadata: {exc}")

    algorithm_results = _get_algorithm_results(input_seeding)
    if algorithm_result_id in algorithm_results:
        print(
            f"Result with id '{algorithm_result_id}' already exists "
            f"for profile config '{profile_config_id}'. Overwriting."
        )

    algorithm_results[algorithm_result_id] = result_record
    save_to_file(filename, data)
    return algorithm_result_id


#--------------------------------------------------


# ============================================================================
# Result Properties Computation and Storage
# ============================================================================


def gen_result_properties_and_save(
    profile_config_id: str,
    input_seeding_id: str,
    algorithm_result_id: str,
    filename: str = DEFAULT_FILENAME,
):
    """
    Compute properties for an algorithm result and save them.
    
    Args:
        profile_config_id: Profile configuration ID
        input_seeding_id: Seeding ID for the input
        algorithm_result_id: Algorithm result ID
        filename: File to save to
        
    Returns:
        True if successful, False otherwise
    """
    profile = load_profile(
        profile_config_id=profile_config_id,
        input_seeding_id=input_seeding_id,
        filename=filename,
    )
    result = load_result_lottery(
        profile_config_id=profile_config_id,
        input_seeding_id=input_seeding_id,
        algorithm_result_id=algorithm_result_id,
        filename=filename,
    )

    fractional_committee_val = fractionalCommittee(profile, result)
    ordered_fractional_committee_val = orderd_fractional_committee(profile, result)

    EJR_plus_fraction_value = EJRplus_fraction(result, profile)
    priceable_fraction_value = priceable_fraction(result, profile)
    shannon_entropy_value = shannon_entropy(result)
    expected_PAV = expected_PAV_score(result=result, profile=profile)
    expected_committee_size = averager_committee_size(result=result)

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
    )


def save_result_properties(
    result_properties: ResultPropertiesRecord,
    profile_config_id: str,
    input_seeding_id: str,
    algorithm_result_id: str,
    filename: str = DEFAULT_FILENAME,
):
    """
    Save properties for an algorithm result.
    
    Args:
        result_properties: Properties to save
        profile_config_id: Profile configuration ID
        input_seeding_id: Seeding ID for the input
        algorithm_result_id: Algorithm result ID
        filename: File to save to
        
    Returns:
        True if successful, False otherwise
    """
    init_file(filename)
    data = load_file(filename)

    try:
        profile_config = _get_profile_config(data, profile_config_id)
        input_seeding = _get_input_seeding(profile_config, input_seeding_id)
        algorithm_results = _get_algorithm_results(input_seeding)
        algorithm_result = algorithm_results[algorithm_result_id]
    except KeyError as exc:
        raise ValueError(f"Saving result properties failed because of missing metadata: {exc}")

    algorithm_result["properties"] = result_properties
    save_to_file(filename, data)
    return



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
    try:
        profile_config = _get_profile_config(data, profile_config_id)
        input_seeding = _get_input_seeding(profile_config, input_seeding_id)
    except KeyError as exc:
        raise ValueError(
            f"Failed to load profile '{profile_config_id}/{input_seeding_id}' "
            f"from '{filename}': {exc}"
        )

    return deserialize_profile(input_seeding["profile"])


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
    Load a result (metadata and lottery) from the file.
    
    Args:
        profile_config_id: Profile configuration ID
        input_seeding_id: Seeding ID for the input
        algorithm_result_id: Algorithm result ID
        filename: File to load from
        
    Returns:
        AlgorithmResult object containing metadata and lottery
    """
    data = load_file(filename)
    try:
        profile_config = _get_profile_config(data, profile_config_id)
        input_seeding = _get_input_seeding(profile_config, input_seeding_id)
        algorithm_results = _get_algorithm_results(input_seeding)
        algorithm_result = _get_algorithm_result(algorithm_results, algorithm_result_id)
    except KeyError as exc:
        raise ValueError(
            f"Failed to load result '{profile_config_id}/{input_seeding_id}/"
            f"{algorithm_result_id}' from '{filename}': {exc}"
        )
    
    metadata_record = algorithm_result["metadata"]
    return AlgorithmResult(
        metadata=AlgorithmResultMetadata(
            algorithm_seed=metadata_record["algorithm_seed"],
            algorithm_name=metadata_record["algorithm_name"],
            committee_size=metadata_record["committee_size"],
            exhaustive=metadata_record["exhaustive"],
        ),
        lottery=deserialize_weighted_candidate_sets_list(algorithm_result["lottery"]),
        properties=None,
    )


def load_result_lottery(
    profile_config_id: str,
    input_seeding_id: str,
    algorithm_result_id: str,
    filename: str = DEFAULT_FILENAME,
) -> list[WeightedCandidateSet]:
    """
    Load a result (list of WeightedCandidateSet) from the file.
    
    Args:
        profile_config_id: Profile configuration ID
        input_seeding_id: Seeding ID for the input
        algorithm_result_id: Algorithm result ID
        filename: File to load from
        
    Returns:
        List of WeightedCandidateSet objects
    """
    
    return load_result(
        profile_config_id=profile_config_id,
        input_seeding_id=input_seeding_id,
        algorithm_result_id=algorithm_result_id,
        filename=filename
    ).lottery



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
    try:
        profile_config = _get_profile_config(data, profile_config_id)
        input_seeding = _get_input_seeding(profile_config, input_seeding_id)
        algorithm_results = _get_algorithm_results(input_seeding)
        algorithm_result = _get_algorithm_result(algorithm_results, algorithm_result_id)
    except KeyError as exc:
        raise ValueError(
            f"Failed to load result '{profile_config_id}/{input_seeding_id}/"
            f"{algorithm_result_id}' from '{filename}': {exc}"
        )
    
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


    metadata_record = algorithm_result["metadata"]
    return AlgorithmResult(
        metadata=AlgorithmResultMetadata(
            algorithm_seed=metadata_record["algorithm_seed"],
            algorithm_name=metadata_record["algorithm_name"],
            committee_size=metadata_record["committee_size"],
            exhaustive=metadata_record["exhaustive"],
        ),
        lottery=deserialize_weighted_candidate_sets_list(algorithm_result["lottery"]),
        properties=properties,
    ), properties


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
    try:
        profile_config = _get_profile_config(data, profile_config_id)
    except KeyError as exc:
        raise ValueError(
            f"Failed to load profile config '{profile_config_id}' from '{filename}': {exc}"
        )
    return list(profile_config[INPUT_SEEDINGS_KEY].keys())


def get_algorithm_result_ids_list(
    profile_config_id: str,
    input_seeding_id: str | None,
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
        algorithm_results = _get_algorithm_results(input_seeding)
        for result_id, result_record in algorithm_results.items():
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

