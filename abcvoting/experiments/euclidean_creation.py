

import math
from typing import Callable, Optional

import random

from abcvoting.preferences import Profile
type Point = tuple[float,float]
PointGenerator = Callable[[int, Optional[int]], list[Point]]


def distance_2d(point1:Point, point2:Point):
    return math.sqrt((point2[0]-point1[0])**2 + (point2[1]-point1[1])**2)

def euclidean_nearest(
        num_voters:int,
        num_candidates: int,
        nearest_x:int,
        voters_positions: Callable[[int, int|None], list[Point]],
        candidates_positions: Callable[[int, int|None], list[Point]],
        seed: int,
) -> tuple[Profile, tuple[list[tuple[int, Point]], list[tuple[int, Point]]]]:
    profile = Profile(num_candidates)
    candidate_points = candidates_positions(num_candidates, seed)
    candidates = [(i, point) for i, point in enumerate(candidate_points)]
    voter_points = voters_positions(num_voters,seed+1)
    voters: list[tuple[int, Point]] = []
    for i, voter_point in enumerate(voter_points):
        sorted_candidates = sorted(candidates, key=lambda cand: distance_2d(cand[1], voter_point), reverse=True)
        approvals = sorted_candidates[:nearest_x]
        profile.add_voter(approvals)
        voters.append((i, voter_point))
    return (profile, (candidates, voters))



def euclidean_range(
        num_voters:int,
        num_candidates: int,
        range_x:float,
        voters_positions: Callable[[int, int|None], list[Point]],
        candidates_positions: Callable[[int, int|None], list[Point]],
        seed: int,
) -> tuple[Profile, tuple[list[tuple[int, Point]], list[tuple[int, Point]]]]:
    profile = Profile(num_candidates)
    candidate_points = candidates_positions(num_candidates, seed)
    candidates = [(i, point) for i, point in enumerate(candidate_points)]
    voter_points = voters_positions(num_voters,seed+1)
    voters: list[tuple[int, Point]] = []
    for i, voter_point in enumerate(voter_points):
        approvals = [vi for vi, point in filter(lambda cand: distance_2d(cand[1], voter_point) < range_x, candidates)]
        profile.add_voter(approvals)
        voters.append((i, voter_point))
    return (profile, (candidates, voters))


def gen_profile_asymatric_gausian(
        num_voters:int,
        num_candidates: int,
        seed: int|None) -> tuple[Profile, tuple[list[tuple[int, Point]], list[tuple[int, Point]]]]:
    if seed is None:
        seed = random.randint(0, 1000000)
    return euclidean_range(
        num_candidates=num_candidates,
        num_voters=num_voters,
        seed=seed,
        range_x=1.47,
        voters_positions=asymmetric_gaussians_model(),
        candidates_positions=asymmetric_gaussians_model(),
    )

def gen_uniform_square_profile(
        num_voters:int, 
        num_candidates: int,
        seed: int|None,
        r: float = 2.14,) -> tuple[Profile, tuple[list[tuple[int, Point]], list[tuple[int, Point]]]]:
    if seed is None:
        seed = random.randint(0, 1000000)
    return euclidean_range(
        num_candidates=num_candidates,
        num_voters=num_voters,
        seed=seed,
        range_x=r,
        voters_positions=uniform_square_model(),
        candidates_positions=uniform_square_model(),
    )

def gen_overlapping_squares_profile(
        num_voters:int,
        num_candidates: int,
        seed: int|None,
        r: float = 2.14) -> tuple[Profile, tuple[list[tuple[int, Point]], list[tuple[int, Point]]]]:
    if seed is None:
        seed = random.randint(0, 1000000)
    overlapping_squares_model = OverlappingSquaresModel()
    return euclidean_range(
        num_candidates=num_candidates,
        num_voters=num_voters,
        seed=seed,
        range_x=r,
        voters_positions=overlapping_squares_model.generate_voters,
        candidates_positions=overlapping_squares_model.generate_candidates,
    )

def gen_asymetric_distinct_gaussians_profile(
        num_voters:int,
        num_candidates: int,
        seed: int|None) -> tuple[Profile, tuple[list[tuple[int, Point]], list[tuple[int, Point]]]]:
    if seed is None:
        seed = random.randint(0, 1000000)
    return euclidean_range(
        num_candidates=num_candidates,
        num_voters=num_voters,
        seed=seed,
        range_x=1.47,
        voters_positions=distinct_asymmetric_gaussians_model(),
        candidates_positions=distinct_asymmetric_gaussians_model(),
    )



# ---------------------------
# RNG Utility
# ---------------------------

def _get_rng(seed: Optional[int]) -> random.Random:
    """Return a local RNG instance for reproducibility."""
    return random.Random(seed)


# ---------------------------
# Sampling Primitives
# ---------------------------

def _uniform_square(
    rng: random.Random,
    n: int,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float
) -> list[Point]:
    return [
        (rng.uniform(x_min, x_max), rng.uniform(y_min, y_max))
        for _ in range(n)
    ]


def _gaussian_2d(
    rng: random.Random,
    n: int,
    mean_x: float,
    mean_y: float,
    std: float
) -> list[Point]:
    return [
        (rng.gauss(mean_x, std), rng.gauss(mean_y, std))
        for _ in range(n)
    ]


# ---------------------------
# Distribution Implementations
# ---------------------------

def uniform_square_model() -> PointGenerator:
    """
    Uniform over [-3, 3] x [-3, 3]
    """

    def generator(n: int, seed: Optional[int] = None) -> list[Point]:
        rng = _get_rng(seed)
        return _uniform_square(rng, n, -3.0, 3.0, -3.0, 3.0)

    return generator


def asymmetric_gaussians_model(
    weight_majority: float = 0.7,
    mean_majority: Point = (-1.0, 0.0),
    mean_minority: Point = (1.0, 0.0),
    std: float = 0.8,
) -> PointGenerator:
    """
    Mixture of two Gaussians:
    - weight_majority from majority cluster
    - rest from minority cluster
    """

    def generator(n: int, seed: Optional[int] = None) -> list[Point]:
        rng = _get_rng(seed)

        n_majority = int(round(n * weight_majority))
        n_minority = n - n_majority

        pts_majority = _gaussian_2d(
            rng, n_majority, mean_majority[0], mean_majority[1], std
        )
        pts_minority = _gaussian_2d(
            rng, n_minority, mean_minority[0], mean_minority[1], std
        )

        points = pts_majority + pts_minority
        rng.shuffle(points)
        return points

    return generator


def distinct_asymmetric_gaussians_model(
    weight_majority: float = 0.7,
    mean_majority: Point = (-2.0, 0.0),
    mean_minority: Point = (2.0, 0.0),
    std: float = 0.8,
) -> PointGenerator:
    """
    Mixture of two Gaussians:
    - weight_majority from majority cluster
    - rest from minority cluster
    """

    def generator(n: int, seed: Optional[int] = None) -> list[Point]:
        rng = _get_rng(seed)

        n_majority = int(round(n * weight_majority))
        n_minority = n - n_majority

        pts_majority = _gaussian_2d(
            rng, n_majority, mean_majority[0], mean_majority[1], std
        )
        pts_minority = _gaussian_2d(
            rng, n_minority, mean_minority[0], mean_minority[1], std
        )

        points = pts_majority + pts_minority
        rng.shuffle(points)
        return points

    return generator
# ---------------------------
# Overlapping Squares Model
# ---------------------------

class OverlappingSquaresModel:
    """
    Generates points for two distinct populations:
    - voters
    - candidates

    This intentionally does NOT fit a single PointGenerator
    because the distributions differ by role.
    """

    def __init__(self):
        # Define squares
        self.voter_square = (-1.5, 3.0, -1.5, 3.0)
        self.candidate_square = (-3.0, 1.5, -3.0, 1.5)

    def generate_voters(self, n: int, seed: Optional[int] = None) -> list[Point]:
        rng = _get_rng(seed)
        return _uniform_square(rng, n, *self.voter_square)

    def generate_candidates(self, n: int, seed: Optional[int] = None) -> list[Point]:
        rng = _get_rng(seed)
        return _uniform_square(rng, n, *self.candidate_square)
