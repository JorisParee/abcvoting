#This block of code shows properties beloning to algorithms.

from datetime import datetime
from enum import Enum
from fractions import Fraction
from html.parser import HTMLParser
from itertools import combinations
from typing import Callable, Literal, cast

from narwhals import Datetime
import numpy as np
from pyparsing import line

from abcvoting.experiments.properties import _sort_fractional_committee_by_weight, averager_committee_size, expected_PAV_score, fractional_committee_accepted_candidates_share, fractional_committee_overlap_share, fractional_committee_own_unique_share, fractional_committee_shared_candidates_share, fractional_committees_l1_distance, fractional_committees_ln_distance, lottery_flow_distance, lottery_overlap_share, lottery_shared_candidates_share, lottery_own_unique_share, overlap_fraction_weights, profileCandidateApprovalOrder, subset_fraction, pointwiseMutualInformation, normalized_pointwiseMutualInformation, relative_risk, RiskDifference, Probability_difference
from abcvoting.experiments.store import DEFAULT_FILENAME, AlgorithmResult, InputSeeding, ResultProperties, get_algorithm_result_ids_list, get_input_seeding_comm_size_list, get_input_seeding_comm_size_list_from_data, get_input_seeding_ids_list, get_input_seeding_ids_list_from_data, get_profile_config_list, load_file, load_portioning_rule_fractional_committee_from_data, load_profile, load_profile_from_data, load_profile_positions_from_data, load_result_with_properties, load_profile_positions, load_portioning_rule_fractional_committee, load_result_with_properties_from_data
from abcvoting.experiments.plot import make_frac_committee_compare_fig, make_fractional_committee_fig, make_lottery_fig, make_mini_boxplot_fig, make_lottery_overlap_fig, make_correlation_heatmap_fig, make_approval_profile_fig, make_approval_ratios_fig, make_lindahl_equilibrium_fig, make_candidate_overlap_matrix_fig, make_euclidean_viz_fig, make_fractional_committee_histogram_fig, make_fractional_committee_distribution_histogram_fig
from abcvoting.randomized import Candidate, WeightedCandidateSet
from abcvoting.scores import thiele_score
from abcvoting.misc import rounded_fraction
from IPython.display import HTML, display
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from abcvoting.preferences import Profile

import re
import matplotlib.pyplot as plt
import base64
import io


# ============================================================================
# Constants
# ============================================================================

NO_ALGORITHM = "NO_ALGORITHM"  # Constant for displaying seed-level properties only

# ============================================================================
# Enumerations and Type Definitions
# ============================================================================

class properties_enum(Enum):
    EJR_PLUS_FRACTION = "Ejr_plus_fraction",
    PRICEABILITY_FRACTION = "priceability_fraction"
    SHANNON_ENTROPY = "shannon_entropy",
    FRACTIONAL_COMMITTEE = "fractional_committee",
    EXPECTED_COMMITTEE_SIZE = "expected_committee_size"
    EXPECTED_PAV_SCORE = "expected_pav_score"
    NR_OF_COMMITTEES = "nr_of_committees"
    LARGEST_COMMITTEE_WEIGHT = "largest_committee_weight"
    NINETYFIVE_PERCENT_COMMITTEE_COUNT = "ninentyfive_percent_committee_count" 
    NINETYNINE_PERCENT_COMMITTEE_COUNT = "ninetynine_percent_committee_count"
    LOTTERY_PLOTTED = "lottery_plotted"
    PAV_VIOLIN = "pav_violin"


    #COMPARISON PROPERTIES
    FRACTIONAL_L1_DISTANCE = "fractional_l1_distance",
    FRACTIONAL_L2_DISTANCE = "fractional_l2_distance",
    FRACTIONAL_L1_DISTANCE_PLOTTED = "fractional_l1_distance_plotted"
    FRACTIONAL_L2_DISTANCE_PLOTTED = "fractional_l2_distance_plotted"
    FRACTIONAL_COMMITTEE_OVERLAP = "fractional_committee_overlap"
    FRACTIONAL_COMMITTEE_OVERLAP_PLOTTED = "fractional_committee_overlap_plotted"
    LOTTERY_OVERLAP = "lottery_overlap"
    LOTTERY_OVERLAP_PLOTTED = "lottery_overlap_plotted"
    CORRELATION_HEATMAP_POINTWISE_MI = "correlation_heatmap_pointwise_mi"
    CORRELATION_HEATMAP_NORMALIZED_POINTWISE_MI = "correlation_heatmap_normalized_pointwise_mi"
    CORRELATION_HEATMAP_RELATIVE_RISK = "correlation_heatmap_relative_risk"
    CORRELATION_HEATMAP_RISK_DIFFERENCE = "correlation_heatmap_risk_difference"
    CORRELATION_HEATMAP_PROBABILITY_DIFFERENCE = "correlation_heatmap_probability_difference"
    CORRELATION_SCATTER_POINTWISE_MI = "correlation_scatter_pointwise_mi"
    CORRELATION_SCATTER_NORMALIZED_POINTWISE_MI = "correlation_scatter_normalized_pointwise_mi"
    CORRELATION_SCATTER_RELATIVE_RISK = "correlation_scatter_relative_risk"
    CORRELATION_SCATTER_RISK_DIFFERENCE = "correlation_scatter_risk_difference"
    CORRELATION_SCATTER_PROBABILITY_DIFFERENCE = "correlation_scatter_probability_difference"
    CORRELATION_SCATTER_POINTWISE_MI_OVERLAP = "correlation_scatter_pointwise_mi_overlap"
    CORRELATION_SCATTER_NORMALIZED_POINTWISE_MI_OVERLAP = "correlation_scatter_normalized_pointwise_mi_overlap"
    CORRELATION_SCATTER_RELATIVE_RISK_OVERLAP = "correlation_scatter_relative_risk_overlap"
    CORRELATION_SCATTER_RISK_DIFFERENCE_OVERLAP = "correlation_scatter_risk_difference_overlap"
    CORRELATION_SCATTER_PROBABILITY_DIFFERENCE_OVERLAP = "correlation_scatter_probability_difference_overlap"
    LOTTERY_FLOW_DISTANCE = "lottery_flow_distance"
    FRACTIONAL_OVERLAP_2 = "fractional_overlap_2"
    LOTTERY_OVERLAP_2 = "lottery_overlap_2"
    FRACTIONAL_OVERLAP_2_SIMPLE = "fractional_overlap_2_simple"
    LOTTERY_OVERLAP_2_SIMPLE = "lottery_overlap_2_simple"

    # Seed-level properties (not algorithm-specific)
    PROFILE_GRID = "profile_grid"
    APPROVAL_RATIOS = "approval_ratios"
    LINDAHL_EQUILIBRIUM = "lindahl_equilibrium"
    CANDIDATE_OVERLAP_MATRIX = "candidate_overlap_matrix"
    EUCLIDEAN_POSITIONS = "euclidean_positions"
    AVERAGE_APPROVALS_PER_VOTER = "average_approvals_per_voter"


    EUCLIDEAN_POSITIONS_WITH_FRACTIONAL_COMMITTEE = "euclidean_positions_with_fractional_committee"
    EUCLIDEAN_POSITIONS_ONLY_FRACTIONAL_COMMITTEE = "euclidean_positions_only_fractional_committee"
    FRACTIONAL_COMMITTEE_DISTRIBUTION_HISTOGRAM = "fractional_committee_distribution_histogram"
    ELECTION_DISTRIBUTION_HISTOGRAM = "election_distribution_histogram"

comparison_properties: list[properties_enum] = [
        properties_enum.FRACTIONAL_L1_DISTANCE, 
        properties_enum.FRACTIONAL_L2_DISTANCE, 
        properties_enum.FRACTIONAL_L1_DISTANCE_PLOTTED,
        properties_enum.FRACTIONAL_L2_DISTANCE_PLOTTED,
        properties_enum.FRACTIONAL_COMMITTEE_OVERLAP,
        properties_enum.FRACTIONAL_COMMITTEE_OVERLAP_PLOTTED,
        properties_enum.LOTTERY_OVERLAP,
        properties_enum.LOTTERY_OVERLAP_PLOTTED,
        properties_enum.CORRELATION_HEATMAP_POINTWISE_MI,
        properties_enum.CORRELATION_HEATMAP_NORMALIZED_POINTWISE_MI,
        properties_enum.CORRELATION_HEATMAP_RELATIVE_RISK,
        properties_enum.CORRELATION_HEATMAP_RISK_DIFFERENCE,
        properties_enum.CORRELATION_HEATMAP_PROBABILITY_DIFFERENCE,
        properties_enum.CORRELATION_SCATTER_POINTWISE_MI,
        properties_enum.CORRELATION_SCATTER_NORMALIZED_POINTWISE_MI,
        properties_enum.CORRELATION_SCATTER_RELATIVE_RISK,
        properties_enum.CORRELATION_SCATTER_RISK_DIFFERENCE,
        properties_enum.CORRELATION_SCATTER_PROBABILITY_DIFFERENCE,
        properties_enum.LOTTERY_FLOW_DISTANCE,
        properties_enum.FRACTIONAL_OVERLAP_2,
        properties_enum.LOTTERY_OVERLAP_2,
        properties_enum.FRACTIONAL_OVERLAP_2_SIMPLE,
        properties_enum.LOTTERY_OVERLAP_2_SIMPLE,
]


# Seed-level properties
seed_level_properties: list[properties_enum] = [
        properties_enum.PROFILE_GRID,
        properties_enum.APPROVAL_RATIOS,
        properties_enum.LINDAHL_EQUILIBRIUM,
        properties_enum.CANDIDATE_OVERLAP_MATRIX,
        properties_enum.EUCLIDEAN_POSITIONS,
        properties_enum.ELECTION_DISTRIBUTION_HISTOGRAM,
]
    

type results_summary =  dict[str, dict[str, tuple[AlgorithmResult | None, ResultProperties| None]]]
type comparison_results_summary = dict[properties_enum, dict[str, dict[str, list]]]

def display_properties_table(
        profile_config_id: str,
        file_name: str = DEFAULT_FILENAME,
        initial_seeding_config_ids: list[str] | None = None,
        initial_algorithms_config_ids: list[str] | None = None,
        committee_size_list: list[str] | None = None,
        propertie_list: list[properties_enum] = [properties_enum.EJR_PLUS_FRACTION, properties_enum.SHANNON_ENTROPY],
        only_averages: bool = False,
        collapse_seeds: bool = False,
        print_header:bool = True):

    data_table = generate_properties_datatable(
        profile_config_id,
        file_name,
        initial_seeding_config_ids,
        initial_algorithms_config_ids,
        committee_size_list,
        propertie_list,
        only_averages,
        display_header=print_header
    )

    pd.options.display.max_columns = None
    df = pd.DataFrame(data_table[1:], columns=data_table[0])

    html_str = df.to_html(escape=False, index=False)
    
    # Post-process if collapse_seeds is True
    if collapse_seeds and not only_averages:
        html_str = _add_collapsible_seeds(html_str, data_table[0])
    
    # Add styling
    styled_html = f"""
    <style>
        details {{ margin: 10px 0; border-left: 3px solid #ddd; padding-left: 10px; }}
        summary {{ cursor: pointer; font-weight: bold; user-select: none; }}
        summary:hover {{ text-decoration: underline; }}
    </style>
    {html_str}
    """
    
    display(HTML(styled_html))
    
class _RowTdParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.td_texts: list[str] = []
        self._td_depth = 0
        self._capture = False
        self._current: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "td":
            self._td_depth += 1
            if self._td_depth == 1:
                self._capture = True
                self._current = []

    def handle_endtag(self, tag):
        if tag.lower() == "td":
            if self._td_depth == 1:
                self.td_texts.append("".join(self._current).strip())
                self._capture = False
            self._td_depth -= 1

    def handle_data(self, data):
        if self._capture:
            self._current.append(data)

def _extract_top_level_td_texts(row: str) -> list[str]:
    parser = _RowTdParser()
    parser.feed(row)
    parser.close()
    return parser.td_texts

def _add_collapsible_seeds(html_str: str, headers: list[str]) -> str:
    ncols = len(headers)

    prefix, sep, rest = html_str.partition("<tbody>")
    if not sep:
        return html_str

    tbody, sep2, suffix = rest.rpartition("</tbody>")
    if not sep2:
        return html_str

    rows = re.findall(r"(<tr>.*?</tr>)", tbody, flags=re.DOTALL)

    def is_seed_row(row: str) -> bool:
        cells = _extract_top_level_td_texts(row)
        if len(cells) < 3:
            return False
        return bool(re.fullmatch(r"seed\d+", cells[2].strip()))

    def is_average_row(row: str) -> bool:
        cells = _extract_top_level_td_texts(row)
        if len(cells) < 3:
            return False
        return bool(re.fullmatch(r"average:\d+", cells[2].strip()))

    new_rows: list[str] = []
    seed_rows: list[str] = []

    def flush_seed_rows() -> None:
        nonlocal seed_rows
        if not seed_rows:
            return
        inner_table = "".join(seed_rows)
        new_rows.append(
            "<tr>"
            f"<td colspan=\"{ncols}\" style=\"padding: 0; border: none;\">"
            "<details>"
            "<summary style=\"font-weight: bold; cursor: pointer;\">"
            "Show individual seed results"
            "</summary>"
            "<table style=\"border-collapse: collapse; width: 100%;\">"
            f"{inner_table}"
            "</table>"
            "</details>"
            "</td>"
            "</tr>"
        )
        seed_rows = []

    seeding = False
    for row in rows:
        if is_average_row(row):
            flush_seed_rows()
            seeding = False

        if is_seed_row(row) or seeding:
            seed_rows.append(row)
            seeding = True
            continue
            
        new_rows.append(row)

    flush_seed_rows()

    return prefix + "<tbody>" + "".join(new_rows) + "</tbody>" + suffix



def generate_properties_datatable(
        profile_config_id: str,
        file_name: str = DEFAULT_FILENAME,
        initial_seeding_config_ids: list[str] | None = None,
        initial_algorithms_config_ids: list[str] | None = None,
        initial_committee_size_list: list[str] | None = None,
        propertie_list: list[properties_enum] = [properties_enum.EJR_PLUS_FRACTION, properties_enum.SHANNON_ENTROPY],
        only_averages:bool = False,
        display_header:bool = True,
        print_progress:bool = False,
):
    print(f"table for profile {profile_config_id} with comm_sizes {initial_committee_size_list} from file {file_name} with algorithm_request {initial_algorithms_config_ids}")

    data = load_file(file_name)

    #get all seedings for current profile and filter if set is given
    seeding_config_ids = get_input_seeding_ids_list_from_data(profile_config_id=profile_config_id, filename=file_name, data=data)
    if initial_seeding_config_ids is not None:
        seeding_config_ids = list(initial_seeding_config_ids)


    committee_size_list = get_input_seeding_comm_size_list_from_data(profile_config_id=profile_config_id, input_seeding_id=None, filename=file_name, data=data)
    if initial_committee_size_list is not None:
        committee_size_list = list(initial_committee_size_list)
        

    #Get all algorithms in dataset
    algorithms_config_ids_exist = [properties for properties,_ in get_algorithm_result_ids_list(profile_config_id=profile_config_id, input_seeding_id=None, filename=file_name, comm_size_list=committee_size_list)]
    algorithms_config_ids = algorithms_config_ids_exist
    #Filter out algorithms if only a selection is requested
    if initial_algorithms_config_ids is not None:
        algorithms_config_ids = initial_algorithms_config_ids
        # # Check if NO_ALGORITHM is requested
        # if NO_ALGORITHM in initial_algorithms_config_ids:
        #     algorithms_config_ids = [NO_ALGORITHM] + [alg for alg in algorithms_config_ids if alg != NO_ALGORITHM]
        # else:
        #     algorithms_config_ids = list(set(algorithms_config_ids) & set(initial_algorithms_config_ids))
        if "lindahl_equilibrium" in initial_algorithms_config_ids:
            algorithms_config_ids = [f"lindahl_equilibrium_{comm_size}" for comm_size in committee_size_list] + [alg for alg in algorithms_config_ids if alg != "lindahl_equilibrium"]
        if "ALL" in initial_algorithms_config_ids:
            algorithms_config_ids = [alg for alg in algorithms_config_ids if alg != "ALL"]
            algorithms_config_ids += algorithms_config_ids_exist
        if "SOFTMAX_ALL" in initial_algorithms_config_ids:
            algorithms_config_ids = [alg for alg in algorithms_config_ids if alg != "SOFTMAX_ALL"]
            algorithms_config_ids += [alg for alg in algorithms_config_ids_exist if "softmax-gl-sampling" in alg or "gjcr-sampling" in alg]
        if "UNIFORM_ALL" in initial_algorithms_config_ids:
            algorithms_config_ids = [alg for alg in algorithms_config_ids if alg != "UNIFORM_ALL"]
            algorithms_config_ids += [alg for alg in algorithms_config_ids_exist if "uniform-sampling" in alg]
        algorithms_config_ids = list(dict.fromkeys(algorithms_config_ids))  # Remove duplicates while preserving order
        algorithms_config_ids.sort(key=lambda x: (x != NO_ALGORITHM, x != "lindahl_equilibrium", x))  # Ensure NO_ALGORITHM is first if present
    # Check if NO_ALGORITHM is in the list
    has_no_algorithm = NO_ALGORITHM in algorithms_config_ids
    

    #retrieve all properties data
    results: results_summary = {alg_id: {seeding_id: (None, None) for seeding_id in seeding_config_ids} for alg_id in algorithms_config_ids }
    comparison_results: comparison_results_summary = {compare_prop: {alg_id: {alg2_id: [] for alg2_id in algorithms_config_ids} for alg_id in algorithms_config_ids} for compare_prop in comparison_properties}
    profiles: dict[str, Profile] = {}
    seed_positions: dict[str, tuple[list[tuple[int, tuple[float, float]]], list[tuple[int, tuple[float, float]]]] | None] = {}
    

    for seeding_config_id in seeding_config_ids:
        profiles[seeding_config_id] = load_profile_from_data(data=data, profile_config_id= profile_config_id, input_seeding_id=seeding_config_id,filename= file_name)
        seed_positions[seeding_config_id] = load_profile_positions_from_data(data=data,profile_config_id=profile_config_id,input_seeding_id= seeding_config_id,filename= file_name)
        
        for alg in algorithms_config_ids:
            if alg == NO_ALGORITHM:
                # For NO_ALGORITHM, don't load algorithm results
                results[alg][seeding_config_id] = (None, None)
            elif alg.startswith("lindahl_equilibrium"):
                comm_size = int(alg.split("_")[-1])
                fractional_lindahl = load_portioning_rule_fractional_committee_from_data(data=data,profile_config_id=profile_config_id, input_seeding_id=seeding_config_id, filename=file_name, rule_name="lindahl_equilibrium", comm_size=comm_size)
                props = ResultProperties(
                    saved_at=datetime.now(),
                    ordered_fractional_committee=_sort_fractional_committee_by_weight(fractional_lindahl),
                )
                results[alg][seeding_config_id] = (None, props)
            elif alg in algorithms_config_ids_exist:
                result, properties = load_result_with_properties_from_data(data=data,profile_config_id=profile_config_id, input_seeding_id=seeding_config_id, algorithm_result_id=alg, filename=file_name)
                results[alg][seeding_config_id] = (result, properties)
            else:
                results[alg][seeding_config_id] = (None, None)

    #initialize
    nr_columns = len(algorithms_config_ids)+2
    row = 0
    data_table:list[list[str]] = []

    if display_header:
        columns = ["property", "seeding"] + algorithms_config_ids

        data_table.append(columns)
        row += 1

    data_table.append([""]*nr_columns)
  
    #keep record of all encountered properties
    previous_prop: properties_enum| Literal["final_avg"] | None = None
    previous_compare_alg: str = "starting_should_never_access_this_index"
    final_signal: Literal["final_avg"] = "final_avg"
    properties_loop: list[properties_enum | Literal["final_avg"]] = [*propertie_list, final_signal]

    for property in properties_loop:

        nested_algorithms_loop_ids = ["NO_COMPARE_ALG"]
        if property in comparison_properties:
            nested_algorithms_loop_ids = algorithms_config_ids


        for alg2 in nested_algorithms_loop_ids:


            # first check if we need to conclude previous property
            if previous_prop is not None and previous_prop != final_signal:
                #encountered a new property. show an average
                col = 2
                data_table.append([""]*nr_columns)
                row +=1
                data_table[row][1] = "average:"

                first = True
                for alg in algorithms_config_ids:
                    cell_result = ""

                    if previous_prop == properties_enum.EUCLIDEAN_POSITIONS:
                        cell_result = display_euclidean_positions(seed_positions)
                    if previous_prop == properties_enum.AVERAGE_APPROVALS_PER_VOTER:
                        cell_result = display_average_approvals_per_voter_average(profiles=profiles, first=first)
                        
                    # Skip algorithm-specific averages for NO_ALGORITHM
                    if alg == NO_ALGORITHM:
                        if previous_prop == properties_enum.EUCLIDEAN_POSITIONS_ONLY_FRACTIONAL_COMMITTEE:
                            cell_result = display_euclidean_positions(seed_positions=seed_positions)
                        elif previous_prop == properties_enum.ELECTION_DISTRIBUTION_HISTOGRAM:
                            cell_result = display_election_distribution_histogram(positions=seed_positions)
                        elif previous_prop == properties_enum.FRACTIONAL_COMMITTEE_DISTRIBUTION_HISTOGRAM:
                            cell_result = display_election_distribution_histogram(positions=seed_positions)
                    else:                    
                    #print averages


                        if previous_prop == properties_enum.EJR_PLUS_FRACTION:
                            cell_result = display_EJR_plus_fraction_average(results, alg, first=first)
                        elif previous_prop == properties_enum.SHANNON_ENTROPY:
                            cell_result = display_shannon_average(results, alg, first= first)
                        elif previous_prop == properties_enum.EXPECTED_COMMITTEE_SIZE:
                            cell_result = display_expected_committee_size_average(results, alg, first, )
                        elif previous_prop == properties_enum.EXPECTED_PAV_SCORE:
                            cell_result = display_expected_pav_score_average(results, current_alg=alg, first=first)
                        elif previous_prop == properties_enum.PAV_VIOLIN:
                            cell_result = display_pav_violin_average(results, profiles, current_alg=alg, first=first)
                        elif previous_prop == properties_enum.PRICEABILITY_FRACTION:
                            cell_result = display_priceability_fraction_average(results, alg, first)
                        elif previous_prop == properties_enum.EUCLIDEAN_POSITIONS_WITH_FRACTIONAL_COMMITTEE:
                            cell_result = display_euclidean_positions_with_fractional_committee_average(results[alg], seed_positions, )
                        elif previous_prop == properties_enum.EUCLIDEAN_POSITIONS_ONLY_FRACTIONAL_COMMITTEE:
                            cell_result = display_euclidean_positions_with_fractional_committee_average(results[alg], seed_positions, winners_only=True)
                        elif previous_prop == properties_enum.FRACTIONAL_COMMITTEE_DISTRIBUTION_HISTOGRAM:
                            cell_result = display_fractional_committee_distribution_histogram(results[alg], seed_positions)
                        elif previous_prop == properties_enum.FRACTIONAL_L1_DISTANCE:
                            cell_result = display_fractional_ln_distance_average(n= previous_prop, propertylist=comparison_results[previous_prop], alg1=alg, alg2=previous_compare_alg, first=first)
                        elif previous_prop == properties_enum.FRACTIONAL_L2_DISTANCE:
                            cell_result = display_fractional_ln_distance_average(n=previous_prop, propertylist=comparison_results[previous_prop], alg1=alg, alg2=previous_compare_alg, first=first,)
                        elif previous_prop == properties_enum.FRACTIONAL_L1_DISTANCE_PLOTTED:
                            cell_result = display_fractional_ln_distance_average(n = previous_prop, propertylist=comparison_results[previous_prop], alg1=alg, alg2=previous_compare_alg, first=first)
                        elif previous_prop == properties_enum.FRACTIONAL_L2_DISTANCE_PLOTTED:
                            cell_result = display_fractional_ln_distance_average(n = previous_prop, propertylist=comparison_results[previous_prop], alg1=alg, alg2=previous_compare_alg, first=first)
                        elif previous_prop == properties_enum.FRACTIONAL_COMMITTEE_OVERLAP:
                            cell_result = display_fractional_committee_overlap_average(comparison_results[previous_prop], alg, previous_compare_alg, first=first)
                        elif previous_prop == properties_enum.FRACTIONAL_COMMITTEE_OVERLAP_PLOTTED:
                            cell_result = display_fractional_committee_overlap_average(comparison_results[previous_prop], alg, previous_compare_alg, first=first)
                        elif previous_prop == properties_enum.FRACTIONAL_OVERLAP_2:
                            cell_result = display_fractional_committee_overlap_2_average(comparison_results[previous_prop], alg, previous_compare_alg, first=first)
                        elif previous_prop == properties_enum.FRACTIONAL_OVERLAP_2_SIMPLE:
                            cell_result = display_fractional_committee_overlap_2_average(comparison_results[previous_prop], alg, previous_compare_alg, first=first,graphs=False)
                        elif previous_prop == properties_enum.LOTTERY_OVERLAP:
                            cell_result = display_lottery_overlap_average(comparison_results[previous_prop], alg, previous_compare_alg, first=first)
                        elif previous_prop == properties_enum.LOTTERY_OVERLAP_PLOTTED:
                            cell_result = display_lottery_overlap_average(comparison_results[previous_prop], alg, previous_compare_alg, first=first)
                        elif previous_prop == properties_enum.LOTTERY_OVERLAP_2:
                            cell_result = display_lottery_overlap_2_average(comparison_results[previous_prop], alg, previous_compare_alg, first=first)
                        elif previous_prop == properties_enum.LOTTERY_OVERLAP_2_SIMPLE:
                            cell_result = display_lottery_overlap_2_average(comparison_results[previous_prop], alg, previous_compare_alg, first=first,graph=False)
                        elif previous_prop == properties_enum.NR_OF_COMMITTEES:
                            cell_result = display_nr_of_committees_average(results[alg], first=first)
                        elif previous_prop == properties_enum.LARGEST_COMMITTEE_WEIGHT:
                            cell_result = display_largest_committee_weight_average(results[alg], first=first)
                        elif previous_prop == properties_enum.NINETYFIVE_PERCENT_COMMITTEE_COUNT:
                            cell_result = display_x_percent_committee_weight_average(results[alg], x = .95, first=first)
                        elif previous_prop == properties_enum.NINETYNINE_PERCENT_COMMITTEE_COUNT:
                            cell_result = display_x_percent_committee_weight_average(results[alg], x = .99, first=first)
                        elif previous_prop == properties_enum.LOTTERY_FLOW_DISTANCE:
                            cell_result = display_lottery_flow_distance_average(comparison_results[previous_prop], alg, previous_compare_alg, first=first)
                        elif previous_prop in [
                                properties_enum.CORRELATION_SCATTER_POINTWISE_MI,
                                properties_enum.CORRELATION_SCATTER_NORMALIZED_POINTWISE_MI,
                                properties_enum.CORRELATION_SCATTER_RELATIVE_RISK,
                                properties_enum.CORRELATION_SCATTER_RISK_DIFFERENCE,
                                properties_enum.CORRELATION_SCATTER_PROBABILITY_DIFFERENCE,
                                properties_enum.CORRELATION_SCATTER_POINTWISE_MI_OVERLAP,
                                properties_enum.CORRELATION_SCATTER_NORMALIZED_POINTWISE_MI_OVERLAP,
                                properties_enum.CORRELATION_SCATTER_RELATIVE_RISK_OVERLAP,
                                properties_enum.CORRELATION_SCATTER_RISK_DIFFERENCE_OVERLAP,
                                properties_enum.CORRELATION_SCATTER_PROBABILITY_DIFFERENCE_OVERLAP
                            ]:
                            cell_result = display_candidate_pair_measure_scatter_average(results, profiles, previous_prop, alg, previous_compare_alg, first)

            
                    data_table[row][col] = cell_result
                    col +=1
                    first = False
            if print_progress:
                print(f"Finished datatable generation for property {previous_prop}")
            previous_prop = property 
            previous_compare_alg = alg2

            if property == final_signal:
                continue

            # Skip comparison row setup for NO_ALGORITHM or seed-level properties
            if alg2 != "NO_COMPARE_ALG" and property not in seed_level_properties:
                data_table.append([""]*nr_columns)
                row += 1
                data_table[row][0] = f"compare:{alg2}"
        
            #display new row for the new property
            data_table.append([""]*nr_columns)
            row +=1
            data_table[row][0] = property.name

            #Loop through all seedings
            for seeding_config_id in seeding_config_ids:

                if only_averages == False:
                    data_table.append([""]*nr_columns)
                    row += 1
                    data_table[row][1] = seeding_config_id
                col = 2
                first = True
                for alg in algorithms_config_ids:
                    cell_result = ""

                    # Handle seed-level properties
                    if property in seed_level_properties:
                        if not only_averages:
                            
                        
                            # Display seed-level property
                            if property == properties_enum.PROFILE_GRID:
                                cell_result = display_profile_grid(profiles[seeding_config_id])
                            elif property == properties_enum.APPROVAL_RATIOS:
                                cell_result = display_approval_ratios(profiles[seeding_config_id])
                            elif property == properties_enum.LINDAHL_EQUILIBRIUM:
                                # Get the first committee size or skip if none
                                comm_sizes = [cs for cs in committee_size_list]
                                if comm_sizes:
                                    cell_result = display_lindahl_equilibrium(
                                        profile_config_id=profile_config_id,
                                        seeding_id=seeding_config_id,
                                        comm_size=int(comm_sizes[0]),
                                        profile=profiles[seeding_config_id],
                                        file_name=file_name
                                    )
                                else:
                                    cell_result = "-"
                            elif property == properties_enum.CANDIDATE_OVERLAP_MATRIX:
                                cell_result = display_candidate_overlap(profiles[seeding_config_id])
                            elif property == properties_enum.EUCLIDEAN_POSITIONS:
                                cell_result = display_euclidean_positions_fig(
                                    seed_positions.get(seeding_config_id)
                                )
                            elif property == properties_enum.FRACTIONAL_COMMITTEE_DISTRIBUTION_HISTOGRAM:
                                cell_result = display_fractional_committee_distribution_histogram({seeding_config_id: results[alg][seeding_config_id]}, {seeding_config_id: seed_positions[seeding_config_id]})
                            elif property == properties_enum.AVERAGE_APPROVALS_PER_VOTER:
                                cell_result = display_average_approvals_per_voter(profiles[seeding_config_id])
                        
                        if only_averages == False:
                            data_table[row][col] = cell_result
                        col += 1
                        first = False
                        continue

                    # Handle algorithm-specific properties
                    res, properties = results[alg][seeding_config_id]
                    dist_obj = None
                    if res is None and properties is None:
                        col += 1
                        continue


                    if properties is not None:
                            
                            if property == properties_enum.FRACTIONAL_COMMITTEE_OVERLAP:
                                dist_obj = display_fractional_committee_overlap(properties1=properties, properties2=results[alg2][seeding_config_id][1])
                            elif property == properties_enum.FRACTIONAL_COMMITTEE_OVERLAP_PLOTTED:
                                dist_obj = display_fractional_committee_overlap(properties1=properties, properties2=results[alg2][seeding_config_id][1], plot=True, profile=profiles[seeding_config_id])
                            elif property == properties_enum.FRACTIONAL_OVERLAP_2:
                                dist_obj = display_fractional_committee_overlap_2(properties1=properties, properties2=results[alg2][seeding_config_id][1])
                            elif property == properties_enum.FRACTIONAL_OVERLAP_2_SIMPLE:
                                dist_obj = display_fractional_committee_overlap_2(properties1=properties, properties2=results[alg2][seeding_config_id][1], plot=False)
                            elif property == properties_enum.FRACTIONAL_L1_DISTANCE:
                                dist_obj = display_fractional_ln_distance(n = 1, plot = False, properteis_1= properties, properties_2=results[alg2][seeding_config_id][1])
                            elif property == properties_enum.FRACTIONAL_L2_DISTANCE:
                                dist_obj = display_fractional_ln_distance(n = 2, plot = False, properteis_1= properties, properties_2=results[alg2][seeding_config_id][1])
                            elif property == properties_enum.FRACTIONAL_L1_DISTANCE_PLOTTED:
                                dist_obj = display_fractional_ln_distance(n = 1, properteis_1= properties, properties_2=results[alg2][seeding_config_id][1], plot = True, profile=profiles[seeding_config_id])
                            elif property == properties_enum.FRACTIONAL_L2_DISTANCE_PLOTTED:
                                dist_obj = display_fractional_ln_distance(n=2, properteis_1= properties, properties_2=results[alg2][seeding_config_id][1], plot = True, profile=profiles[seeding_config_id])
                            
                            if not only_averages:

                                if property == properties_enum.EJR_PLUS_FRACTION:
                                    cell_result = display_EJR_fraction(properties) 
                                elif property == properties_enum.SHANNON_ENTROPY:
                                    cell_result = display_shannon_entropy(properties)
                                elif property == properties_enum.FRACTIONAL_COMMITTEE:
                                    cell_result = display_fractional_committee(profiles[seeding_config_id],properties, first = first)
                                elif property == properties_enum.EXPECTED_COMMITTEE_SIZE:
                                    cell_result = display_expected_committee_size(properties )
                                elif property == properties_enum.EXPECTED_PAV_SCORE:
                                    cell_result = display_expected_pav_score(properties)
                                elif property == properties_enum.PAV_VIOLIN:
                                    cell_result = display_pav_violin(res, profiles[seeding_config_id], first)
                                elif property == properties_enum.PRICEABILITY_FRACTION:
                                    cell_result = display_priceability_fraction(properties)
                                elif property == properties_enum.EUCLIDEAN_POSITIONS_WITH_FRACTIONAL_COMMITTEE:
                                    cell_result = display_euclidean_positions_with_fractional_committee(seed_positions.get(seeding_config_id), properties.ordered_fractional_committee)
                                elif property == properties_enum.FRACTIONAL_L1_DISTANCE:
                                    dist_obj = display_fractional_ln_distance(n = 1, plot = False, properteis_1= properties, properties_2=results[alg2][seeding_config_id][1])
                                elif property == properties_enum.FRACTIONAL_L2_DISTANCE:
                                    dist_obj = display_fractional_ln_distance(n = 2, plot = False, properteis_1= properties, properties_2=results[alg2][seeding_config_id][1])
                                elif property == properties_enum.FRACTIONAL_L1_DISTANCE_PLOTTED:
                                    dist_obj = display_fractional_ln_distance(n = 1, properteis_1= properties, properties_2=results[alg2][seeding_config_id][1], plot = True, profile=profiles[seeding_config_id])
                                elif property == properties_enum.FRACTIONAL_L2_DISTANCE_PLOTTED:
                                    dist_obj = display_fractional_ln_distance(n=2, properteis_1= properties, properties_2=results[alg2][seeding_config_id][1], plot = True, profile=profiles[seeding_config_id])
                                
                    if res is not None:

                        if property == properties_enum.LOTTERY_OVERLAP:
                            dist_obj = display_lottery_overlap(result1=res, result2=results[alg2][seeding_config_id][0])
                        elif property == properties_enum.LOTTERY_OVERLAP_2:
                            dist_obj = display_lottery_overlap_2(result1=res, result2=results[alg2][seeding_config_id][0])
                        elif property == properties_enum.LOTTERY_OVERLAP_2_SIMPLE:
                            dist_obj = display_lottery_overlap_2(result1=res, result2=results[alg2][seeding_config_id][0], plot=False)
                        elif property == properties_enum.LOTTERY_OVERLAP_PLOTTED:
                            dist_obj = display_lottery_overlap(result1=res, result2=results[alg2][seeding_config_id][0], plot=True, profile=profiles[seeding_config_id])
                        elif property == properties_enum.LOTTERY_FLOW_DISTANCE:
                            dist_obj = display_lottery_flow_distance(result1=res, result2=results[alg2][seeding_config_id][0])

                        if not only_averages:
                            
                    
                            if property == properties_enum.CORRELATION_HEATMAP_POINTWISE_MI:
                                cell_result = display_correlation_heatmap(result=res, profile=profiles[seeding_config_id], correlation_func=pointwiseMutualInformation, first=first)
                            elif property == properties_enum.CORRELATION_HEATMAP_NORMALIZED_POINTWISE_MI:
                                cell_result = display_correlation_heatmap(result=res, profile=profiles[seeding_config_id], correlation_func=normalized_pointwiseMutualInformation, first=first, color_range=(-1.0, 1.0))
                            elif property == properties_enum.CORRELATION_HEATMAP_RELATIVE_RISK:
                                cell_result = display_correlation_heatmap(result=res, profile=profiles[seeding_config_id], correlation_func=relative_risk, first=first, color_range=(0.0, None), center=1.0)
                            elif property == properties_enum.CORRELATION_HEATMAP_RISK_DIFFERENCE:
                                cell_result = display_correlation_heatmap(result=res, profile=profiles[seeding_config_id], correlation_func=RiskDifference, first=first, color_range=(-1.0, 1.0))
                            elif property == properties_enum.CORRELATION_HEATMAP_PROBABILITY_DIFFERENCE:
                                cell_result = display_correlation_heatmap(result=res, profile=profiles[seeding_config_id], correlation_func=Probability_difference, first=first, color_range=(-1.0, 1.0))  
                            elif property == properties_enum.NR_OF_COMMITTEES:
                                cell_result = display_nr_of_committees(res)
                            elif property == properties_enum.LARGEST_COMMITTEE_WEIGHT:
                                cell_result = display_largest_committee_weight(res)
                            elif property == properties_enum.LOTTERY_PLOTTED:
                                cell_result = display_lottery(result1=res, profile=profiles[seeding_config_id])
                            elif property == properties_enum.NINETYFIVE_PERCENT_COMMITTEE_COUNT:
                                cell_result = display_x_percent_committee_weight(res, x = .95)
                            elif property == properties_enum.NINETYNINE_PERCENT_COMMITTEE_COUNT:
                                cell_result = display_x_percent_committee_weight(res, x = .99)
                            elif previous_prop in [
                                    properties_enum.CORRELATION_SCATTER_POINTWISE_MI,
                                    properties_enum.CORRELATION_SCATTER_NORMALIZED_POINTWISE_MI,
                                    properties_enum.CORRELATION_SCATTER_RELATIVE_RISK,
                                    properties_enum.CORRELATION_SCATTER_RISK_DIFFERENCE,
                                    properties_enum.CORRELATION_SCATTER_PROBABILITY_DIFFERENCE,
                                    properties_enum.CORRELATION_SCATTER_POINTWISE_MI_OVERLAP,
                                    properties_enum.CORRELATION_SCATTER_NORMALIZED_POINTWISE_MI_OVERLAP,
                                    properties_enum.CORRELATION_SCATTER_RELATIVE_RISK_OVERLAP,
                                    properties_enum.CORRELATION_SCATTER_RISK_DIFFERENCE_OVERLAP,
                                    properties_enum.CORRELATION_SCATTER_PROBABILITY_DIFFERENCE_OVERLAP
                                ]:
                                cell_result = display_candidate_pair_measure_scatter_selector(property, res, results, profiles, alg, alg2, seeding_config_id,first)

                    if dist_obj is not None:
                        cell_result = dist_obj[0]
                        if dist_obj[1] is not None:
                            comparison_results[property][alg][alg2].append(dist_obj[1])
                        
                    if only_averages == False:
                        if cell_result is None:
                            cell_result = "Error, none cell result"
                        data_table[row][col] = cell_result
                        col +=1


                    first = False

                
    return data_table

def display_fractional_committee(profile: Profile, properties: ResultProperties, first):
    frac_comm = properties.ordered_fractional_committee
    if frac_comm is None:
        return "-"
    order = profileCandidateApprovalOrder(profile)
    return make_fractional_committee_fig(fractional_committee=frac_comm, show_y_axis=first, candidate_order=order)

    

def display_shannon_entropy(properties: ResultProperties):
    return f"{properties.shannon_entropy:.3f}"

def display_shannon_average(properties_list: results_summary, current_alg: str, first: bool):
    return display_avg_float_value(properties_list=properties_list, current_alg=current_alg, first=first, 
                                propgetter=lambda alg, prop: None if prop.shannon_entropy is None else float(prop.shannon_entropy), y_axis_min=float(0), y_axis_max=True)

def display_EJR_fraction(properties: ResultProperties):
    return f"{float(properties.EJR_plus_fraction):.3f}" if properties.EJR_plus_fraction is not None else "-"

def display_EJR_plus_fraction_average(properties_list: results_summary, current_alg: str, first: bool):
    return display_avg_float_value(properties_list=properties_list, current_alg=current_alg, first=first, propgetter=lambda res, prop: None if prop.EJR_plus_fraction is None else float(prop.EJR_plus_fraction), y_axis_min=float(0), y_axis_max=float(1))
    

def display_priceability_fraction(properties: ResultProperties):
    return f"{float(properties.priceable_fraction):.3f}" if properties.priceable_fraction is not None else "-"

def display_priceability_fraction_average(properties_list: results_summary, current_alg: str, first: bool):
    return display_avg_float_value(properties_list=properties_list, current_alg=current_alg, first=first, propgetter=lambda res, prop: None if prop.priceable_fraction is None else float(prop.priceable_fraction), y_axis_min=float(0), y_axis_max=float(1))


def display_correlation_heatmap(result: AlgorithmResult, profile: Profile, correlation_func: Callable[[Candidate, Candidate, list[WeightedCandidateSet]], float], first: bool, color_range:tuple[float|None, float|None] = (None, None), center: float | None = None):
    if result is None or result.lottery is None:
        return "-"
    order = profileCandidateApprovalOrder(profile)
    return make_correlation_heatmap_fig(lottery=result.lottery, correlation_index_function=correlation_func, profile=profile, candidate_order=order, show_y_label=first, color_range=color_range, center=center)


def _candidate_pairs_from_profile(profile: Profile) -> list[tuple[Candidate, Candidate]]:
    candidates = list(profile.candidates)
    return list(combinations(candidates, 2))


def _candidate_pair_coordinates(profile: Profile,
                                candidate_pairs: list[tuple[Candidate, Candidate]],
                                measure_x: Callable[..., float],
                                measure_y: Callable[..., float],
                                x_args: tuple = (),
                                x_kwargs: dict | None = None,
                                y_args: tuple = (),
                                y_kwargs: dict | None = None) -> list[tuple[float, float]]:
    x_kwargs = x_kwargs or {}
    y_kwargs = y_kwargs or {}
    coordinates: list[tuple[float, float]] = []
    for c1, c2 in candidate_pairs:
        try:
            x_value = measure_x(c1, c2, *x_args, **x_kwargs)
            y_value = measure_y(c1, c2, *y_args, **y_kwargs)
            if  x_value is None or not np.isfinite(x_value) or y_value is None or not np.isfinite(y_value):
                continue
            coordinates.append((float(x_value), float(y_value)))
        except Exception:
            continue
    return coordinates


def _candidate_overlap_ratio(profile: Profile, c1: Candidate, c2: Candidate) -> float:
    c1_weight = 0.0
    c2_weight = 0.0
    both_weight = 0.0
    for voter in profile:
        approved_c1 = c1 in voter.approved
        approved_c2 = c2 in voter.approved
        if approved_c1:
            c1_weight += float(voter.weight)
        if approved_c2:
            c2_weight += float(voter.weight)
        if approved_c1 and approved_c2:
            both_weight += float(voter.weight)

    if c1_weight == 0 or c2_weight == 0:
        return 0.0
    return float((both_weight / c1_weight + both_weight / c2_weight) / 2.0)


def _make_candidate_pair_scatter_fig(coordinates: list[tuple[float, float]], x_label: str, y_label: str, show_y_axis: bool = False, show_x_axis: bool = True, figsize: tuple[int, int] = (3, 3)) -> str:
    if not coordinates:
        return "-"

    xs, ys = zip(*coordinates)
    fig, ax = plt.subplots(figsize=(figsize[0], figsize[1]))
    ax.scatter(xs, ys, s=10, alpha=0.7, color="#2c7fb8")
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    line_min = min(x_min, y_min)
    line_max = max(x_max, y_max)
    ax.plot([x_min, x_max], [y_min, y_max], color="gray", linestyle="--", linewidth=0.8, alpha=0.7)

    x_pad, y_pad = 0.1, 0.1
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)
    ax.set_xlabel(x_label, fontsize=8)
    ax.set_ylabel(y_label, fontsize=8 if show_y_axis else 0)
    ax.set_title("", fontsize=8)
    if not show_x_axis:
        ax.set_xticks([])
    if not show_y_axis:
        ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect('auto')
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    return f'<img src="data:image/png;base64,{img_base64}" width="{figsize[0]*100}" height="{figsize[1]*100}"/>'


def display_candidate_pair_measure_scatter(result: AlgorithmResult | None,
                                           compare_result: AlgorithmResult | None,
                                           profile: Profile | None,
                                           measure_x: Callable[..., float],
                                           measure_y: Callable[..., float],
                                           x_label: str,
                                           y_label: str,
                                           first: bool,
                                           x_args: tuple = (),
                                           x_kwargs: dict | None = None,
                                           y_args: tuple = (),
                                           y_kwargs: dict | None = None) -> str:
    if result is None or result.lottery is None or profile is None:
        return "-"
    if compare_result is not None and compare_result.lottery is None:
        return "-"

    candidate_pairs = _candidate_pairs_from_profile(profile)
    coordinates = _candidate_pair_coordinates(
        profile,
        candidate_pairs,
        measure_x,
        measure_y,
        x_args=x_args,
        x_kwargs=x_kwargs,
        y_args=y_args,
        y_kwargs=y_kwargs,
    )
    return _make_candidate_pair_scatter_fig(coordinates, x_label=x_label, y_label=y_label, show_y_axis=first)


def display_candidate_pair_measure_scatter_average(results: results_summary,
                                                   profiles: dict[str, Profile],
                                                   property: properties_enum,
                                                   current_alg: str,
                                                   compare_alg: str,
                                                   first: bool) -> str:
    if current_alg == NO_ALGORITHM:
        return "-"

    coords: list[tuple[float, float]] = []
    for seeding_config_id, profile in profiles.items():
        result = results[current_alg].get(seeding_config_id, (None, None))[0]
        if result is None or result.lottery is None:
            continue

        compare_result = None
        compare_result = results.get(compare_alg, {}).get(seeding_config_id, (None, None))[0]
        if compare_result is None or compare_result.lottery is None:
            continue
        compare_lottery = compare_result.lottery if compare_result is not None else None

        if property == properties_enum.CORRELATION_SCATTER_POINTWISE_MI:
            measure_x = pointwiseMutualInformation
            measure_y = pointwiseMutualInformation
            x_args = (result.lottery,)
            y_args = (compare_lottery,)
            x_label = f"Pointwise MI ({current_alg})"
            y_label = f"Pointwise MI ({compare_alg})"
        elif property == properties_enum.CORRELATION_SCATTER_NORMALIZED_POINTWISE_MI:
            measure_x = normalized_pointwiseMutualInformation
            measure_y = normalized_pointwiseMutualInformation
            x_args = (result.lottery,)
            y_args = (compare_lottery,)
            x_label = f"Normalized PMI ({current_alg})"
            y_label = f"Normalized PMI ({compare_alg})"
        elif property == properties_enum.CORRELATION_SCATTER_RELATIVE_RISK:
            measure_x = relative_risk
            measure_y = relative_risk
            x_args = (result.lottery,)
            y_args = (compare_lottery,)
            x_label = f"Relative Risk ({current_alg})"
            y_label = f"Relative Risk ({compare_alg})"
        elif property == properties_enum.CORRELATION_SCATTER_RISK_DIFFERENCE:
            measure_x = RiskDifference
            measure_y = RiskDifference
            x_args = (result.lottery,)
            y_args = (compare_lottery,)
            x_label = f"Risk Difference ({current_alg})"
            y_label = f"Risk Difference ({compare_alg})"
        elif property == properties_enum.CORRELATION_SCATTER_PROBABILITY_DIFFERENCE:
            measure_x = Probability_difference
            measure_y = Probability_difference
            x_args = (result.lottery,)
            y_args = (compare_lottery,)
            x_label = f"Probability Difference ({current_alg})"
            y_label = f"Probability Difference ({compare_alg})"
        elif property == properties_enum.CORRELATION_SCATTER_POINTWISE_MI_OVERLAP:
            measure_x = pointwiseMutualInformation
            measure_y = _candidate_overlap_ratio
            x_args = (result.lottery,)
            y_args = (profile,)
            x_label = f"Pointwise MI ({current_alg})"
            y_label = "Candidate overlap"
        elif property == properties_enum.CORRELATION_SCATTER_NORMALIZED_POINTWISE_MI_OVERLAP:
            measure_x = normalized_pointwiseMutualInformation
            measure_y = _candidate_overlap_ratio
            x_args = (result.lottery,)
            y_args = (profile,)
            x_label = f"Normalized PMI ({current_alg})"
            y_label = "Candidate overlap"
        elif property == properties_enum.CORRELATION_SCATTER_RELATIVE_RISK_OVERLAP:
            measure_x = relative_risk
            measure_y = _candidate_overlap_ratio
            x_args = (result.lottery,)
            y_args = (profile,)
            x_label = f"Relative Risk ({current_alg})"
            y_label = "Candidate overlap"
        elif property == properties_enum.CORRELATION_SCATTER_RISK_DIFFERENCE_OVERLAP:
            measure_x = RiskDifference
            measure_y = _candidate_overlap_ratio
            x_args = (result.lottery,)
            y_args = (profile,)
            x_label = f"Risk Difference ({current_alg})"
            y_label = "Candidate overlap"
        elif property == properties_enum.CORRELATION_SCATTER_PROBABILITY_DIFFERENCE_OVERLAP:
            measure_x = Probability_difference
            measure_y = _candidate_overlap_ratio
            x_args = (result.lottery,)
            y_args = (profile,)
            x_label = f"Probability Difference ({current_alg})"
            y_label = "Candidate overlap"
        else:
            continue

        candidate_pairs = _candidate_pairs_from_profile(profile)
        coords.extend(_candidate_pair_coordinates(profile, candidate_pairs, measure_x, measure_y, x_args=x_args, y_args=y_args))

    if not coords:
        return "-"

    return _make_candidate_pair_scatter_fig(coords, x_label=x_label, y_label=y_label, show_y_axis=first)

def display_candidate_pair_measure_scatter_selector(
        property: properties_enum, 
        res: AlgorithmResult, 
        results: results_summary, 
        profiles: dict[str, Profile], 
        alg: str, alg2: str, 
        seeding_config_id: str, first: bool) -> str:

    if property == properties_enum.CORRELATION_SCATTER_POINTWISE_MI:
        second_res = results.get(alg2, {}).get(seeding_config_id, (None, None))[0]
        return display_candidate_pair_measure_scatter(
            result=res,
            compare_result=second_res,
            profile=profiles[seeding_config_id],
            measure_x=pointwiseMutualInformation,
            measure_y=pointwiseMutualInformation,
            x_label=f"Pointwise MI ({alg})",
            y_label=f"Pointwise MI ({alg2})",
            first=first,
            x_args=(res.lottery,),
            y_args=(second_res.lottery,) if second_res is not None else ()
        )
    elif property == properties_enum.CORRELATION_SCATTER_NORMALIZED_POINTWISE_MI:
        second_res = results.get(alg2, {}).get(seeding_config_id, (None, None))[0]
        return display_candidate_pair_measure_scatter(
            result=res,
            compare_result=second_res,
            profile=profiles[seeding_config_id],
            measure_x=normalized_pointwiseMutualInformation,
            measure_y=normalized_pointwiseMutualInformation,
            x_label=f"Normalized PMI ({alg})",
            y_label=f"Normalized PMI ({alg2})",
            first=first,
            x_args=(res.lottery,),
            y_args=(second_res.lottery,) if second_res is not None else ()
        )
    elif property == properties_enum.CORRELATION_SCATTER_RELATIVE_RISK:
        second_res = results.get(alg2, {}).get(seeding_config_id, (None, None))[0]
        return display_candidate_pair_measure_scatter(
            result=res,
            compare_result=second_res,
            profile=profiles[seeding_config_id],
            measure_x=relative_risk,
            measure_y=relative_risk,
            x_label=f"Relative Risk ({alg})",
            y_label=f"Relative Risk ({alg2})",
            first=first,
            x_args=(res.lottery,),
            y_args=(second_res.lottery,) if second_res is not None else ()
        )
    elif property == properties_enum.CORRELATION_SCATTER_RISK_DIFFERENCE:
        second_res = results.get(alg2, {}).get(seeding_config_id, (None, None))[0]
        return display_candidate_pair_measure_scatter(
            result=res,
            compare_result=second_res,
            profile=profiles[seeding_config_id],
            measure_x=RiskDifference,
            measure_y=RiskDifference,
            x_label=f"Risk Difference ({alg})",
            y_label=f"Risk Difference ({alg2})",
            first=first,
            x_args=(res.lottery,),
            y_args=(second_res.lottery,) if second_res is not None else ()
        )
    elif property == properties_enum.CORRELATION_SCATTER_PROBABILITY_DIFFERENCE:
        second_res = results.get(alg2, {}).get(seeding_config_id, (None, None))[0]
        return display_candidate_pair_measure_scatter(
            result=res,
            compare_result=second_res,
            profile=profiles[seeding_config_id],
            measure_x=Probability_difference,
            measure_y=Probability_difference,
            x_label=f"Probability Difference ({alg})",
            y_label=f"Probability Difference ({alg2})",
            first=first,
            x_args=(res.lottery,),
            y_args=(second_res.lottery,) if second_res is not None else ()
        )
    elif property == properties_enum.CORRELATION_SCATTER_POINTWISE_MI_OVERLAP:
        return display_candidate_pair_measure_scatter(
            result=res,
            compare_result=None,
            profile=profiles[seeding_config_id],
            measure_x=pointwiseMutualInformation,
            measure_y=_candidate_overlap_ratio,
            x_label=f"Pointwise MI ({alg})",
            y_label="Candidate overlap",
            first=first,
            x_args=(res.lottery,),
            y_args=(profiles[seeding_config_id],)
        )
    elif property == properties_enum.CORRELATION_SCATTER_NORMALIZED_POINTWISE_MI_OVERLAP:
        return display_candidate_pair_measure_scatter(
            result=res,
            compare_result=None,
            profile=profiles[seeding_config_id],
            measure_x=normalized_pointwiseMutualInformation,
            measure_y=_candidate_overlap_ratio,
            x_label=f"Normalized PMI ({alg})",
            y_label="Candidate overlap",
            first=first,
            x_args=(res.lottery,),
            y_args=(profiles[seeding_config_id],)
        )
    elif property == properties_enum.CORRELATION_SCATTER_RELATIVE_RISK_OVERLAP:
        return display_candidate_pair_measure_scatter(
            result=res,
            compare_result=None,
            profile=profiles[seeding_config_id],
            measure_x=relative_risk,
            measure_y=_candidate_overlap_ratio,
            x_label=f"Relative Risk ({alg})",
            y_label="Candidate overlap",
            first=first,
            x_args=(res.lottery,),
            y_args=(profiles[seeding_config_id],)
        )
    elif property == properties_enum.CORRELATION_SCATTER_RISK_DIFFERENCE_OVERLAP:
        return display_candidate_pair_measure_scatter(
            result=res,
            compare_result=None,
            profile=profiles[seeding_config_id],
            measure_x=RiskDifference,
            measure_y=_candidate_overlap_ratio,
            x_label=f"Risk Difference ({alg})",
            y_label="Candidate overlap",
            first=first,
            x_args=(res.lottery,),
            y_args=(profiles[seeding_config_id],)
        )
    elif property == properties_enum.CORRELATION_SCATTER_PROBABILITY_DIFFERENCE_OVERLAP:
        return display_candidate_pair_measure_scatter(
            result=res,
            compare_result=None,
            profile=profiles[seeding_config_id],
            measure_x=Probability_difference,
            measure_y=_candidate_overlap_ratio,
            x_label=f"Probability Difference ({alg})",
            y_label="Candidate overlap",
            first=first,
            x_args=(res.lottery,),
            y_args=(profiles[seeding_config_id],)
        )
    else:
        return "- unknown property"

def display_expected_pav_score(properties: ResultProperties):
    return f"{float(properties.expected_PAV):.3f}" if properties.expected_PAV is not None else "-"

def display_expected_pav_score_average(properteis_list: results_summary, current_alg:str, first:bool):
    return display_avg_float_value(properties_list=properteis_list, current_alg=current_alg, first=first, propgetter=lambda res, prop: None if prop.expected_PAV is None else float(prop.expected_PAV), y_axis_min= float(0), y_axis_max=True)


def _extract_pav_scores_for_lottery(result: AlgorithmResult, profile: Profile, sample_size: int = 200) -> list[float]:
    if result is None or result.lottery is None or profile is None:
        return []

    score_weights: list[tuple[float, float]] = []
    for weighted_committee in result.lottery:
        try:
            score = float(thiele_score("pav", profile, weighted_committee.candidateSet))
        except Exception:
            continue
        weight = float(weighted_committee.weight)
        if weight > 0:
            score_weights.append((score, weight))

    if not score_weights:
        return []

    total_weight = sum(weight for _, weight in score_weights)
    if total_weight <= 0:
        score_weights = [(score, 1.0) for score, _ in score_weights]
        total_weight = sum(weight for _, weight in score_weights)

    target_samples = max(40, min(400, len(score_weights) * 10))
    values: list[float] = []
    for score, weight in score_weights:
        count = max(1, int(round(weight / total_weight * target_samples)))
        values.extend([score] * count)

    if not values:
        values = [score for score, _ in score_weights]

    return values


def _make_pav_violin_fig(score_groups: dict[str, list[float]], y_range: tuple[float, float] | None = None, show_y_axis: bool = False, figsize: tuple[int, int] = (3, 2)) -> str:
    if not score_groups:
        return "-"

    all_scores = [score for values in score_groups.values() for score in values if values]
    if not all_scores:
        return "-"

    if y_range is None:
        y_range = (0.0, max(all_scores) + 0.1)

    fig, ax = plt.subplots(figsize=(figsize[0] , figsize[1]))

    # Prepare data for violin plot
    positions = list(range(1, len(score_groups) + 1))
    data_to_plot = [values for values in score_groups.values()]

    # Create violin plot
    parts = ax.violinplot(data_to_plot, widths=0.7, showmeans=False, showmedians=True)

    # Remove all visual clutter
    if not show_y_axis:
        ax.set_yticks([])


    # Apply shared y-axis range if provided
    if y_range is not None:
        ax.set_ylim(bottom=y_range[0], top=y_range[1])

    plt.tight_layout()

    # Convert to base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)

    img_base64 = base64.b64encode(buf.read()).decode('utf-8')

    return f'<img src="data:image/png;base64,{img_base64}" width="{figsize[0]*100}" height="{figsize[1]*100}"/>'


def display_pav_violin(result: AlgorithmResult | None, profile: Profile | None, first: bool):
    if result is None or profile is None or result.lottery is None:
        return "-"

    values = _extract_pav_scores_for_lottery(result, profile)
    if not values:
        return "-"

    max_value = max(values)
    plot_html = _make_pav_violin_fig({"PAV": values}, y_range=(0.0, max_value + 0.1), show_y_axis=first)
    return plot_html


def display_pav_violin_average(results: results_summary, profiles: dict[str, Profile], current_alg: str, first: bool):
    all_values: list[float] = []
    current_values: list[float] = []

    for alg_id, seed_map in results.items():
        for seeding_id, (res, props) in seed_map.items():
            if res is None or res.lottery is None or seeding_id not in profiles:
                continue
            values = _extract_pav_scores_for_lottery(res, profiles[seeding_id])
            if values:
                all_values.extend(values)
            if alg_id == current_alg:
                current_values.extend(values)

    if not current_values:
        return "-"

    max_value = max(all_values) if all_values else max(current_values)
    y_range = (0.0, max_value + 0.1 if max_value >= 0 else 1.0)
    return _make_pav_violin_fig({current_alg: current_values}, y_range=y_range, show_y_axis=first)


def display_expected_committee_size(properties: ResultProperties):
    if properties.expected_comm_size is not None:
        return f"{float(properties.expected_comm_size):.3f}"
    if properties.ordered_fractional_committee is not None:
        return f"{float(sum(weight for _, weight in properties.ordered_fractional_committee)):.3f}"
    return "-"

def display_expected_committee_size_average(result: results_summary, current_alg: str, first: bool):
    return display_avg_float_value(properties_list=result, current_alg=current_alg, first=first, 
                                propgetter=lambda res, prop: (None if prop.ordered_fractional_committee is None else float(sum(weight for _, weight in prop.ordered_fractional_committee))) if prop.expected_comm_size is None else float(prop.expected_comm_size), y_axis_min= float(0), y_axis_max=True)


def display_average_approvals_per_voter_average(profiles: dict[str, Profile], first: bool = True):
    values: list[float] = []
    for profile in profiles.values():
        if not profile:
            continue
        for voter in profile:
            values.append(len(voter.approved))

    if not values:
        return "-"

    avg = sum(values) / len(values)
    plot_html = make_mini_boxplot_fig(values, y_range=(0, max(values) + 1), show_y_axis=first)
    return f"{avg:.3f}<br>{plot_html}"

def display_average_approvals_per_voter(profile: Profile):
    if not profile:
        return "-"
    values: list[float] = [len(voter.approved) for voter in profile]
    if not values:
        return "-"
    avg = sum(values) / len(values)
    return f"{avg:.3f}"

def display_avg_float_value(properties_list: results_summary, current_alg: str, first:bool, propgetter: Callable[[AlgorithmResult, ResultProperties], float | None], y_axis_min: float | bool, y_axis_max: float | bool ):
    values: list[float] = []
    all_values: list[float] = []
    for algkey in properties_list.keys():
        for seedkey in properties_list[algkey].keys():
            res, props = properties_list[algkey][seedkey]
            try:
                value = propgetter(res, props) #type: ignore
            except Exception as e:
                value = None
            if value is not None:
                all_values.append(value)
                if algkey == current_alg:
                    values.append(value)
    if isinstance(y_axis_min, float):
        min_value = y_axis_min
    elif y_axis_min:
        min_value = min(all_values)
    else: 
        min_value = None

    if isinstance(y_axis_max, float):
        max_value = y_axis_max
    elif y_axis_max and all_values:
        max_value = max(all_values)
    else:
        max_value = None

    if values:
        avg = sum(values) / len(values)
        plot_html = make_mini_boxplot_fig(values, y_range=(min_value, max_value), show_y_axis=first)
        return f"{avg:.3f}<br>{plot_html}"
    else: 
        return "-"
    

def display_fractional_ln_distance_average(n: Literal[properties_enum.FRACTIONAL_L1_DISTANCE, properties_enum.FRACTIONAL_L2_DISTANCE, properties_enum.FRACTIONAL_L1_DISTANCE_PLOTTED, properties_enum.FRACTIONAL_L2_DISTANCE_PLOTTED], 
                                           propertylist: dict[str, dict[str, list]], 
                                           alg1: str, alg2: str, 
                                           first: bool):
    return display_comparison_floats_boxplot(
        propertylist=propertylist,
        alg1=alg1,
        alg2=alg2,
        first=first
    )

def display_fractional_ln_distance(n: int, 
                                   properteis_1: ResultProperties, properties_2: ResultProperties | None, 
                                   plot: bool, profile: Profile | None = None):
    if properteis_1.ordered_fractional_committee is None or properties_2 is None or properties_2.ordered_fractional_committee is None:
        return ("-", None)
    dist = fractional_committees_ln_distance(properteis_1.ordered_fractional_committee, properties_2.ordered_fractional_committee, n = n)
    
    if profile:
        order = profileCandidateApprovalOrder(profile)
    else:
        order = None

    if plot:
        plot_html = make_frac_committee_compare_fig(properteis_1.ordered_fractional_committee, properties_2.ordered_fractional_committee, candidate_order = order)
        return (f"{dist:.3f}<br>{plot_html}", dist)
    return (f"{dist:.3f}", dist)




def display_fractional_committee_overlap(properties1: ResultProperties, properties2: ResultProperties | None, plot: bool = False, profile: Profile | None = None):
    if properties2 is None or properties1.ordered_fractional_committee is None or properties2.ordered_fractional_committee is None:
        return ("-", None)
    overlap = fractional_committee_overlap_share(properties1.ordered_fractional_committee, properties2.ordered_fractional_committee)
    consented_overlap = fractional_committee_shared_candidates_share(properties1.ordered_fractional_committee, properties2.ordered_fractional_committee)
    own_unique_share = fractional_committee_own_unique_share(properties1.ordered_fractional_committee, properties2.ordered_fractional_committee)
    table = f'<table style="border-collapse: collapse; margin-left: auto"><tr><td style="padding: 0 4px;">Overlap:</td><td>{overlap:.3f}</td></tr><tr><td style="padding: 0 4px;">Shared:</td><td>{consented_overlap:.3f}</td></tr><tr><td style="padding: 0 4px;">Unique:</td><td>{own_unique_share:.3f}</td></tr></table>'
    if plot and profile:
        order = profileCandidateApprovalOrder(profile)
        plot_html = make_frac_committee_compare_fig(properties1.ordered_fractional_committee, properties2.ordered_fractional_committee, candidate_order=order)
        return (f"{table}<br>{plot_html}", (overlap, consented_overlap, own_unique_share))
    return (table, (overlap, consented_overlap, own_unique_share))

def display_fractional_committee_overlap_average(propertylist: dict[str, dict[str, list]], alg1:str, alg2:str, first:bool):
    avgs = ["-", "-", "-"]
    plots = ["", "", ""]
    for i in range(3):
        values = []
        for property_per_seed in propertylist[alg1][alg2]:
            values.append(property_per_seed[i])
        if values:
            avgs[i] = f"{sum(values)/len(values):.3f}"
            plots[i] = make_mini_boxplot_fig(values, y_range=(0,1), show_y_axis=first)
    
    return f'<table style="border-collapse: collapse; margin-left: auto;"><tr><td style="padding: 0 4px;">Overlap:</td><td>{avgs[0]}</td></tr><tr><td></td><td>{plots[0]}</td></tr><tr><td style="padding: 0 4px;">Shared:</td><td>{avgs[1]}</td></tr><tr><td></td><td>{plots[1]}</td></tr><tr><td style="padding: 0 4px;">Unique:</td><td>{avgs[2]}</td></tr><tr><td></td><td>{plots[2]}</td></tr></table>'

def display_fractional_committee_overlap_2(properties1: ResultProperties, properties2: ResultProperties | None, plot: bool = False, profile: Profile | None = None):
    if properties2 is None or properties1.ordered_fractional_committee is None or properties2.ordered_fractional_committee is None:
        return ("-", None)
    overlap = fractional_committee_overlap_share(properties1.ordered_fractional_committee, properties2.ordered_fractional_committee)
    accepted_overlap = fractional_committee_accepted_candidates_share(properties1.ordered_fractional_committee, properties2.ordered_fractional_committee)
    table = f'<table style="border-collapse: collapse; margin-left: auto;"><tr><td style="padding: 0 4px;">Overlap:</td><td>{overlap:.3f}</td></tr><tr><td style="padding: 0 4px;">Accepted:</td><td>{accepted_overlap:.3f}</td></tr></table>'
    if plot and profile:
        order = profileCandidateApprovalOrder(profile)
        plot_html = make_frac_committee_compare_fig(properties1.ordered_fractional_committee, properties2.ordered_fractional_committee, candidate_order=order)
        return (f"{table}<br>{plot_html}", (overlap, accepted_overlap))
    return (table, (overlap, accepted_overlap))

def display_fractional_committee_overlap_2_average(propertylist: dict[str, dict[str, list]], alg1:str, alg2:str, first:bool,graphs:bool=True):
    avgs = ["-", "-"]
    plots = ["", ""]
    for i in range(2):
        values = []
        for property_per_seed in propertylist[alg1][alg2]:
            values.append(property_per_seed[i])
        if values:
            avgs[i] = f"{sum(values)/len(values):.3f}"
            if graphs:
                plots[i] = make_mini_boxplot_fig(values, y_range=(0,1), show_y_axis=first, figsize=(1,1))
    if graphs:
        return f'<table style="border-collapse: collapse; margin-left: auto;"><tr><td style="padding: 0 4px;">Overlap:{avgs[0]}</td><td style="padding: 0 4px;">Accepted:{avgs[1]}</td></tr><tr><td>{plots[0]}</td><td>{plots[1]}</td></tr></table>'
    else:
        return f'{avgs[0]} - {avgs[1]}'

def display_lottery(result1: AlgorithmResult, profile: Profile):
    plot_html = make_lottery_fig(result1.lottery, profile)
    return f"<br>{plot_html}"


def display_lottery_overlap(result1: AlgorithmResult, result2: AlgorithmResult | None, plot: bool = False, profile: Profile | None = None):
    if result2 is None:
        return ("-", None)
    overlap = lottery_overlap_share(result1.lottery, result2.lottery)
    shared_candidates = lottery_shared_candidates_share(result1.lottery, result2.lottery)
    own_unique = lottery_own_unique_share(result1.lottery, result2.lottery)
    table = f'<table style="border-collapse: collapse; margin-left: auto;"><tr><td style="padding: 0 4px;">Overlap:</td><td>{overlap:.3f}</td></tr><tr><td style="padding: 0 4px;">Shared:</td><td>{shared_candidates:.3f}</td></tr><tr><td style="padding: 0 4px;">Unique:</td><td>{own_unique:.3f}</td></tr></table>'
    if plot and profile:
        plot_html = make_lottery_overlap_fig(result1.lottery, result2.lottery, profile)
        return (f"{table}<br>{plot_html}", (overlap, shared_candidates, own_unique))
    return (table, (overlap, shared_candidates, own_unique))


def display_lottery_overlap_average(propertylist: dict[str, dict[str, list]], alg1:str, alg2:str, first:bool):
    avgs = ["-", "-", "-"]
    plots = ["", "", ""]
    for i in range(3):
        values = []
        for property_per_seed in propertylist[alg1][alg2]:
            values.append(property_per_seed[i])
        if values:
            avgs[i] = f"{sum(values)/len(values):.3f}"
            plots[i] = make_mini_boxplot_fig(values, y_range=(0, 1), show_y_axis=first)
    
    return f'<table style="border-collapse: collapse; margin-left: auto;"><tr><td style="padding: 0 4px;">Overlap:</td><td>{avgs[0]}</td></tr><tr><td></td><td>{plots[0]}</td></tr><tr><td style="padding: 0 4px;">Shared:</td><td>{avgs[1]}</td></tr><tr><td></td><td>{plots[1]}</td></tr><tr><td style="padding: 0 4px;">Unique:</td><td>{avgs[2]}</td></tr><tr><td></td><td>{plots[2]}</td></tr></table>'

def display_lottery_flow_distance(result1: AlgorithmResult, result2: AlgorithmResult | None):
    if result2 is None:
        return ("-", None)
    flow_distance = lottery_flow_distance(result1.lottery, result2.lottery)
    return (f"{flow_distance:.3f}", flow_distance)

def display_lottery_flow_distance_average(propertylist: dict[str, dict[str, list]], alg1:str, alg2:str, first:bool):
    return display_comparison_floats_boxplot(propertylist=propertylist, alg1=alg1, alg2=alg2, first=first)


def display_lottery_overlap_2(result1: AlgorithmResult, result2: AlgorithmResult | None, plot: bool = False, profile: Profile | None = None):
    if result2 is None:
        return ("-", None)
    overlap = lottery_flow_distance(result1.lottery, result2.lottery)
    accepted = lottery_shared_candidates_share(result1.lottery, result2.lottery)
    table = f'<table style="border-collapse: collapse; margin-left: auto;"><tr><td style="padding: 0 4px;">Overlap:</td><td>{overlap:.3f}</td></tr><tr><td style="padding: 0 4px;">Shared:</td><td>{accepted:.3f}</td></tr></table>'
    if plot and profile:
        plot_html = make_lottery_overlap_fig(result1.lottery, result2.lottery, profile)
        return (f"{table}<br>{plot_html}", (overlap, accepted))
    return (table, (overlap, accepted))


def display_lottery_overlap_2_average(propertylist: dict[str, dict[str, list]], alg1:str, alg2:str, first:bool, graph:bool=True):
    avgs = ["-", "-"]
    plots = ["", ""]
    for i in range(2):
        values = []
        for property_per_seed in propertylist[alg1][alg2]:
            values.append(property_per_seed[i])
        if values:
            avgs[i] = f"{sum(values)/len(values):.3f}"
            if graph:
                plots[i] = make_mini_boxplot_fig(values, y_range=(0,1), show_y_axis=first, figsize=(1,1))
    if graph:
        return f'<table style="border-collapse: collapse; margin-left: auto;"><tr><td style="padding: 0 4px;">Overlap:{avgs[0]}</td><td style="padding: 0 4px;">Accepted:{avgs[1]}</td></tr><tr><td>{plots[0]}</td><td>{plots[1]}</td></tr></table>'
    else:
        return f'{avgs[0]} - {avgs[1]}'

def display_comparison_floats_boxplot(propertylist: dict[str, dict[str, list]], alg1:str, alg2:str, first:bool):
    all_values = []
    for each_alg in propertylist.keys():
        all_values += propertylist[each_alg][alg2]

    max_value = max(all_values) if all_values else 1
    
    values = propertylist[alg1][alg2]
    if values:
        avg =  sum(values) /len(values)
        plot_html = make_mini_boxplot_fig(values, y_range = (0, max_value + 0.1), show_y_axis=first)
        return f"{avg:.3f}<br>{plot_html}"
    else:
        return "-"
    


def display_nr_of_committees(result: AlgorithmResult):
    return str(len(result.lottery)) if result.lottery is not None else "-"

def display_nr_of_committees_average(result: dict[str, tuple[AlgorithmResult | None, ResultProperties | None]], first: bool):
    values = []
    for seedkey in result.keys():
        res, props = result[seedkey]
        if res is not None and res.lottery is not None:
            values.append(len(res.lottery))
    if values:
        avg = sum(values) / len(values)
        plot_html = make_mini_boxplot_fig(values, y_range=(0, max(values)+1), show_y_axis=first)
        return f"{avg:.3f}<br>{plot_html}"
    else:
        return "-"
    
def display_largest_committee_weight(result: AlgorithmResult):
    if result.lottery is None:
        return "-"
    largest_weight = max(weighted_comm.weight for weighted_comm in result.lottery)
    return f"{largest_weight:.3f}"

def display_largest_committee_weight_average(result: dict[str, tuple[AlgorithmResult | None, ResultProperties | None]], first: bool):
    values = []
    for seedkey in result.keys():
        res, props = result[seedkey]
        if res is not None and res.lottery is not None:
            largest_weight = max(weighted_comm.weight for weighted_comm in res.lottery)
            values.append(largest_weight)
    if values:
        avg = sum(values) / len(values)
        plot_html = make_mini_boxplot_fig(values, y_range=(0, 1), show_y_axis=first)
        return f"{avg:.3f}<br>{plot_html}"
    else:
        return "-"

def display_x_percent_committee_weight(result: AlgorithmResult, x: float):
    if result.lottery is None:
        return "-"
    sorted_weights = sorted((weighted_comm.weight for weighted_comm in result.lottery), reverse=True)
    cumulative_weight = 0.0
    threshold_weight = x * sum(sorted_weights)
    nr = 0
    for weight in sorted_weights:
        cumulative_weight += weight
        nr +=1
        if cumulative_weight >= threshold_weight:
            return f"{nr}"
    return f"{nr}"  # Return the smallest weight if threshold is not reached

def display_x_percent_committee_weight_average(result: dict[str, tuple[AlgorithmResult | None, ResultProperties | None]], x: float, first: bool):
    values = []
    for seedkey in result.keys():
        res, props = result[seedkey]
        if res is not None and res.lottery is not None:
            sorted_weights = sorted((weighted_comm.weight for weighted_comm in res.lottery), reverse=True)
            cumulative_weight = 0.0
            threshold_weight = x * sum(sorted_weights)
            nr = 0
            for weight in sorted_weights:
                cumulative_weight += weight
                nr +=1
                if cumulative_weight >= threshold_weight:
                    values.append(nr)
                    break
            values.append(nr)  # Append the smallest weight if threshold is not reached
    if values:
        avg = sum(values) / len(values)
        plot_html = make_mini_boxplot_fig(values, y_range=(0, max(values)+1), show_y_axis=first)
        return f"{avg:.3f}<br>{plot_html}"
    else:
        return "-"

# ============================================================================
# Seed-Level Display Functions (Profile Properties)
# ============================================================================


def display_profile_grid(profile: Profile):
    """Display the approval profile as a heatmap grid."""
    return make_approval_profile_fig(profile, figsize=(5,3))


def display_approval_ratios(profile: Profile):
    """Display approval ratios for each candidate."""
    return make_approval_ratios_fig(profile)


def display_lindahl_equilibrium(profile_config_id: str, 
                                seeding_id: str, 
                                comm_size: int,
                                profile: Profile,
                                file_name: str = DEFAULT_FILENAME):
    """
    Display the Lindahl equilibrium for a given committee size.
    
    Returns "-" if no Lindahl equilibrium is computed for this size.
    """
    order = profileCandidateApprovalOrder(profile)

    try:
        lindahl_committee = load_portioning_rule_fractional_committee(
            profile_config_id=profile_config_id,
            input_seeding_id=seeding_id,
            comm_size=comm_size,
            rule_name="lindahl_equilibrium",
            filename=file_name
        )
        return make_lindahl_equilibrium_fig(fractional_committee=lindahl_committee, candidate_order=order)
    except (ValueError, KeyError):
        return "-"


def display_candidate_overlap(profile: Profile):
    """Display the candidate overlap matrix."""
    return make_candidate_overlap_matrix_fig(profile)

def display_euclidean_positions(seed_positions: dict[str, tuple[list[tuple[int, tuple[float, float]]], list[tuple[int, tuple[float, float]]]] | None]):
    cand_positions = []
    voter_positions = []
    for seed in seed_positions.keys():
        seed_pos= seed_positions[seed]
        if seed_pos is not None:
            cand_positions.extend(seed_pos[0])
            voter_positions.extend(seed_pos[1])
    return display_euclidean_positions_fig(
        (cand_positions, voter_positions)
    )

def display_euclidean_positions_fig(
                               positions: tuple[list[tuple[int, tuple[float, float]]], 
                                              list[tuple[int, tuple[float, float]]]] | None):
    """
    Display the euclidean space visualization if positions are available.
    
    Returns "-" if no position data is available.
    """
    if positions is None:
        return "-"
    return display_euclidean_positions_with_fractional_committee_from_positions(positions, [])


def display_fractional_committee_distribution_histogram(
    results: dict[str, tuple[AlgorithmResult | None, ResultProperties | None]],
    positions_per_seed: dict[str, tuple[list[tuple[int, tuple[float, float]]], list[tuple[int, tuple[float, float]]]] | None],
):
    """
    Display the euclidean space fractional committee histogram
    
    Returns "-" if no position data is available.
    """
    all_winners_pos: list[tuple[tuple[float, float], float]] = []
    all_positions_pos: tuple[list[tuple[float, float]], list[tuple[float, float]]] = ([], [])
    for seed in positions_per_seed.keys():
        positions = positions_per_seed[seed]
        if positions is not None:
            (_, prop) = results.get(seed, (None, None))
            if prop is not None and prop.ordered_fractional_committee is not None:
                frac_comm = prop.ordered_fractional_committee
                winner_positions = get_winner_positions(positions, frac_comm)
                all_winners_pos.extend(winner_positions)
            all_positions_pos[0].extend([pos for _, pos in positions[0]])
            all_positions_pos[1].extend([pos for _, pos in positions[1]])

    return make_fractional_committee_histogram_fig(winning_committee=all_winners_pos)



def display_election_distribution_histogram(
    positions: dict[str, tuple[list[tuple[int, tuple[float, float]]], list[tuple[int, tuple[float, float]]]] | None],
    use: str = 'candidates',
    num_cells: int = 120,
    epsilon: float = 0.0004,
    T: float | None = None,
    figsize: tuple[int, int] = (3, 3),
    cmap: str = 'Greys',
    show_colorbar: bool = True,
):
    """
    Display a distribution histogram of generated candidate or voter positions.
    
    The real plot generation is delegated to make_fractional_committee_distribution_histogram_fig.
    """
    all_voters = []
    all_cands = []
    if positions is None:
        return "-"
    for posses_key in positions.keys():
        if positions[posses_key] is None:
            continue
        all_voters += positions[posses_key][0] #type: ignore
        all_cands += positions[posses_key][1] #type: ignore
    all_pos = (all_voters, all_cands)
    if all_pos is None:
        return "-"
    try:
        return make_fractional_committee_distribution_histogram_fig(
            positions=all_pos,
            use=use,
            num_cells=num_cells,
            epsilon=epsilon,
            T=T,
            figsize=figsize,
            cmap=cmap,
            show_colorbar=show_colorbar,
        )
    except Exception:
        return "-"

def display_euclidean_positions_with_fractional_committee(
    positions: tuple[list[tuple[int, tuple[float, float]]], list[tuple[int, tuple[float, float]]]] | None, 
    fractional_committee: list[tuple[int, Fraction]] | None,
    winners_only: bool = False
):
    """
    Display the euclidean space visualization with fractional committee overlay.
    
    Returns "-" if no position data is available.
    """
    if positions is None:
        return "-"
    if fractional_committee is None:
        fractional_committee_positions = []
    else:
        fractional_committee_positions = get_winner_positions(positions, fractional_committee)
    try:
        if winners_only:
           positions=([],[])
        return display_euclidean_positions_with_fractional_committee_from_positions(positions, fractional_committee_positions)
    except Exception:
        return "-"
    
def display_euclidean_positions_with_fractional_committee_average(
        results: dict[str, tuple[AlgorithmResult | None, ResultProperties | None]],
        positions_per_seed: dict[str, tuple[list[tuple[int, tuple[float, float]]], list[tuple[int, tuple[float, float]]]] | None],
        winners_only:bool = False):
    all_winners_pos: list[tuple[tuple[float, float], float]] = []
    all_positions_pos: tuple[list[tuple[float, float]], list[tuple[float, float]]] = ([], [])
    for seed in positions_per_seed.keys():
        positions = positions_per_seed[seed]
        if positions is not None:
            (_, prop) = results.get(seed, (None, None))
            if prop is not None and prop.ordered_fractional_committee is not None:
                frac_comm = prop.ordered_fractional_committee
                winner_positions = get_winner_positions(positions, frac_comm)
                all_winners_pos.extend(winner_positions)
            all_positions_pos[0].extend([pos for _, pos in positions[0]])
            all_positions_pos[1].extend([pos for _, pos in positions[1]])
    if winners_only:
        all_positions_pos=([],[])
    return make_euclidean_viz_fig(
        positions=all_positions_pos, winning_committee=all_winners_pos, figsize=(3,3))

def get_winner_positions(
    positions: tuple[list[tuple[int, tuple[float, float]]], list[tuple[int, tuple[float, float]]]], 
    fractional_committee: list[tuple[int, Fraction]]) -> list[tuple[tuple[float, float], float]]:

    fractional_committee_positions: list[tuple[tuple[float, float], float]] = []
    for cand_id, fraction in fractional_committee:
        # Find the position of the candidate with the given ID
        cand_pos = next((pos for cid, pos in positions[0] if cid == cand_id), None)
        if cand_pos is not None:
            fractional_committee_positions.append((cand_pos, float(fraction)))

    return fractional_committee_positions



    
def display_euclidean_positions_with_fractional_committee_from_positions(
    positions: tuple[list[tuple[int, tuple[float, float]]], list[tuple[int, tuple[float, float]]]], 
    fractional_committee_positions: list[tuple[tuple[float, float], float]]
):
    """
    Display the euclidean space visualization with fractional committee overlay.
    
    Returns "-" if no position data is available.
    """

    positions_list = ([pos for _, pos in positions[0]], [pos for _, pos in positions[1]])

    try:
        return make_euclidean_viz_fig(positions_list, fractional_committee_positions)
    except Exception:
        return "-"


#------------------------------------------------------------------------



