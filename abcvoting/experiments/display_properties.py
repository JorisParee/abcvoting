#This block of code shows properties beloning to algorithms.

from enum import Enum
from typing import Literal, cast

from abcvoting.experiments.properties import fractional_committees_l1_distance, fractional_committees_ln_distance, overlap_fraction_weights, profileCandidateApprovalOrder, subset_fraction
from abcvoting.experiments.store import DEFAULT_FILENAME, AlgorithmResult, InputSeeding, ResultProperties, get_algorithm_result_ids_list, get_input_seeding_ids_list, get_profile_config_list, load_profile, load_result_with_properties
from abcvoting.experiments.plot import make_frac_committee_compare_fig, make_fractional_committee_fig, make_mini_boxplot_fig
from abcvoting.misc import rounded_fraction
from IPython.display import HTML, display
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from abcvoting.preferences import Profile

class properties_enum(Enum):
    EJR_PLUS_FRACTION = "Ejr_plus_fraction",
    SHANNON_ENTROPY = "shannon_entropy",
    FRACTIONAL_COMMITTEE = "fractional_committee",
    FRACTIONAL_L1_DISTANCE = "fractional_l1_distance",
    FRACTIONAL_L2_DISTANCE = "fractional_l2_distance",
    FRACTIONAL_L1_DISTANCE_PLOTTED = "fractional_l1_distance_plotted"
    FRACTIONAL_L2_DISTANCE_PLOTTED = "fractional_l2_distance_plotted"
    OVERLAP_FRACTION = "overlap_fraction",
    SUBSET_FRACTION ="subset_fraction"

comparison_properties: list[properties_enum] = [properties_enum.FRACTIONAL_L1_DISTANCE, 
                                                properties_enum.FRACTIONAL_L2_DISTANCE, 
                                                properties_enum.FRACTIONAL_L1_DISTANCE_PLOTTED,
                                                properties_enum.FRACTIONAL_L2_DISTANCE_PLOTTED,
                                                properties_enum.OVERLAP_FRACTION, 
                                                properties_enum.SUBSET_FRACTION]

type results_summary =  dict[str, dict[str, tuple[AlgorithmResult | None, ResultProperties| None]]]
type comparison_results_summary = dict[str, dict[str, dict[properties_enum, list]]]

def display_properties_table(
        profile_config_id: str,
        file_name: str = DEFAULT_FILENAME,
        initial_seeding_config_ids: list[str] | None = None,
        initial_algorithms_config_ids: list[str] | None = None,
        propertie_list: list[properties_enum] = [properties_enum.EJR_PLUS_FRACTION, properties_enum.SHANNON_ENTROPY],
        only_averages: bool = False,):

    data_table = generate_properties_datatable(
        profile_config_id,
        file_name,
        initial_seeding_config_ids,
        initial_algorithms_config_ids,
        propertie_list,
        only_averages
    )

    pd.options.display.max_columns = None
    df = pd.DataFrame(data_table[1:], columns=data_table[0])

    display(HTML(df.to_html(escape=False, index=False)))


def generate_properties_datatable(
        profile_config_id: str,
        file_name: str = DEFAULT_FILENAME,
        initial_seeding_config_ids: list[str] | None = None,
        initial_algorithms_config_ids: list[str] | None = None,
        propertie_list: list[properties_enum] = [properties_enum.EJR_PLUS_FRACTION, properties_enum.SHANNON_ENTROPY],
        only_averages:bool = False
):

    #get all seedings for current profile and filter if set is given
    seeding_config_ids = get_input_seeding_ids_list(profile_config_id, file_name)
    if initial_seeding_config_ids is not None:
        seeding_config_ids = list(set(seeding_config_ids) & set(initial_seeding_config_ids))

    #Get all algorithms in dataset
    algorithms_config_ids = [properties for properties,_ in get_algorithm_result_ids_list(profile_config_id, None, file_name)]
    #Filter out algorithms if only a selection is requested
    if initial_algorithms_config_ids is not None:
        algorithms_config_ids = list(set(algorithms_config_ids) & set(initial_algorithms_config_ids))



    #retrieve all properties data
    results: results_summary = {alg_id: {seeding_id: (None, None) for seeding_id in seeding_config_ids} for alg_id in algorithms_config_ids }
    comparison_results: comparison_results_summary = {alg_id: {alg2_id: {compare_prop: [] for compare_prop in comparison_properties} for alg2_id in algorithms_config_ids} for alg_id in algorithms_config_ids}
    profiles: dict[str, Profile] = {}
    for seeding_config_id in seeding_config_ids:
        profiles[seeding_config_id] = load_profile(profile_config_id, seeding_config_id, file_name)
        for alg in algorithms_config_ids:
            result, properties = load_result_with_properties(profile_config_id=profile_config_id, input_seeding_id=seeding_config_id, algorithm_result_id=alg, filename=file_name)

            results[alg][seeding_config_id] = (result, properties)

    #initialize
    nr_columns = len(algorithms_config_ids)+2
    columns = ["property", "seeding"] + algorithms_config_ids

    data_table:list[list[str]] = [columns]
    data_table.append([""]*nr_columns)
    row = 1
  
    #keep record of all encounteder properties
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
            if previous_prop is not None:
                #encounterd a new property. show an average
                col = 2
                data_table.append([""]*nr_columns)
                row +=1
                data_table[row][1] = "average:"

                first = True
                for alg in algorithms_config_ids:
                    #print averages

                    cell_result = ""

                    if previous_prop == properties_enum.EJR_PLUS_FRACTION:
                        cell_result = display_EJR_plus_fraction_average(results, alg, first=first)
                    elif previous_prop == properties_enum.SHANNON_ENTROPY:
                        cell_result = display_shannon_average(results, alg, first= first)
                    elif previous_prop == properties_enum.FRACTIONAL_L1_DISTANCE:
                        cell_result = display_fractional_l1_distance_average(comparison_results, alg, previous_compare_alg, first=first)
                    elif previous_prop == properties_enum.FRACTIONAL_L2_DISTANCE:
                        cell_result = display_fractional_l2_distance_average(comparison_results, alg, previous_compare_alg, first=first)
                    elif previous_prop == properties_enum.FRACTIONAL_L1_DISTANCE_PLOTTED:
                        cell_result = display_fractional_l1_distance_average(comparison_results, alg, previous_compare_alg, first=first)
                    elif previous_prop == properties_enum.FRACTIONAL_L2_DISTANCE_PLOTTED:
                        cell_result = display_fractional_l2_distance_average(comparison_results, alg, previous_compare_alg, first=first)
                    elif previous_prop == properties_enum.OVERLAP_FRACTION:
                        cell_result = display_overlap_fraction_average(comparison_results, alg, previous_compare_alg, first=first)
                    elif previous_prop == properties_enum.SUBSET_FRACTION:
                        cell_result = display_subset_fraction_average(comparison_results, alg, previous_compare_alg, first=first)
                    
                    data_table[row][col] = cell_result
                    col +=1
                    first = False

            previous_prop = property 
            previous_compare_alg = alg2

            if property == final_signal:
                continue


            if alg2 != "NO_COMPARE_ALG":
                data_table.append([""]*nr_columns)
                row += 1
                data_table[row][0] = f"compare:{alg2}"
        
            #display new row for the new property
            data_table.append([""]*nr_columns)
            row +=1
            data_table[row][0] = property.name

            #Loopt trough all seedings
            for seeding_config_id in seeding_config_ids:

                if only_averages == False:
                    data_table.append([""]*nr_columns)
                    row += 1
                    data_table[row][1] = seeding_config_id
                col = 2
                first = True
                for alg in algorithms_config_ids:

                    res, properties = results[alg][seeding_config_id]
                    if res is None or properties is None:
                        continue


                    if property == properties_enum.EJR_PLUS_FRACTION:
                        cell_result = display_EJR_fraction(properties) 
                    elif property == properties_enum.SHANNON_ENTROPY:
                        cell_result = display_shannon_entropy(properties)
                    elif property == properties_enum.FRACTIONAL_COMMITTEE:
                        cell_result = display_fractional_committee(profiles[seeding_config_id],properties, first = first)
                    elif property == properties_enum.FRACTIONAL_L1_DISTANCE:
                        dist_obj = display_fractional_l1_distance(properteis_1= properties, properties_2=results[alg2][seeding_config_id][1])
                        cell_result = dist_obj[0]
                        comparison_results[alg][alg2][property].append(dist_obj[1])
                    elif property == properties_enum.FRACTIONAL_L2_DISTANCE:
                        dist_obj = display_fractional_l2_distance(properteis_1= properties, properties_2=results[alg2][seeding_config_id][1])
                        cell_result = dist_obj[0]
                        comparison_results[alg][alg2][property].append(dist_obj[1])
                    elif property == properties_enum.FRACTIONAL_L1_DISTANCE_PLOTTED:
                        dist_obj = display_fractional_l1_distance(properteis_1= properties, properties_2=results[alg2][seeding_config_id][1], plot = True, profile=profiles[seeding_config_id])
                        cell_result = dist_obj[0]
                        comparison_results[alg][alg2][properties_enum.FRACTIONAL_L1_DISTANCE].append(dist_obj[1])
                    elif property == properties_enum.FRACTIONAL_L2_DISTANCE_PLOTTED:
                        dist_obj = display_fractional_l2_distance(properteis_1= properties, properties_2=results[alg2][seeding_config_id][1], plot = True, profile=profiles[seeding_config_id])
                        cell_result = dist_obj[0]
                        comparison_results[alg][alg2][properties_enum.FRACTIONAL_L2_DISTANCE].append(dist_obj[1])
                    elif property == properties_enum.OVERLAP_FRACTION:
                        dist_obj = display_overlap_fraction(result1=res, result2=results[alg2][seeding_config_id][0])
                        cell_result = dist_obj[0]
                        comparison_results[alg][alg2][property].append(dist_obj[1])
                    elif property == properties_enum.SUBSET_FRACTION:
                        dist_obj = display_subset_fraction(result1=res, result2=results[alg2][seeding_config_id][0])
                        cell_result = dist_obj[0]
                        comparison_results[alg][alg2][property].append(dist_obj[1])

                    if only_averages == False:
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
    values = [
        properties.shannon_entropy
        for res, properties in properties_list[current_alg].values()
        if properties is not None and properties.shannon_entropy is not None
    ]

    all_values: list[tuple[AlgorithmResult| None, ResultProperties | None]] = []
    for algkey in properties_list.keys():
        for seedkey in properties_list[algkey].keys():
            all_values.append(properties_list[algkey][seedkey])
    max_value: float = max(properties.shannon_entropy for res, properties in all_values if properties is not None and properties.shannon_entropy is not None)

    if values:
        avg = sum(values) / len(values)
        plot_html = make_mini_boxplot_fig(values, y_range=(0, max_value + 0.1), show_y_axis=first)
        return f"{avg:.3f}<br>{plot_html}"
    else: 
        return "-"

def display_EJR_fraction(properties: ResultProperties):
    return f"{float(properties.EJR_plus_fraction):.3f}" if properties.EJR_plus_fraction is not None else "-"

def display_EJR_plus_fraction_average(properties_list: results_summary, current_alg: str, first: bool):
    values = [
        properties.EJR_plus_fraction
        for res, properties in properties_list[current_alg].values()
        if properties is not None and properties.EJR_plus_fraction is not None
    ]

    all_values: list[tuple[AlgorithmResult| None, ResultProperties | None]] = []
    for algkey in properties_list.keys():
        for seedkey in properties_list[algkey].keys():
            all_values.append(properties_list[algkey][seedkey])
    max_value = max(properties.EJR_plus_fraction for res, properties in all_values if properties is not None and properties.EJR_plus_fraction is not None)

    if values:
        avg = sum(values) / len(values)
        plot_html = make_mini_boxplot_fig(values, y_range=(0, max_value + 0.1), show_y_axis=first)
        return f"{avg:.3f}<br>{plot_html}"
    else: 
        return "-"
    
def display_fractional_l1_distance(properteis_1: ResultProperties, properties_2: ResultProperties | None, plot:bool = False, profile: Profile | None = None):
    return display_fractional_ln_distance(1, properteis_1=properteis_1, properties_2=properties_2, plot=plot, profile= profile)

def display_fractional_l2_distance(properteis_1: ResultProperties, properties_2: ResultProperties | None, plot:bool = False, profile: Profile | None = None):
    return display_fractional_ln_distance(2, properteis_1=properteis_1, properties_2=properties_2, plot=plot, profile=profile)

def display_fractional_l1_distance_average(propertylist: comparison_results_summary, alg1: str, alg2: str, first: bool):
    return display_fractional_ln_distance_average(properties_enum.FRACTIONAL_L1_DISTANCE, propertylist=propertylist, alg1=alg1, alg2=alg2, first=first)

def display_fractional_l2_distance_average(propertylist: comparison_results_summary, alg1: str, alg2: str, first: bool):
    return display_fractional_ln_distance_average(properties_enum.FRACTIONAL_L2_DISTANCE, propertylist=propertylist, alg1=alg1, alg2=alg2, first=first)
    
def display_fractional_ln_distance_average(n: Literal[properties_enum.FRACTIONAL_L1_DISTANCE, properties_enum.FRACTIONAL_L2_DISTANCE], propertylist: comparison_results_summary, alg1: str, alg2: str, first: bool):
    return display_comparison_floats_boxplot(
        propertylist=propertylist,
        alg1=alg1,
        alg2=alg2,
        first=first,
        prop_enum=n
    )

def display_fractional_ln_distance(n: int, properteis_1: ResultProperties, properties_2: ResultProperties | None, plot: bool, profile: Profile | None = None):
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


def display_overlap_fraction(result1: AlgorithmResult, result2: AlgorithmResult | None):
    if result2 is None:
        return ("-", None)
    overlap = overlap_fraction_weights(result1.lottery, result2.lottery)
    return (f"{overlap:.3f}", overlap)

def display_overlap_fraction_average(propertylist: comparison_results_summary, alg1:str, alg2:str, first:bool):
    return display_comparison_floats_boxplot(
        propertylist=propertylist,
        alg1=alg1,
        alg2=alg2,
        first=first,
        prop_enum=properties_enum.OVERLAP_FRACTION
    )

def display_subset_fraction(result1: AlgorithmResult, result2: AlgorithmResult| None):
    if result2 is None:
        return ("-", None)
    overlap = subset_fraction(result1.lottery, result2.lottery)
    return (f"{overlap:.3f}", overlap)

def display_subset_fraction_average(propertylist: comparison_results_summary, alg1:str, alg2:str, first:bool):
    return display_comparison_floats_boxplot(
        propertylist=propertylist,
        alg1=alg1,
        alg2=alg2,
        first=first,
        prop_enum=properties_enum.SUBSET_FRACTION
    )



def display_comparison_floats_boxplot(propertylist: comparison_results_summary, alg1:str, alg2:str, first:bool, prop_enum: properties_enum):
    all_values = []
    for each_alg in propertylist.keys():
        all_values += propertylist[each_alg][alg2][prop_enum]

    max_value = max(all_values)
    
    values = propertylist[alg1][alg2][prop_enum]
    if values:
        avg =  sum(values) /len(values)
        plot_html = make_mini_boxplot_fig(values, y_range = (0, max_value + 0.1), show_y_axis=first)
        return f"{avg:.3f}<br>{plot_html}"
    else:
        return "-"

#------------------------------------------------------------------------



