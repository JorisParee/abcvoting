#This block of code shows properties beloning to algorithms.

from enum import Enum
from typing import Literal, cast

from abcvoting.experiments.store import DEFAULT_FILENAME, AlgorithmResult, ResultProperties, get_algorithm_result_ids_list, get_input_seeding_ids_list, get_profile_config_list, load_result_with_properties
from abcvoting.experiments.plot import make_mini_boxplot
from abcvoting.misc import rounded_fraction
from IPython.display import HTML, display
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

class properties_enum(Enum):
    EJR_PLUS_FRACTION = "Ejr_plus_fraction",
    SHANNON_ENTROPY = "shannon_entropy"
    
comparison_properties: list[properties_enum] = []

type results_summary =  dict[str, dict[str, tuple[AlgorithmResult | None, ResultProperties| None]]]

def display_properties_table(
        profile_config_id: str,
        file_name: str = DEFAULT_FILENAME,
        initial_seeding_config_ids: list[str] | None = None,
        initial_algorithms_config_ids: list[str] | None = None,
        propertie_list: list[properties_enum] = [properties_enum.EJR_PLUS_FRACTION, properties_enum.SHANNON_ENTROPY],):

    data_table = generate_properties_datatable(
        profile_config_id,
        file_name,
        initial_seeding_config_ids,
        initial_algorithms_config_ids,
        propertie_list,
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
    for seeding_config_id in seeding_config_ids:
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
    final_signal: Literal["final_avg"] = "final_avg"

    properties_loop: list[properties_enum | Literal["final_avg"]] = [*propertie_list, final_signal]
    for property in properties_loop:

        # first check if we need to conclude previous property
        if previous_prop is not None and previous_prop != property:
            #encounterd a new property. show an average
            col = 2
            data_table.append([""]*nr_columns)
            row +=1
            data_table[row][1] = "average:"

            for alg in algorithms_config_ids:
                #print averages
                if previous_prop == properties_enum.EJR_PLUS_FRACTION:
                    data_table[row][col] = display_EJR_plus_fraction_average(results, alg)
                elif previous_prop == properties_enum.SHANNON_ENTROPY:
                    data_table[row][col] = display_shannon_average(results, alg)
                col +=1

        previous_prop = property 

        if property == final_signal:
            continue

        
        #display new row for the new property
        data_table.append([""]*nr_columns)
        row +=1
        data_table[row][0] = property.name

        #Loopt trough all seedings
        for seeding_config_id in seeding_config_ids:

            data_table.append([""]*nr_columns)
            row += 1
            data_table[row][1] = seeding_config_id
            col = 2
            for alg in algorithms_config_ids:

                res, properties = results[alg][seeding_config_id]
                if properties is None:
                    continue

                if property == properties_enum.EJR_PLUS_FRACTION:
                    data_table[row][col] = display_EJR_fraction(properties) 
                elif property == properties_enum.SHANNON_ENTROPY:
                    data_table[row][col] = display_shannon_entropy(properties)
                col +=1

                
    return data_table


def display_shannon_entropy(properties: ResultProperties):
    return f"{properties.shannon_entropy:.3f}"

def display_shannon_average(properties_list: results_summary, current_alg: str):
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
        plot_html = make_mini_boxplot(values, y_range=(0, max_value + 0.1))
        return f"{avg:.3f}<br>{plot_html}"
    else: 
        return "-"

def display_EJR_fraction(properties: ResultProperties):
    return f"{float(properties.EJR_plus_fraction):.3f}" if properties.EJR_plus_fraction is not None else "-"

def display_EJR_plus_fraction_average(properties_list: results_summary, current_alg: str):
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
        plot_html = make_mini_boxplot(values, y_range=(0, max_value + 0.1))
        return f"{avg:.3f}<br>{plot_html}"
    else: 
        return "-"