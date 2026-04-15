import math

import abcvoting.experiments.store as store


def properties_table(
    file_name: str,
    input_str_list: list[str] | None = None,
    avg_only: bool = False,
    run_alg_list: list[str] | None = None,
    run_comm_size_list: list[int] | None = None,
    properties_list: list[str] | None = None,
):
    if input_str_list is None:
        input_str_list = store.get_profile_config_list(file_name)

    for profile_config_id in input_str_list:
        print(
            "-----------------------------------------------------------------------"
        )
        profile_metadata = store.load_profile_metadata(profile_config_id, file_name)
        print(f"Profile configuration: {profile_config_id}")
        print(f"  Algorithm: {profile_metadata.gen_algorithm}")
        print(f"  Candidates: {profile_metadata.num_candidates}")
        print(f"  Voters: {profile_metadata.num_voters}")
        print(
            "      ---------------------------------------------------------------"
        )
        seeding_list = store.get_input_seeding_ids_list(profile_config_id, file_name)
        for input_seeding_id in seeding_list:
            algorithm_result_list = store.get_algorithm_result_ids_list(
                profile_config_id=profile_config_id, 
                input_seeding_id=input_seeding_id, 
                filename=file_name
            )
            algorithm_result_list.sort(key=lambda x: (x[1].committee_size, x[1].algorithm_name, x[1].exhaustive, x[1].algorithm_seed))
            alg = None
            comm_size = None
            properties_for_avg: list[store.ResultProperties] = []
            for algorithm_result_id, algorithm_metadata in algorithm_result_list:
                if run_alg_list is not None and algorithm_metadata.algorithm_name not in run_alg_list:
                    continue
                if run_comm_size_list is not None and algorithm_metadata.committee_size not in run_comm_size_list:
                    continue
                result, properties = store.load_result_with_properties(
                    profile_config_id=profile_config_id, 
                    input_seeding_id=input_seeding_id, 
                    algorithm_result_id=algorithm_result_id, 
                    filename=file_name
                )
                if algorithm_metadata.algorithm_name != alg or algorithm_metadata.committee_size != comm_size:
                    if len(properties_for_avg) > 0:
                        # calculate the averages and print, continue with next algorithm
                        avg_EJR_plus_fraction = sum(p.EJR_plus_fraction for p in properties_for_avg if p.EJR_plus_fraction is not None) / len([p for p in properties_for_avg if p.EJR_plus_fraction is not None])
                        print(f"      Average properties for Algorithm: {alg}, Committee size: {comm_size}")
                        if properties_list is None or "EJR_plus_fraction" in properties_list:
                            print(f"          Average EJR_plus_fraction: {avg_EJR_plus_fraction}")
                    
                    alg = algorithm_metadata.algorithm_name
                    comm_size = algorithm_metadata.committee_size
                    print(
                        f"      Algorithm: {alg}, Committee size: {comm_size}"
                    )
                    properties_for_avg = []
                if not avg_only:
                    print(
                        f"      Input seeding: {input_seeding_id}, "
                        
                    )
                    if properties is not None:
                        if properties_list is None or "EJR_plus_fraction" in properties_list:
                            print(f"          EJR_plus_fraction: {properties.EJR_plus_fraction}")
                        if properties_list is None or "priceable_fraction" in properties_list:
                            print(f"          priceable_fraction: {properties.priceable_fraction}")
                
properties_table(
    file_name="testfile_2.json",)