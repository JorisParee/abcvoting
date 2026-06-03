import math
from typing import Callable

from abcvoting.experiments.properties import normalizeLottery
from abcvoting.preferences import Profile
from abcvoting.randomized import Candidate, WeightedCandidateSet
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as mcm
import numpy as np
from fractions import Fraction
import io
import base64
from abcvoting.scores import thiele_score


def visualize_approval_profile(profile: Profile,
                               voter_order: list[int] | None =None,
                               candidate_order: list[int] | None=None,
                               figsize: tuple[int, int]=(14, 8)):
    """
    Visualize approval profile as a heatmap showing which voters approve which candidates.
    
    Parameters
    ----------
    profile : Profile
        The profile to visualize
    voter_order : list, optional
        Custom order for voters on the x-axis (list of voter indices).
        If None, use default order [0, 1, 2, ...].
    candidate_order : list, optional
        Custom order for candidates on the y-axis (list of candidate IDs).
        If None, use default order from profile.candidates.
    figsize : tuple
        Figure size (width, height) in inches. Default: (14, 8)
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    # Create approval matrix: rows = candidates, columns = voters expanded by weight
    num_candidates = len(profile.candidates)
    num_voters = len(profile)

    # Determine voter ordering (indices) before expansion
    voter_indices = voter_order if voter_order is not None else list(range(num_voters))

    # Compute how many columns each voter takes based on their weight.
    # Use rounding to nearest int and ensure at least 1 column per voter.
    col_counts: list[int] = [math.ceil(v.weight) for v in profile]
    total_cols = sum(col_counts)

    # Fill matrix: expand voters into repeated columns according to weight
    col = 0
    approval_matrix = np.zeros((num_candidates, total_cols))
    voters_display: list[str] = []
    for vi in voter_indices:
        voter = profile[vi]
        for _rep in range(voter.weight):
            for candidate in voter.approved:
                approval_matrix[candidate, col] = 1
            voters_display.append(str(vi))
            col += 1

    # Apply candidate ordering if provided
    if candidate_order is not None:
        approval_matrix = approval_matrix[candidate_order, :]
        candidates_display = [str(c) for c in candidate_order]
    else:
        candidates_display = [str(c) for c in profile.candidates]
    
    # Plot heatmap
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(approval_matrix, cmap='binary', aspect='auto', interpolation='nearest')
    
    # Set labels
    ax.set_xticks(range(len(voters_display)))
    ax.set_yticks(range(len(candidates_display)))
    ax.set_xticklabels(voters_display)
    ax.set_yticklabels(candidates_display)
    
    ax.set_xlabel('Voters', fontsize=12, fontweight='bold')
    ax.set_ylabel('Candidates', fontsize=12, fontweight='bold')
    ax.set_title('Voter Approval Profile', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.show()

    
def plot_fractional_committee(fractional_committee: list[tuple[int, Fraction]],
                              candidate_order: list[int] | None = None,
                              title: str = "Fractional Committee Distribution",
                              figsize: tuple[int, int] = (10, 6)):
    """
    Create a bar chart showing the fractional committee distribution.
    
    Parameters
    ----------
    fractional_committee : list[tuple[int, Fraction]]
        List of (candidate, fraction) pairs representing the fractional committee.
    candidate_order : list[int], optional
        Custom order for candidates on the x-axis (list of candidate IDs).
        If None, use default order from fractional_committee.
    title : str
        Title for the plot. Default: "Fractional Committee Distribution".
    figsize : tuple[int, int]
        Figure size (width, height) in inches. Default: (10, 6).
    """

    if len(fractional_committee) == 0:
        print("fractional committee is empty")
        return

    # Unzip candidates and fractions
    candidates, fractions = zip(*fractional_committee)
    
    # Apply custom candidate order if provided
    if candidate_order is not None:
        ordered_fractions = [dict(fractional_committee).get(c, 0) for c in candidate_order]
        candidates = candidate_order
        fractions = ordered_fractions
    
    # Plot
    plt.figure(figsize=figsize)
    x = np.arange(len(candidates))
    plt.bar(x, [float(f) for f in fractions])
    plt.xticks(x, [str(c) for c in candidates])
    plt.xlabel('Candidates', fontsize=12, fontweight='bold')
    plt.ylabel('Fraction in Committee', fontsize=12, fontweight='bold')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()
                              

def plot_single_rule_barchart(result: list[WeightedCandidateSet],
                              candidate_order: list[int] | None = None,
                              normalize: bool = False,
                              title: str = "Candidate Distribution",
                              figsize: tuple[int, int] = (10, 6)):
    """
    Create a bar chart showing the fractional committee distribution for a single rule.
    
    Parameters
    ----------
    result : list[WeightedCandidateSet]
        The result from a randomized rule (list of weighted committees).
    candidate_order : list[int], optional
        Custom order for candidates on the x-axis (list of candidate IDs).
        If None, use default order.
    normalize : bool
        If True, divide by the number of committees. Default: False.
    title : str
        Title for the plot. Default: "Candidate Distribution".
    figsize : tuple[int, int]
        Figure size (width, height) in inches. Default: (10, 6).
    """
    # Calculate total weight for each candidate
    candidate_weights: dict[int, Fraction] = {}
    for weighted_committee in result:
        for candidate in weighted_committee.candidateSet:
            if candidate not in candidate_weights:
                candidate_weights[candidate] = Fraction(0)
            candidate_weights[candidate] += weighted_committee.weight
    
    # Normalize if requested
    if normalize:
        normalization_factor = sum([weighted_committee.weight for weighted_committee in result])
        candidate_weights = {c: w / normalization_factor for c, w in candidate_weights.items()}
    
    plot_fractional_committee(fractional_committee=list(candidate_weights.items()),
                              candidate_order=candidate_order,
                              title=title,
                              figsize=figsize)


def plot_grouped_rules_barchart(results_dict: dict[str, list[WeightedCandidateSet]],
                                candidate_order: list[int] | None = None,
                                normalize: bool = False,
                                title: str = "Grouped Rule Comparison",
                                figsize: tuple[int, int] = (14, 6)):
    """
    Create a grouped bar chart comparing fractional committees across multiple rules.
    
    Parameters
    ----------
    results_dict : dict[str, list[WeightedCandidateSet]]
        Dictionary where keys are rule names and values are result lists.
    candidate_order : list[int], optional
        Custom order for candidates on the x-axis (list of candidate IDs).
        If None, use default order.
    normalize : bool
        If True, divide by the number of committees for each rule. Default: False.
    title : str
        Title for the plot. Default: "Grouped Rule Comparison".
    figsize : tuple[int, int]
        Figure size (width, height) in inches. Default: (14, 6).
    """
    # Calculate weights for each rule and candidate
    all_weights = {}
    all_candidates = set()
    
    for rule_name, result in results_dict.items():
        candidate_weights = {}
        for weighted_committee in result:
            for candidate in weighted_committee.candidateSet:
                if candidate not in candidate_weights:
                    candidate_weights[candidate] = 0
                candidate_weights[candidate] += weighted_committee.weight
        
        # Normalize if requested
        if normalize:
            normalization_factor = sum([weighted_committee.weight for weighted_committee in result])
            candidate_weights = {c: w / normalization_factor for c, w in candidate_weights.items()}
        
        all_weights[rule_name] = candidate_weights
        all_candidates.update(candidate_weights.keys())
    
    # Determine candidate order
    if candidate_order is not None:
        candidates = candidate_order
    else:
        candidates = sorted(all_candidates)
    
    # Prepare data for grouped bar chart
    x = np.arange(len(candidates))
    width = 0.8 / len(results_dict)
    
    # Plot
    plt.figure(figsize=figsize)
    
    for i, (rule_name, candidate_weights) in enumerate(all_weights.items()):
        weights = [candidate_weights.get(c, 0) for c in candidates]
        offset = width * (i - len(results_dict) / 2 + 0.5)
        plt.bar(x + offset, weights, width, label=rule_name)
    
    plt.xticks(x, [str(c) for c in candidates])
    plt.xlabel('Candidates', fontsize=12, fontweight='bold')
    plt.ylabel('Weight (Fractional Committee Value)', fontsize=12, fontweight='bold')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend()
    plt.tight_layout()
    plt.show()



def make_fractional_committee_fig(fractional_committee: list[tuple[int, Fraction]],
                              candidate_order: list[int] | None = None,
                              figsize: tuple[int, int] = (2, 1),
                              show_y_axis: bool = True):
    """
    Create a bar chart showing the fractional committee distribution.
    
    Parameters
    ----------
    fractional_committee : list[tuple[int, Fraction]]
        List of (candidate, fraction) pairs representing the fractional committee.
    candidate_order : list[int], optional
        Custom order for candidates on the x-axis (list of candidate IDs).
        If None, use default order from fractional_committee.
    title : str
        Title for the plot. Default: "Fractional Committee Distribution".
    figsize : tuple[int, int]
        Figure size (width, height) in inches. Default: (10, 6).
    """

    if len(fractional_committee) == 0:
        return "Empty"

    # Unzip candidates and fractions
    candidates, fractions = zip(*fractional_committee)
    
    # Apply custom candidate order if provided
    if candidate_order is not None:
        ordered_fractions = [dict(fractional_committee).get(c, 0) for c in candidate_order]
        candidates = candidate_order
        fractions = ordered_fractions
    
    # Plot

    fig, ax = plt.subplots(figsize=figsize)

    x = np.arange(len(candidates))
    plt.bar(x, [float(f) for f in fractions])
    ax.set_xticks(x, [str(c) for c in candidates])
    ax.set_ylim((0,1))

    if not show_y_axis:
        ax.set_yticks([])

    plt.tight_layout()

    # Convert to base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)

    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    return f'<img src="data:image/png;base64,{img_base64}" width="{figsize[0]*100}" height="{figsize[1]*100}"/>'

def make_mini_boxplot_fig(values, y_range: tuple[float|None , float|None] | None=None, figsize: tuple[int, int] = (2, 1), show_y_axis: bool = False):
    if not values:
        return ""

    fig, ax = plt.subplots(figsize=(figsize[0] + (0.3 if show_y_axis else 0), figsize[1]))

    ax.boxplot(values, vert=True, widths=0.6)

    # Remove all visual clutter
    ax.set_xticks([])
    if not show_y_axis:
        ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

    # Apply shared y-axis range if provided
    if y_range is not None:
        ax.set_ylim(bottom=y_range[0], top = y_range[1])

    plt.tight_layout()

    # Convert to base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)

    img_base64 = base64.b64encode(buf.read()).decode('utf-8')

    return f'<img src="data:image/png;base64,{img_base64}" width="{figsize[0]*100}" height="{figsize[1]*100}"/>'

def make_grouped_barchart(input: dict[str, list[tuple[str, float]]], order: list[str] | None = None, figsize: tuple[int, int]= (6,3), show_y_label:bool = False):
    # Extract all names from the input data
    all_names: set = set()
    for group, values in input.items():
        for name, value in values:
            all_names.add(name)

    # Determine the order of names on x-axis
    if order is not None:
        all_names_list = order + [item for item in all_names.difference(set(order))]
    else:
        all_names_list = sorted(all_names)

    x = np.arange(len(all_names_list))
    width = 0.8 / len(input)
    
    # Plot
    fig, ax = plt.subplots(figsize=figsize)

    for i, (group, values) in enumerate(input.items()):
        # Create a mapping of name to value for this group
        values_dict = {name: value for name, value in values}
        # Get values in the correct order, using 0 for missing names
        ordered_values = [values_dict.get(name, 0) for name in all_names_list]
        
        offset = width * (i - len(input) / 2 + 0.5)
        ax.bar(x + offset, [float(value) for value in ordered_values], width, label=group)

    ax.set_xticks(x, all_names_list)

    if show_y_label:
        ax.set_yticks([0,1])

    plt.tight_layout()

    # Convert to base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)

    img_base64 = base64.b64encode(buf.read()).decode('utf-8')

    return f'<img src="data:image/png;base64,{img_base64}" width="{figsize[0]*100}" height="{figsize[1]*100}"/>'


def make_grouped_frac_committee_barchart(frac_committee_dict: dict[str, list[tuple[int,Fraction]]],
                                candidate_order: list[int] | None = None,
                                show_y_label: bool = False,
                                figsize: tuple[int, int] = (3, 1)):
    """
    Create a grouped bar chart comparing fractional committees across multiple rules.
    
    Parameters
    ----------
   candidate_order : list[int], optional
        Custom order for candidates on the x-axis (list of candidate IDs).
        If None, use default order.
    figsize : tuple[int, int]
        Figure size (width, height) in inches. Default: (14, 6).
    """
    # Calculate weights for each rule and candidate
    all_weights = {}
    all_candidates = set()

    
    
    for rule_name, result in frac_committee_dict.items():
        candidate_weights = {cand: weight for (cand, weight) in result}
        all_weights[rule_name] = candidate_weights
        all_candidates.update(candidate_weights.keys())
    
    # Determine candidate order
    if candidate_order is not None:
        candidates = candidate_order
    else:
        candidates = sorted(all_candidates)
    
    # Prepare data for grouped bar chart
    x = np.arange(len(candidates))
    width = 0.8 / len(frac_committee_dict)
    
    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    
    for i, (rule_name, candidate_weights) in enumerate(all_weights.items()):
        weights = [candidate_weights.get(c, 0) for c in candidates]
        offset = width * (i - len(frac_committee_dict) / 2 + 0.5)
        ax.bar(x + offset, weights, width, label=rule_name)
    
    ax.set_xticks(x, [str(c) for c in candidates])
    if show_y_label:
        ax.set_yticks([0,1])
    #ax.legend()
    ax.set_ylim(bottom=0, top = 1)

    
    plt.tight_layout()

    # Convert to base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)

    img_base64 = base64.b64encode(buf.read()).decode('utf-8')

    return f'<img src="data:image/png;base64,{img_base64}" width="{figsize[0]*100}" height="{figsize[1]*100}"/>'

def make_frac_committee_compare_fig(
        frac_committee1: list[tuple[int,Fraction]],
        frac_committee2: list[tuple[int,Fraction]],
        rules_name: tuple[str, str] | None = None,
        candidate_order: list[int] | None = None,
        show_y_label: bool = False,
        figsize: tuple [int, int] = (3, 1),
):
    if rules_name is None:
        rules_name = ("1", "2")

    return make_grouped_frac_committee_barchart(
        frac_committee_dict={rules_name[0]: frac_committee1, rules_name[1]: frac_committee2},
        show_y_label=show_y_label,
        figsize=figsize,
        candidate_order=candidate_order,
    )

def make_lottery_fig(lottery: list[WeightedCandidateSet], profile: Profile, figsize: tuple[int, int] = (6, 3)):
    """
    Create a bar chart showing the fractional committee distribution for a single rule.
    
    Parameters
    ----------
    lottery : list[WeightedCandidateSet]
        The result from a randomized rule (list of weighted committees).
    profile: Profile
        The profile to use for calculating PAV scores for ordering.
    figsize : tuple[int, int]
        Figure size (width, height) in inches. Default: (10, 6).
    """
    all_committees = [comm1.candidateSet for comm1 in lottery]

    all_committees_with_score = []
    for comm in all_committees:
        all_committees_with_score.append((comm, thiele_score("pav", profile, comm)) )
    sorted_committees = [str(comm) for comm, score in sorted(all_committees_with_score, key=lambda x: x[1], reverse=True)]

    bars = {"alg1": [(str(comm1.candidateSet), float(comm1.weight)) for comm1 in lottery]}

    return make_grouped_barchart(bars, sorted_committees, figsize)


def make_lottery_overlap_fig(lottery1: list[WeightedCandidateSet], lottery2: list[WeightedCandidateSet], profile: Profile, figsize: tuple[int, int] = (6, 3)):
    """
    Create a bar chart showing committees from lottery1 ordered by PAV score, with bar heights representing overlap weights.
    """

    all_committees = [comm1.candidateSet for comm1 in lottery1]
    for item in [comm2.candidateSet for comm2 in lottery2]:
        if item not in all_committees:
            all_committees.append(item)

    all_committees_with_score = []
    for comm in all_committees:
        all_committees_with_score.append((comm, thiele_score("pav", profile, comm)) )
    sorted_committees = [str(comm) for comm, score in sorted(all_committees_with_score, key=lambda x: x[1], reverse=True)]


    bars = {"alg1": [(str(comm1.candidateSet), float(comm1.weight)) for comm1 in lottery1],
            "alg2": [(str(comm2.candidateSet), float(comm2.weight)) for comm2 in lottery2]}


    return make_grouped_barchart(bars, sorted_committees, figsize)

def make_correlation_heatmap_fig(lottery: list[WeightedCandidateSet],
                                  correlation_index_function: Callable[[Candidate, Candidate, list[WeightedCandidateSet]], float],
                                  profile: Profile,
                                  candidate_order: list[int] | None = None,
                                  show_y_label: bool = False,
                                  color_range: tuple[float| None, float|None] = (None, None),
                                  center: float | None = None,
                                  figsize: tuple[int, int] = (3, 3)):
    """
    Makes a heatmap plot with candidates on both axes, showing the correlation index between each pair of candidates.
    Uses a diverging color map where positive correlations are green and negative are red.
    NaN values (impossible correlations) are shown in black.
    """
    # Determine candidate order
    if candidate_order is not None:
        candidates = candidate_order
    else:
        candidates = sorted(profile.candidates)
    
    # Compute correlation matrix
    n = len(candidates)
    correlation_matrix = np.full((n, n), np.nan, dtype=float)
    
    for i, cand1 in enumerate(candidates):
        for j, cand2 in enumerate(candidates):
            if i == j:
                correlation_matrix[i, j] = 0  # No self-correlation
            else:
                corr = correlation_index_function(cand1, cand2, lottery)
                correlation_matrix[i, j] = corr
    
    # Create masked array for NaN values
    masked_matrix = np.ma.masked_invalid(correlation_matrix)
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=figsize)
    
    # Use a diverging colormap centered at 0
    cmap = mcm.get_cmap('RdYlGn')
    # Set bad values (NaN) to black
    cmap.set_bad('black')
    
    # Calculate vmin/vmax from valid values
    valid_data = masked_matrix.compressed()
    if len(valid_data) > 0:
        vmin = np.min(valid_data)
        vmax = np.max(valid_data)
        # Ensure 0 is included in the range for centering
        vmin = min(vmin, -abs(vmax) if vmax > 0 else vmin)
        vmax = max(vmax, abs(vmin) if vmin < 0 else vmax)
    else:
        vmin, vmax = -1, 1
    

    if center is not None:
        if vmax <= center:
            vmax = center + 1
        if vmin > center:
            vmin = center - 1
        norm = mcolors.TwoSlopeNorm(vmin=vmin if color_range[0] is None else color_range[0], 
                                    vcenter=center, 
                                    vmax=vmax if color_range[1] is None else color_range[1])
    else:
        norm = mcolors.Normalize(vmin=vmin if color_range[0] is None else color_range[0], vmax=vmax if color_range[1] is None else color_range[1])
    
    im = ax.imshow(masked_matrix, cmap=cmap, norm=norm, aspect='equal')
    
    # Set ticks and labels
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([str(c) for c in candidates])
    ax.set_yticklabels([str(c) for c in candidates])
    
    if show_y_label:
        ax.set_ylabel('Candidates')
        ax.set_xlabel('Candidates')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Correlation')
    
    plt.tight_layout()
    
    # Convert to base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    return f'<img src="data:image/png;base64,{img_base64}" width="{figsize[0]*100}" height="{figsize[1]*100}"/>'


# ============================================================================
# Seed-Level Visualization Functions (Profile Properties)
# ============================================================================


def make_approval_profile_fig(profile: Profile,
                              voter_order: list[int] | None = None,
                              candidate_order: list[int] | None = None,
                              reorder:bool=True,
                              figsize: tuple[int, int] = (14, 8)):
    """
    Create a base64-encoded HTML image of the approval profile heatmap.
    
    Parameters
    ----------
    profile : Profile
        The profile to visualize
    voter_order : list, optional
        Custom order for voters on the x-axis (list of voter indices).
    candidate_order : list, optional
        Custom order for candidates on the y-axis (list of candidate IDs).
    figsize : tuple
        Figure size (width, height) in inches. Default: (14, 8)
        
    Returns
    -------
    str
        HTML img tag with base64-encoded PNG
    """
    # Create approval matrix: rows = candidates, columns = voters expanded by weight
    num_candidates = len(profile.candidates)
    num_voters = len(profile)



    if reorder and candidate_order is None:
        candidate_order = sorted( profile.candidates, key=lambda cand: len([vi for vi, v in enumerate(profile) if cand in v.approved]), reverse=True)
    else:
        candidate_order = profile.candidates

    # Determine voter ordering (indices) before expansion
    if voter_order is not None: 
        voter_indices = voter_order 
    elif reorder:
        voter_indices = sorted(list(range(num_voters)), key=lambda vi: str([cand in profile[vi].approved for cand in candidate_order]), reverse=True)
    else:
        voter_indices = list(range(num_voters))

    # Compute how many columns each voter takes based on their weight
    col_counts: list[int] = [math.ceil(v.weight) for v in profile]
    total_cols = sum(col_counts)

    # Fill matrix: expand voters into repeated columns according to weight
    col = 0
    approval_matrix = np.zeros((num_candidates, total_cols))
    voters_display: list[str] = []
    for vi in voter_indices:
        voter = profile[vi]
        for _rep in range(voter.weight):
            for candidate in voter.approved:
                approval_matrix[candidate, col] = 1
            voters_display.append(str(vi))
            col += 1

    # Apply candidate ordering if provided
    if candidate_order is not None:
        approval_matrix = approval_matrix[candidate_order, :]
        candidates_display = [str(c) for c in candidate_order]
    else:
        candidates_display = [str(c) for c in profile.candidates]
    
    # Plot heatmap
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(approval_matrix, cmap='binary', aspect='auto', interpolation='nearest')
    
    # Set labels
    ax.set_xticks(range(len(voters_display)))
    ax.set_yticks(range(len(candidates_display)))
    ax.set_xticklabels(voters_display)
    ax.set_yticklabels(candidates_display)
    
    ax.set_xlabel('Voters', fontsize=12, fontweight='bold')
    ax.set_ylabel('Candidates', fontsize=12, fontweight='bold')
    ax.set_title('Voter Approval Profile', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    # Convert to base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    return f'<img src="data:image/png;base64,{img_base64}" width="{figsize[0]*100}" height="{figsize[1]*100}"/>'


def make_approval_ratios_fig(profile: Profile,
                            figsize: tuple[int, int] = (10, 6)):
    """
    Create a bar chart showing the approval ratio for each candidate.
    
    For each candidate, the approval ratio is: (number of voters who approve) / (total voters).
    Accounts for weighted voters.
    
    Parameters
    ----------
    profile : Profile
        The profile to analyze
    figsize : tuple
        Figure size (width, height) in inches. Default: (10, 6)
        
    Returns
    -------
    str
        HTML img tag with base64-encoded PNG
    """
    # Calculate total voter weight
    total_voter_weight = sum(v.weight for v in profile)
    
    # Calculate approval ratio per candidate
    approval_counts = {c: 0 for c in profile.candidates}
    for voter in profile:
        for candidate in voter.approved:
            approval_counts[candidate] += voter.weight #type: ignore
    
    # Compute ratios
    approval_ratios = [(c, approval_counts[c] / total_voter_weight) for c in profile.candidates]
    
    # Sort by ratio descending
    approval_ratios.sort(key=lambda x: x[1], reverse=True)
    candidates, ratios = zip(*approval_ratios) if approval_ratios else ([], [])
    
    # Create bar chart
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(candidates))
    ax.bar(x, ratios)
    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in candidates])
    ax.set_xlabel('Candidates', fontsize=12, fontweight='bold')
    ax.set_ylabel('Approval Ratio', fontsize=12, fontweight='bold')
    ax.set_title('Voter Approval Ratios', fontsize=14, fontweight='bold')
    ax.set_ylim((0, 1))
    
    plt.tight_layout()
    
    # Convert to base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    return f'<img src="data:image/png;base64,{img_base64}" width="{figsize[0]*100}" height="{figsize[1]*100}"/>'


def make_lindahl_equilibrium_fig(fractional_committee: list[tuple[int, Fraction]],
                                candidate_order: list[int] | None = None,
                                figsize: tuple[int, int] = (10, 6)):
    """
    Create a bar chart for a Lindahl equilibrium (fractional committee).
    
    Parameters
    ----------
    fractional_committee : list[tuple[int, Fraction]]
        List of (candidate, fraction) pairs
    candidate_order : list[int], optional
        Custom order for candidates on the x-axis
    figsize : tuple
        Figure size (width, height) in inches. Default: (10, 6)
        
    Returns
    -------
    str
        HTML img tag with base64-encoded PNG
    """
    if len(fractional_committee) == 0:
        return "No Lindahl equilibrium data"
    
    # Unzip candidates and fractions
    candidates, fractions = zip(*fractional_committee)
    
    # Apply custom candidate order if provided
    if candidate_order is not None:
        ordered_fractions = [dict(fractional_committee).get(c, 0) for c in candidate_order]
        candidates = candidate_order
        fractions = ordered_fractions
    
    # Create bar chart
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(candidates))
    ax.bar(x, [float(f) for f in fractions])
    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in candidates])
    ax.set_xlabel('Candidates', fontsize=12, fontweight='bold')
    ax.set_ylabel('Fraction in Committee', fontsize=12, fontweight='bold')
    ax.set_title('Lindahl Equilibrium', fontsize=14, fontweight='bold')
    ax.set_ylim((0, 1))
    
    plt.tight_layout()
    
    # Convert to base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    return f'<img src="data:image/png;base64,{img_base64}" width="{figsize[0]*100}" height="{figsize[1]*100}"/>'


def make_candidate_overlap_matrix_fig(profile: Profile,
                                     figsize: tuple[int, int] = (8, 8)):
    """
    Create a heatmap showing voter overlap between candidates.
    
    For each pair of candidates (c1, c2), the cell shows:
    "count - percentage" where percentage = (voters approving both) / (voters approving c1)
    
    Parameters
    ----------
    profile : Profile
        The profile to analyze
    figsize : tuple
        Figure size (width, height) in inches. Default: (8, 8)
        
    Returns
    -------
    str
        HTML img tag with base64-encoded PNG
    """
    candidates = profile.candidates
    n = len(candidates)
    
    # Build matrices for overlap count and percentage
    overlap_count_matrix = np.zeros((n, n))
    overlap_pct_matrix = np.zeros((n, n))
    
    for i, c1 in enumerate(candidates):
        # Get voters who approve c1
        c1_voters = set()
        for voter in profile:
            if c1 in voter.approved:
                c1_voters.add(id(voter))
        
        c1_count = len(c1_voters)
        
        for j, c2 in enumerate(candidates):
            if i == j:
                overlap_pct_matrix[i, j] = 1.0
                overlap_count_matrix[i, j] = c1_count
            else:
                # Get voters who approve both c1 and c2
                overlap_voters = 0
                for voter in profile:
                    if c1 in voter.approved and c2 in voter.approved:
                        overlap_voters += 1
                
                overlap_count_matrix[i, j] = overlap_voters
                if c1_count > 0:
                    overlap_pct_matrix[i, j] = overlap_voters / c1_count
                else:
                    overlap_pct_matrix[i, j] = 0
    
    # Create heatmap using percentage
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(overlap_pct_matrix, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
    
    # Add text annotations with "count - percentage"
    for i in range(n):
        for j in range(n):
            count = int(overlap_count_matrix[i, j])
            pct = overlap_pct_matrix[i, j]
            text = f"{count}\n{pct:.2f}"
            ax.text(j, i, text, ha="center", va="center", color="black", fontsize=9)
    
    # Set labels
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([str(c) for c in candidates])
    ax.set_yticklabels([str(c) for c in candidates])
    ax.set_xlabel('Candidate (column)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Candidate (row)', fontsize=12, fontweight='bold')
    ax.set_title('Voter Overlap Between Candidates', fontsize=14, fontweight='bold')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Overlap Ratio')
    
    plt.tight_layout()
    
    # Convert to base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    return f'<img src="data:image/png;base64,{img_base64}" width="{figsize[0]*100}" height="{figsize[1]*100}"/>'


def make_fractional_committee_distribution_histogram_fig(
    positions: tuple[list[tuple[int, tuple[float, float]]], list[tuple[int, tuple[float, float]]]] | None,
    use: str = 'candidates',
    ranges: tuple[float, float, float, float] = (-3, 3, -3, 3),
    num_cells: int = 60,
    epsilon: float = 0.0004,
    T: float | None = None,
    figsize: tuple[int, int] = (3, 3),
    cmap: str = 'Blues',
    show_colorbar: bool = True,
):
    """
    Create a distribution histogram from generated candidate or voter positions.

    Parameters
    ----------
    positions : tuple[list[tuple[int, tuple[float, float]]], list[tuple[int, tuple[float, float]]]] | None
        A pair of lists containing candidate and voter positions.
    use : str
        Whether to histogram 'candidates' or 'voters'.
    ranges : tuple[float, float, float, float]
        Plot bounds as (x_min, x_max, y_min, y_max).
    num_cells : int
        Number of cells per axis in the histogram. Default: 120.
    epsilon : float
        Scaling parameter in the arctan intensity formula.
    T : float | None
        Total weight across all cells. If None, it is computed automatically.
    figsize : tuple[int, int]
        Figure size in inches.
    cmap : str
        Colormap name.
    show_colorbar : bool
        Whether to show the colorbar.
    """
    if positions is None:
        return "No position data available"

    candidate_positions, voter_positions = positions
    if use == 'candidates':
        source_positions = [pos for _, pos in candidate_positions]
    elif use == 'voters':
        source_positions = [pos for _, pos in voter_positions]
    else:
        raise ValueError("use must be 'candidates' or 'voters'")

    weighted_positions = [(pos, 1.0) for pos in source_positions]
    return make_fractional_committee_histogram_fig(
        winning_committee=weighted_positions,
        ranges=ranges,
        num_cells=num_cells,
        epsilon=epsilon,
        T=T,
        figsize=figsize,
        cmap=cmap,
        show_colorbar=show_colorbar,
    )


def make_euclidean_viz_fig(
                          positions: tuple[list[tuple[float, float]], 
                                         list[tuple[float, float]]],
                          winning_committee: list[tuple[tuple[float, float], float]] = [], 
                          ranges: tuple[int, int, int, int] = (-3, 3, -3, 3),
                          figsize: tuple[int, int] = (3,3)):
    """
    Visualize candidates and voters in euclidean space with proximity-based color blending.
    
    - Candidates plotted as dots, voters as dots
    - Colors blend based on proximity: red when close to candidates only, green when close to voters only,
      blended when close to both, white when far from both
    
    Parameters
    ----------
    profile : Profile
        The profile (used for reference)
    positions : tuple
        (candidate_positions, voter_positions) where each is list[(id, (x, y))]
    figsize : tuple
        Figure size (width, height) in inches. Default: (10, 10)
        
    Returns
    -------
    str
        HTML img tag with base64-encoded PNG
    """
    candidate_positions, voter_positions = positions
    
    if not candidate_positions and not voter_positions and not winning_committee:
        return "No position data available"
    
    # Extract coordinate arrays
    cand_coords = np.array(candidate_positions)
    voter_coords = np.array(voter_positions)
    winning_coords = np.array([cand[0] for cand in winning_committee])
    
    # Get bounds for the plot
    if ranges:
        x_min, x_max, y_min, y_max = ranges
    else:
        all_coords = np.vstack([cand_coords, voter_coords, winning_coords])
        x_min, y_min = all_coords.min(axis=0)
        x_max, y_max = all_coords.max(axis=0)
    margin = 0.1 * max(x_max - x_min, y_max - y_min)
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    if candidate_positions:
        # Plot candidates (red)
        ax.scatter(cand_coords[:, 0], cand_coords[:, 1], c='red', s=50, label='Candidates', zorder=3)
    if voter_positions:
        ax.scatter(voter_coords[:, 0], voter_coords[:, 1], c=['green'], s=25, zorder=2)

    for winner_pos, weight in winning_committee:
        if weight <= 0:
            continue
        ax.scatter(winner_pos[0], winner_pos[1], c='blue', s=50* weight, zorder=4)

    # # Plot voters (green) with color blending
    # for voter_idx, voter_pos in voter_positions:
    #     # Calculate distances to nearest candidate and nearest voter
    #     dist_to_nearest_cand = np.min(np.linalg.norm(cand_coords - voter_pos, axis=1))
    #     dist_to_nearest_voter = np.min(np.linalg.norm(voter_coords - voter_pos, axis=1))
        
    #     # Threshold for "close" (10% of coordinate range)
    #     threshold = 0.1 * max(x_max - x_min, y_max - y_min)
        
    #     # Determine color based on proximity
    #     # Use exponential decay for smooth blending
    #     if dist_to_nearest_cand < 0.001 and dist_to_nearest_voter < 0.001:
    #         # Same point as candidate - use red
    #         color = 'red'
    #     elif dist_to_nearest_voter < 0.001:
    #         # Same point as another voter - use green
    #         color = 'green'
    #     else:
    #         # Compute weights based on distance (inverse exponential)
    #         cand_weight = np.exp(-dist_to_nearest_cand / threshold) if threshold > 0 else 0
    #         voter_weight = np.exp(-dist_to_nearest_voter / threshold) if threshold > 0 else 0
            
    #         total_weight = cand_weight + voter_weight
            
    #         if total_weight < 0.01:
    #             # Far from both - white
    #             color = np.array([1.0, 1.0, 1.0])
    #         else:
    #             # Blend: red weight, green weight, white fills remaining
    #             red_intensity = cand_weight / total_weight
    #             green_intensity = voter_weight / total_weight
    #             blue_intensity = 0
    #             white_intensity = 1 - (red_intensity + green_intensity)
                
    #             # Mix colors: (red_intensity * red) + (green_intensity * green) + (white_intensity * white)
    #             color = np.array([red_intensity + white_intensity, 
    #                             green_intensity + white_intensity, 
    #                             white_intensity])
        
    #     ax.scatter(voter_pos[0], voter_pos[1], c=[color], s=50, zorder=2)
    
    ax.set_xlabel('X', fontsize=12, fontweight='bold')
    ax.set_ylabel('Y', fontsize=12, fontweight='bold')
    # ax.set_title('Euclidean Space: Candidates (Red) and Voters (Green)', fontsize=14, fontweight='bold')
    # ax.legend()
    ax.set_xlim(x_min - margin, x_max + margin)
    ax.set_ylim(y_min - margin, y_max + margin)
    ax.set_aspect('equal')
    
    plt.tight_layout()
    
    # Convert to base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    return f'<img src="data:image/png;base64,{img_base64}" width="{figsize[0]*100}" height="{figsize[1]*100}"/>'


def make_fractional_committee_histogram_fig(
    winning_committee: list[tuple[tuple[float, float], float]] = [],
    ranges: tuple[float, float, float, float] = (-3, 3, -3, 3),
    num_cells: int = 60,
    epsilon: float = 0.0004,
    T: float | None = None,
    figsize: tuple[int, int] = (3, 3),
    cmap: str = 'Blues',
    show_colorbar: bool = True,
):
    """
    Create a histogram heatmap of weighted winners inside a bounded Euclidean square.

    The histogram sums the winning weights for each cell rather than counting member occurrences.
    The cell intensity is computed using the paper's formula:

        y = (2/pi) * atan(x / (epsilon * T))

    where x is the weight sum in a cell and T is the total weight across all cells.

    Parameters
    ----------
    positions : tuple[list[tuple[float, float]], list[tuple[float, float]]]
        Candidate and voter positions, accepted for API compatibility with make_euclidean_viz_fig.
    winning_committee : list[tuple[tuple[float, float], float]]
        List of (position, weight) pairs for committee members.
    ranges : tuple[float, float, float, float]
        Plot bounds as (x_min, x_max, y_min, y_max).
    num_cells : int
        Number of cells per axis in the histogram. Default: 120.
    epsilon : float
        Scaling parameter used in the arctan intensity transformation. Default: 0.0004.
    T : float | None
        Total weight across all cells. If None, it is computed from the input weights.
    figsize : tuple[int, int]
        Figure size in inches.
    cmap : str
        Matplotlib colormap name.
    show_colorbar : bool
        Whether to draw a colorbar.
    """
    if not winning_committee:
        return "No fractional committee histogram data"

    positions_array = np.array([pos for pos, _ in winning_committee], dtype=float)
    weights = np.array([float(weight) for _, weight in winning_committee], dtype=float)

    x_min, x_max, y_min, y_max = ranges
    x_edges = np.linspace(x_min, x_max, num_cells + 1)
    y_edges = np.linspace(y_min, y_max, num_cells + 1)

    hist, _, _ = np.histogram2d(
        positions_array[:, 0],
        positions_array[:, 1],
        bins=[x_edges, y_edges],
        weights=weights,
    )

    hist = hist.T

    if T is None:
        T = float(np.sum(hist))

    if T <= 0:
        return "No histogram density data"

    intensity = (2.0 / np.pi) * np.arctan(hist / (epsilon * T))
    intensity = np.clip(intensity, 0.0, 1.0)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(
        intensity,
        cmap=cmap,
        origin='lower',
        extent=(x_min, x_max, y_min, y_max),
        vmin=0.0,
        vmax=1.0,
        aspect='equal',
    )

    if show_colorbar:
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Intensity')

    plt.tight_layout()

    buf = io.BytesIO()
    plt.axis("off")
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)

    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    return f'<img src="data:image/png;base64,{img_base64}" width="{figsize[0]*100}" height="{figsize[1]*100}"/>'


def make_violin_fig(values: list[float], y_range: tuple[float, float] | None = None, show_y_axis: bool = False, figsize: tuple[int, int] = (3, 2)) -> str:
    if not values:
        return "-"

    if y_range is None:
        y_range = (0.0, max(values) + 0.1)

    fig, ax = plt.subplots(figsize=(figsize[0] , figsize[1]))


    # Create violin plot
    parts = ax.violinplot(values, widths=0.7, showmeans=True, showmedians=False)

    # Remove all visual clutter
    if not show_y_axis:
        ax.set_yticks([])

    ax.set_xticks([])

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
