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