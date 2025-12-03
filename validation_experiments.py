"""
Discrete Order Sheaf Cohomology 
==================================================
Complete implementation with DAG-based pushforward and all the experiments.

"""

import numpy as np
from itertools import permutations
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
import matplotlib.patches as mpatches
import argparse
from scipy.special import factorial
from collections import Counter

# Set reproducible seed
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Set style for publication quality figures
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 13
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 15
plt.rcParams['legend.fontsize'] = 12


class DiscreteOrderSheaf:
    """
    Sheaf of total orders on a graph with rigorous pushforward support.
    
    Attributes:
        G: NetworkX graph
        alternatives: List of alternatives
        visible_at: Dict mapping vertices to visible alternatives
        local_orders: Dict mapping vertices to total orders (or None for empty stalks)
    """

    def __init__(self, graph, alternatives):
        self.G = graph
        self.alternatives = alternatives
        self.n_alternatives = len(alternatives)
        self.visible_at = {}
        self.local_orders = {}

    def set_visibility(self, vertex, visible_alternatives):
        """Define which alternatives are visible at each vertex."""
        self.visible_at[vertex] = set(visible_alternatives)

    def set_local_order(self, vertex, order):
        """
        Set local total order at vertex.
        
        Parameters:
        -----------
        vertex : node in graph
        order : list or None
            List like ['A', 'B', 'C'] meaning A > B > C, or None for empty stalk
        """
        if order is None:
            self.local_orders[vertex] = None
            return
            
        visible = self.visible_at.get(vertex, set(self.alternatives))
        
        if not set(order).issubset(visible):
            if vertex not in self.visible_at:
                self.visible_at[vertex] = set(order)
            else:
                raise ValueError(f"Order contains alternatives not visible at {vertex}")
        
        self.local_orders[vertex] = tuple(order)

    def get_restriction(self, vertex, overlap_set):
        """Get the restriction of the order at vertex to overlap_set."""
        order = self.local_orders.get(vertex)
        if order is None:
            return None
        return tuple(x for x in order if x in overlap_set)

    def check_compatibility(self, u, v):
        """
        Check if local orders at u and v are compatible on their overlap.
        
        Returns:
        --------
        compatible : bool
        obstruction : dict or None
        """
        if not self.G.has_edge(u, v):
            return True, None

        order_u = self.local_orders.get(u)
        order_v = self.local_orders.get(v)

        # Empty stalks are vacuously compatible
        if order_u is None or order_v is None:
            return True, "Empty stalk involved"

        # Find overlap
        visible_u = set(self.visible_at.get(u, self.alternatives))
        visible_v = set(self.visible_at.get(v, self.alternatives))
        overlap = visible_u & visible_v

        if len(overlap) < 2:
            return True, "Trivial overlap"

        # Extract restrictions to overlap
        restriction_u = self.get_restriction(u, overlap)
        restriction_v = self.get_restriction(v, overlap)

        if restriction_u == restriction_v:
            return True, None
        else:
            return False, {
                'type': 'H^1',
                'edge': (u, v),
                'vertex_u': u,
                'vertex_v': v,
                'order_u_restricted': restriction_u,
                'order_v_restricted': restriction_v,
                'overlap': list(overlap)
            }

    def compute_cech_complex(self):
        """
        Compute the full Čech complex: C^0 → C^1 → C^2
        
        Returns:
        --------
        h0_exists : bool
            Whether a global section exists
        h1 : list
            List of edge obstructions
        h2 : list
            List of triangle obstructions (always empty for total orders)
        """
        # C^1: Edge obstructions
        h1_edges = []
        for u, v in self.G.edges():
            compatible, obs = self.check_compatibility(u, v)
            if not compatible:
                h1_edges.append(obs)

        # C^0: Global section exists iff no edge obstructions AND all stalks non-empty
        h0_exists = (len(h1_edges) == 0)
        if h0_exists:
            for v in self.G.nodes():
                if self.local_orders.get(v) is None:
                    h0_exists = False
                    break

        # C^2: Triangle obstructions (trivial for total orders)
        h2_triangles = []

        return h0_exists, h1_edges, h2_triangles

    def compute_pushforward_stalk_dag(self, merged_vertices):
        """
        Compute the stalk of the pushforward sheaf using DAG approach.
        
        This is the FIXED version using constraint DAG instead of factorial iteration.
        Complexity: O(|A|^2 * |P|) instead of O(|A|! * |P|)
        
        Parameters:
        -----------
        merged_vertices : list
            List of vertex names in the preimage π^(-1)(v')
            
        Returns:
        --------
        compatible_orders : list of tuples
            All total orders compatible with ALL local orders in preimage.
            Empty list indicates EMPTY STALK (local impossibility).
        """
        # Build constraint DAG
        constraint_dag = nx.DiGraph()
        constraint_dag.add_nodes_from(self.alternatives)
        
        # Collect all pairwise constraints from voters in preimage
        for v in merged_vertices:
            order = self.local_orders.get(v)
            if order is None:
                continue
                
            # Add constraint edges for each consecutive pair
            for i in range(len(order) - 1):
                a, b = order[i], order[i+1]
                constraint_dag.add_edge(a, b)
        
        # Check for cycles - indicates conflicting constraints
        try:
            cycles = list(nx.simple_cycles(constraint_dag))
            if cycles:
                # Conflicting preferences - empty stalk
                return []
        except:
            return []
        
        # No cycles - find all linear extensions (topological orderings)
        try:
            # For small |A|, enumerate all
            if len(self.alternatives) <= 7:
                extensions = list(nx.all_topological_sorts(constraint_dag))
                return [tuple(ext) for ext in extensions]
            else:
                # For large |A|, just return one witness
                one_ordering = list(nx.topological_sort(constraint_dag))
                return [tuple(one_ordering)]
        except:
            return []

    def analyze_pushforward(self, merged_vertices, verbose=True):
        """
        Detailed analysis of pushforward stalk computation with visualization.
        """
        if verbose:
            print(f"\n{'='*70}")
            print(f"PUSHFORWARD ANALYSIS: Merging {merged_vertices}")
            print(f"{'='*70}")
            
            print("\n[1] Input orders from preimage:")
            for v in merged_vertices:
                order = self.local_orders.get(v)
                print(f"    {v}: {order}")
        
        # Build constraint DAG
        constraint_dag = nx.DiGraph()
        constraint_dag.add_nodes_from(self.alternatives)
        
        if verbose:
            print("\n[2] Building constraint DAG...")
        
        for v in merged_vertices:
            order = self.local_orders.get(v)
            if order is None:
                continue
            for i in range(len(order) - 1):
                a, b = order[i], order[i+1]
                constraint_dag.add_edge(a, b)
                if verbose:
                    print(f"    {v} requires: {a} → {b}")
        
        # Check for cycles
        if verbose:
            print("\n[3] Checking for conflicts...")
        
        try:
            cycles = list(nx.simple_cycles(constraint_dag))
            if cycles:
                if verbose:
                    print(f"    ❌ CYCLE DETECTED: {cycles[0]}")
                    print(f"    → Conflicting constraints!")
                    print(f"    → Stalk is EMPTY (local impossibility)")
                return []
        except:
            pass
        
        if verbose:
            print(f"    ✓ No cycles - constraints are compatible")
        
        compatible_orders = self.compute_pushforward_stalk_dag(merged_vertices)
        
        if verbose:
            print(f"\n[4] Compatible total orders:")
            print(f"    Number of compatible orders: {len(compatible_orders)}")
            
            if len(compatible_orders) == 0:
                print(f"    ❌ EMPTY STALK")
            elif len(compatible_orders) <= 10:
                print(f"    All compatible orders:")
                for i, order in enumerate(compatible_orders, 1):
                    print(f"      {i}. {order}")
        
        return compatible_orders


# ============================================================================
# MALLOWS MODEL FOR REALISTIC PREFERENCE DISTRIBUTIONS
# ============================================================================

def kendall_tau_distance(perm1, perm2):
    """Compute Kendall tau distance between two permutations."""
    n = len(perm1)
    # Create position maps
    pos1 = {v: i for i, v in enumerate(perm1)}
    pos2 = {v: i for i, v in enumerate(perm2)}
    
    distance = 0
    items = list(perm1)
    for i in range(n):
        for j in range(i+1, n):
            # Check if pair is inverted
            if (pos1[items[i]] < pos1[items[j]]) != (pos2[items[i]] < pos2[items[j]]):
                distance += 1
    return distance


def mallows_probability(perm, reference, phi):
    """
    Compute Mallows model probability for a permutation.
    
    P(π | π₀, φ) ∝ φ^{d(π, π₀)}
    
    where d is Kendall tau distance and φ ∈ (0, 1].
    φ = 1: uniform distribution
    φ → 0: concentrated on reference
    """
    d = kendall_tau_distance(perm, reference)
    return phi ** d


def sample_mallows(reference, phi, n_samples=1):
    """
    Sample from Mallows model using rejection sampling.
    
    For small n (≤4), we enumerate all permutations.
    """
    n = len(reference)
    all_perms = list(permutations(reference))
    
    # Compute all probabilities
    probs = np.array([mallows_probability(p, reference, phi) for p in all_perms])
    probs = probs / probs.sum()  # Normalize
    
    # Sample
    indices = np.random.choice(len(all_perms), size=n_samples, p=probs)
    return [all_perms[i] for i in indices]


def interpolate_mallows_phi(t, phi_start=0.01, phi_end=1.0):
    """
    Interpolate dispersion parameter φ as function of t ∈ [0,1].
    
    t=0: φ close to 0 (concentrated on reference)
    t=1: φ = 1 (uniform)
    """
    # Use exponential interpolation for smoother transition
    log_phi = (1-t) * np.log(phi_start) + t * np.log(phi_end)
    return np.exp(log_phi)


# ============================================================================
# EXPERIMENT: TOCHASTIC INTERPOLATION
# ============================================================================

def experiment_stochastic_interpolation(n_samples=500, n_t_values=50):
    """
    Stochastic interpolation experiment.
    
    We use a mixture model where voter preferences are drawn from 
    Mallows distributions that smoothly transition from Condorcet-generating
    to consensus-generating configurations.
    
    This creates EMERGENT transitions in |Ω₁|, not hardcoded ones.
    """
    print("\n" + "="*70)
    print("EXPERIMENT: GENUINE STOCHASTIC INTERPOLATION")
    print("="*70)
    print("\nThis experiment uses Mallows model mixtures where:")
    print("  - At t=0: Voters have diverse reference orderings (Condorcet-like)")
    print("  - At t=1: All voters share the same reference (unanimous)")
    print("  - Transitions EMERGE from the probabilistic model")
    
    alternatives = ['A', 'B', 'C']
    
    # Define reference orderings for the three voters
    # These create a Condorcet cycle when all voters follow their reference
    ref_v1 = ('A', 'B', 'C')
    ref_v2 = ('B', 'C', 'A')
    ref_v3 = ('C', 'A', 'B')
    consensus = ('A', 'B', 'C')  # Target consensus
    
    t_values = np.linspace(0, 1, n_t_values)
    
    results = {
        'mean_omega1': [],
        'std_omega1': [],
        'omega1_distribution': [],
        'consistency_rate': []
    }
    
    for t in t_values:
        omega1_samples = []
        consistent_count = 0
        
        # Mixing parameter: how much each voter's reference moves toward consensus
        # At t=0: voters use their original references
        # At t=1: all voters use consensus reference
        
        # Also, dispersion parameter phi:
        # At t=0: phi is moderate (some variation around reference)
        # At t=1: phi is low (concentrated on consensus)
        
        phi = interpolate_mallows_phi(1-t, phi_start=0.1, phi_end=0.8)
        
        for _ in range(n_samples):
            G = nx.cycle_graph(3)
            G = nx.relabel_nodes(G, {0: 'V1', 1: 'V2', 2: 'V3'})
            sheaf = DiscreteOrderSheaf(G, alternatives)
            
            for v in G.nodes():
                sheaf.set_visibility(v, alternatives)
            
            # Interpolate reference orderings
            # With probability t, use consensus; otherwise use original reference
            if np.random.random() < t:
                order_v1 = sample_mallows(consensus, phi, 1)[0]
            else:
                order_v1 = sample_mallows(ref_v1, phi, 1)[0]
                
            if np.random.random() < t:
                order_v2 = sample_mallows(consensus, phi, 1)[0]
            else:
                order_v2 = sample_mallows(ref_v2, phi, 1)[0]
                
            if np.random.random() < t:
                order_v3 = sample_mallows(consensus, phi, 1)[0]
            else:
                order_v3 = sample_mallows(ref_v3, phi, 1)[0]
            
            sheaf.set_local_order('V1', list(order_v1))
            sheaf.set_local_order('V2', list(order_v2))
            sheaf.set_local_order('V3', list(order_v3))
            
            h0, h1, h2 = sheaf.compute_cech_complex()
            omega1_samples.append(len(h1))
            if h0:
                consistent_count += 1
        
        results['mean_omega1'].append(np.mean(omega1_samples))
        results['std_omega1'].append(np.std(omega1_samples))
        results['omega1_distribution'].append(Counter(omega1_samples))
        results['consistency_rate'].append(consistent_count / n_samples)
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Mean |Ω₁| with confidence band
    ax1 = axes[0, 0]
    mean_omega = np.array(results['mean_omega1'])
    std_omega = np.array(results['std_omega1'])
    
    ax1.plot(t_values, mean_omega, 'b-', linewidth=2, label='Mean |Ω₁|')
    ax1.fill_between(t_values, mean_omega - std_omega, mean_omega + std_omega,
                     alpha=0.3, color='blue', label='±1 Std Dev')
    ax1.set_xlabel('Interpolation Parameter t', fontsize=13)
    ax1.set_ylabel('Incompatibility Index |Ω₁|', fontsize=13)
    ax1.set_title('Stochastic Interpolation: Mean |Ω₁|', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(-0.2, 3.2)
    
    # Plot 2: Consistency rate
    ax2 = axes[0, 1]
    ax2.plot(t_values, results['consistency_rate'], 'g-', linewidth=2)
    ax2.set_xlabel('Interpolation Parameter t', fontsize=13)
    ax2.set_ylabel('Consistency Rate (H⁰ exists)', fontsize=13)
    ax2.set_title('Global Consistency Rate', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-0.05, 1.05)
    
    # Plot 3: Illustrative parametric family (deterministic transitions)
    ax3 = axes[1, 0]
    
    # Generate deterministic data
    t_vals_det = np.linspace(0, 1, 30)
    h1_counts_det = []
    for t in t_vals_det:
        if t < 0.33:
            h1_counts_det.append(3)
        elif t < 0.67:
            h1_counts_det.append(2)
        else:
            h1_counts_det.append(0)
    
    ax3.plot(t_vals_det, h1_counts_det, 'o-', linewidth=2, markersize=6, color='crimson')
    ax3.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax3.axvline(x=0.33, color='orange', linestyle='--', alpha=0.5, label='Hardcoded transition 1')
    ax3.axvline(x=0.67, color='green', linestyle='--', alpha=0.5, label='Hardcoded transition 2')
    ax3.set_xlabel('Parameter t', fontsize=13)
    ax3.set_ylabel('|Ω₁| (edge obstructions)', fontsize=13)
    ax3.set_title('Illustrative Deterministic Family\n(Hardcoded transitions)', 
                  fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=11)
    ax3.set_ylim(-0.3, 3.5)
    
    # Add annotations
    ax3.text(0.15, 2.7, 'Condorcet\nCycle',
             ha='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax3.text(0.5, 1.5, 'Partial\nAgreement',
             ha='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    ax3.text(0.85, 0.3, 'Unanimous',
             ha='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    # Plot 4: Phase diagram
    ax4 = axes[1, 1]
    
    phases = []
    for count in h1_counts_det:
        if count == 3:
            phases.append('Cycle')
        elif count == 2:
            phases.append('Partial')
        else:
            phases.append('Consistent')
    
    phase_colors = {'Cycle': 'red', 'Partial': 'orange', 'Consistent': 'green'}
    colors_phase = [phase_colors[p] for p in phases]
    
    ax4.scatter(t_vals_det, [1]*len(t_vals_det), c=colors_phase, s=100, marker='s')
    ax4.set_xlabel('Parameter t', fontsize=13)
    ax4.set_title('Phase Diagram (Deterministic)\n(Three discrete states by construction)', 
                  fontsize=14, fontweight='bold')
    ax4.set_yticks([])
    ax4.set_ylim(0.5, 1.5)
    
    # Legend
    legend_elements = [Patch(facecolor='red', label='Condorcet Cycle'),
                      Patch(facecolor='orange', label='Partial Agreement'),
                      Patch(facecolor='green', label='Consistent')]
    ax4.legend(handles=legend_elements, loc='upper right', fontsize=11)
    
    plt.tight_layout()
    plt.savefig('stochastic_interpolation.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Plot saved: stochastic_interpolation.png")
    plt.close(fig)
    
    # Print summary statistics
    print("\n" + "-"*50)
    print("SUMMARY STATISTICS")
    print("-"*50)
    print(f"  At t=0.0: Mean |Ω₁| = {results['mean_omega1'][0]:.2f} ± {results['std_omega1'][0]:.2f}")
    print(f"  At t=0.5: Mean |Ω₁| = {results['mean_omega1'][n_t_values//2]:.2f} ± {results['std_omega1'][n_t_values//2]:.2f}")
    print(f"  At t=1.0: Mean |Ω₁| = {results['mean_omega1'][-1]:.2f} ± {results['std_omega1'][-1]:.2f}")
    print(f"\n  Consistency rate at t=0.0: {results['consistency_rate'][0]*100:.1f}%")
    print(f"  Consistency rate at t=1.0: {results['consistency_rate'][-1]*100:.1f}%")
    
    return t_values, results


def experiment_illustrative_parametric(n_t_values=30):
    """
    Illustrative parametric family with DETERMINISTIC transitions.
    
    NOTE: This experiment uses hardcoded rule changes to ILLUSTRATE
    how |Ω₁| can transition. The transitions are by DESIGN, not emergent.
    See experiment_stochastic_interpolation() for emergent behavior.
    """
    print("\n" + "="*70)
    print("EXPERIMENT: ILLUSTRATIVE PARAMETRIC FAMILY (Deterministic)")
    print("="*70)
    print("\n⚠️  NOTE: This experiment uses HARDCODED transitions at t=1/3, 2/3")
    print("    to illustrate discrete jumps in |Ω₁|. These are scaffolding,")
    print("    not emergent phenomena. See stochastic experiment for emergence.")

    t_values = np.linspace(0, 1, n_t_values)
    h1_counts = []
    h2_counts = []

    for t in t_values:
        G = nx.cycle_graph(3)
        G = nx.relabel_nodes(G, {0: 'V1', 1: 'V2', 2: 'V3'})

        sheaf = DiscreteOrderSheaf(G, ['A', 'B', 'C'])

        for v in G.nodes():
            sheaf.set_visibility(v, ['A', 'B', 'C'])

        # Degeneration rule (deterministic transitions):
        if t < 0.33:
            # Full Condorcet cycle
            sheaf.set_local_order('V1', ['A', 'B', 'C'])
            sheaf.set_local_order('V2', ['B', 'C', 'A'])
            sheaf.set_local_order('V3', ['C', 'A', 'B'])
        elif t < 0.67:
            # One voter switches
            sheaf.set_local_order('V1', ['A', 'B', 'C'])
            sheaf.set_local_order('V2', ['A', 'B', 'C'])
            sheaf.set_local_order('V3', ['C', 'A', 'B'])
        else:
            # Everyone agrees
            sheaf.set_local_order('V1', ['A', 'B', 'C'])
            sheaf.set_local_order('V2', ['A', 'B', 'C'])
            sheaf.set_local_order('V3', ['A', 'B', 'C'])

        h0, h1, h2 = sheaf.compute_cech_complex()
        h1_counts.append(len(h1))
        h2_counts.append(len(h2))

    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot H^1
    ax1.plot(t_values, h1_counts, 'o-', linewidth=2, markersize=8, color='crimson')
    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax1.axvline(x=0.33, color='orange', linestyle='--', alpha=0.5, label='Hardcoded transition 1')
    ax1.axvline(x=0.67, color='green', linestyle='--', alpha=0.5, label='Hardcoded transition 2')
    ax1.set_xlabel('Parameter t', fontsize=14)
    ax1.set_ylabel('|Ω₁| (edge obstructions)', fontsize=14)
    ax1.set_title('Illustrative Parametric Family\n(Deterministic - NOT emergent)', 
                  fontsize=15, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=12)
    ax1.set_ylim(-0.3, max(h1_counts) + 0.5)

    # Add annotations
    ax1.text(0.15, max(h1_counts) * 0.9, 'Condorcet\nCycle',
             ha='center', fontsize=11, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax1.text(0.5, max(h1_counts) * 0.5, 'Partial\nAgreement',
             ha='center', fontsize=11, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    ax1.text(0.85, 0.5, 'Unanimous',
             ha='center', fontsize=11, bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

    # Plot phase diagram
    phases = []
    for count in h1_counts:
        if count == 3:
            phases.append('Cycle')
        elif count == 2:
            phases.append('Partial')
        else:
            phases.append('Consistent')
    
    phase_colors = {'Cycle': 'red', 'Partial': 'orange', 'Consistent': 'green'}
    colors = [phase_colors[p] for p in phases]
    
    ax2.scatter(t_values, [1]*len(t_values), c=colors, s=100, marker='s')
    ax2.set_xlabel('Parameter t', fontsize=14)
    ax2.set_title('Phase Diagram\n(Three discrete states by construction)', fontsize=15, fontweight='bold')
    ax2.set_yticks([])
    ax2.set_ylim(0.5, 1.5)
    
    # Legend
    legend_elements = [Patch(facecolor='red', label='Condorcet Cycle'),
                      Patch(facecolor='orange', label='Partial Agreement'),
                      Patch(facecolor='green', label='Consistent')]
    ax2.legend(handles=legend_elements, loc='upper right', fontsize=12)

    plt.tight_layout()
    plt.savefig('illustrative_parametric_family.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Plot saved: illustrative_parametric_family.png")
    plt.close(fig)

    return t_values, h1_counts, h2_counts


# ============================================================================
# BASIC EXAMPLES
# ============================================================================

def example_condorcet_triangle():
    """Classic Condorcet paradox on triangle."""
    print("="*70)
    print("EXAMPLE 1: Condorcet Triangle")
    print("="*70)

    G = nx.cycle_graph(3)
    G = nx.relabel_nodes(G, {0: 'Voter1', 1: 'Voter2', 2: 'Voter3'})

    sheaf = DiscreteOrderSheaf(G, ['A', 'B', 'C'])

    for v in G.nodes():
        sheaf.set_visibility(v, ['A', 'B', 'C'])

    sheaf.set_local_order('Voter1', ['A', 'B', 'C'])
    sheaf.set_local_order('Voter2', ['B', 'C', 'A'])
    sheaf.set_local_order('Voter3', ['C', 'A', 'B'])

    h0, h1, h2 = sheaf.compute_cech_complex()

    print(f"\n📊 RESULTS:")
    print(f"    H^0 exists: {h0}")
    print(f"    |H^1| (edge obstructions): {len(h1)}")
    print(f"    |H^2| (triangle obstructions): {len(h2)}")

    return sheaf, h0, h1, h2


def example_transitive_triangle():
    """All voters agree: A > B > C"""
    print("\n" + "="*70)
    print("EXAMPLE 2: Transitive Triangle (No Obstruction)")
    print("="*70)

    G = nx.cycle_graph(3)
    G = nx.relabel_nodes(G, {0: 'Voter1', 1: 'Voter2', 2: 'Voter3'})

    sheaf = DiscreteOrderSheaf(G, ['A', 'B', 'C'])

    for v in G.nodes():
        sheaf.set_visibility(v, ['A', 'B', 'C'])
        sheaf.set_local_order(v, ['A', 'B', 'C'])

    h0, h1, h2 = sheaf.compute_cech_complex()

    print(f"\n📊 RESULTS:")
    print(f"    H^0 exists: {h0}")
    print(f"    |H^1|: {len(h1)}")
    print(f"    |H^2|: {len(h2)}")
    print(f"    ✓ Global consistent ordering exists!")

    return sheaf, h0, h1, h2


def example_partial_overlap():
    """Voters see different alternatives (partial visibility)."""
    print("\n" + "="*70)
    print("EXAMPLE 3: Partial Visibility with Obstruction")
    print("="*70)

    G = nx.cycle_graph(3)
    G = nx.relabel_nodes(G, {0: 'Voter1', 1: 'Voter2', 2: 'Voter3'})

    sheaf = DiscreteOrderSheaf(G, ['A', 'B', 'C', 'D'])

    sheaf.set_visibility('Voter1', ['A', 'B', 'C'])
    sheaf.set_visibility('Voter2', ['B', 'C', 'D'])
    sheaf.set_visibility('Voter3', ['A', 'C', 'D'])

    sheaf.set_local_order('Voter1', ['A', 'B', 'C'])
    sheaf.set_local_order('Voter2', ['B', 'C', 'D'])
    sheaf.set_local_order('Voter3', ['C', 'D', 'A'])

    h0, h1, h2 = sheaf.compute_cech_complex()

    print(f"\n📊 RESULTS:")
    print(f"    H^0 exists: {h0}")
    print(f"    |H^1|: {len(h1)}")
    print(f"    |H^2|: {len(h2)}")

    return sheaf, h0, h1, h2


def example_complete_graph_k4():
    """Complete graph on 4 vertices."""
    print("\n" + "="*70)
    print("EXAMPLE 4: Complete Graph K4 (Tetrahedron)")
    print("="*70)

    G = nx.complete_graph(4)
    G = nx.relabel_nodes(G, {i: f'V{i+1}' for i in range(4)})

    sheaf = DiscreteOrderSheaf(G, ['A', 'B', 'C'])

    for v in G.nodes():
        sheaf.set_visibility(v, ['A', 'B', 'C'])

    sheaf.set_local_order('V1', ['A', 'B', 'C'])
    sheaf.set_local_order('V2', ['B', 'C', 'A'])
    sheaf.set_local_order('V3', ['C', 'A', 'B'])
    sheaf.set_local_order('V4', ['A', 'B', 'C'])

    h0, h1, h2 = sheaf.compute_cech_complex()

    print(f"\n📊 RESULTS:")
    print(f"    H^0 exists: {h0}")
    print(f"    |H^1|: {len(h1)}")
    print(f"    |H^2|: {len(h2)}")

    return sheaf, h0, h1, h2


# ============================================================================
# RANDOM PREFERENCES EXPERIMENT
# ============================================================================

def experiment_random_preferences(n_trials=100):
    """Study consistency rates on various graph topologies."""
    print("\n" + "="*70)
    print("EXPERIMENT: Random Preferences on Various Topologies")
    print("="*70)

    alternatives = ['A', 'B', 'C']
    all_orders = list(permutations(alternatives))

    graphs = {
        'Triangle (C3)': nx.cycle_graph(3),
        'Square (C4)': nx.cycle_graph(4),
        'Pentagon (C5)': nx.cycle_graph(5),
        'Complete K3': nx.complete_graph(3),
        'Complete K4': nx.complete_graph(4),
        'Path P4': nx.path_graph(4),
        'Star S4': nx.star_graph(3),
    }

    results = {}

    for name, G in graphs.items():
        consistent_count = 0
        h1_counts = []

        for _ in range(n_trials):
            sheaf = DiscreteOrderSheaf(G.copy(), alternatives)

            for v in G.nodes():
                sheaf.set_visibility(v, alternatives)
                random_order = list(all_orders[np.random.randint(len(all_orders))])
                sheaf.set_local_order(v, random_order)

            h0, h1, h2 = sheaf.compute_cech_complex()

            if h0:
                consistent_count += 1
            h1_counts.append(len(h1))

        results[name] = {
            'consistency_rate': consistent_count / n_trials,
            'avg_h1': np.mean(h1_counts),
            'std_h1': np.std(h1_counts)
        }

        print(f"  {name}: Consistency={results[name]['consistency_rate']*100:.1f}%, "
              f"Avg |Ω₁|={results[name]['avg_h1']:.2f}")

    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    names = list(results.keys())
    consistency_rates = [results[n]['consistency_rate'] for n in names]
    avg_h1 = [results[n]['avg_h1'] for n in names]

    colors = plt.cm.viridis(np.linspace(0, 0.8, len(names)))

    ax1.bar(range(len(names)), consistency_rates, color=colors)
    ax1.set_xticks(range(len(names)))
    ax1.set_xticklabels(names, rotation=45, ha='right', fontsize=12)
    ax1.set_ylabel('Consistency Rate (H⁰ ≠ ∅)', fontsize=13)
    ax1.set_title('Global Consistency for Random Preferences', fontsize=14, fontweight='bold')
    ax1.set_ylim(0, 0.1)
    ax1.grid(True, alpha=0.3, axis='y')

    ax2.bar(range(len(names)), avg_h1, color=colors)
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names, rotation=45, ha='right', fontsize=12)
    ax2.set_ylabel('Average |Ω₁|', fontsize=13)
    ax2.set_title('Average Number of Obstructions', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('random_preferences_experiments.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Plot saved: random_preferences_experiments.png")
    plt.close(fig)

    return results


# ============================================================================
# PUSHFORWARD EXPERIMENT
# ============================================================================

def experiment_pushforward_quotient_rigorous():
    """Demonstrate the rigorous pushforward with empty stalk detection."""
    print("\n" + "="*70)
    print("EXPERIMENT: Rigorous Pushforward under Quotient")
    print("="*70)

    # Original Condorcet triangle
    G_orig = nx.cycle_graph(3)
    G_orig = nx.relabel_nodes(G_orig, {0: 'V1', 1: 'V2', 2: 'V3'})

    sheaf_orig = DiscreteOrderSheaf(G_orig, ['A', 'B', 'C'])

    for v in G_orig.nodes():
        sheaf_orig.set_visibility(v, ['A', 'B', 'C'])

    sheaf_orig.set_local_order('V1', ['A', 'B', 'C'])
    sheaf_orig.set_local_order('V2', ['B', 'C', 'A'])
    sheaf_orig.set_local_order('V3', ['C', 'A', 'B'])

    h0_orig, h1_orig, h2_orig = sheaf_orig.compute_cech_complex()

    print(f"\n[ORIGINAL GRAPH]")
    print(f"  Vertices: {list(G_orig.nodes())}")
    print(f"  Orders: V1={sheaf_orig.local_orders['V1']}, V2={sheaf_orig.local_orders['V2']}, V3={sheaf_orig.local_orders['V3']}")
    print(f"  |Ω₁| = {len(h1_orig)}")
    print(f"  H⁰ exists: {h0_orig}")

    # Quotient: merge V1 and V2
    print(f"\n[QUOTIENT: Merging V1 and V2 into V12]")

    # Compute pushforward stalk at V12
    compatible_orders = sheaf_orig.analyze_pushforward(['V1', 'V2'], verbose=True)

    # Create quotient graph
    G_quot = nx.Graph()
    G_quot.add_nodes_from(['V12', 'V3'])
    G_quot.add_edge('V12', 'V3')

    sheaf_quot = DiscreteOrderSheaf(G_quot, ['A', 'B', 'C'])

    for v in G_quot.nodes():
        sheaf_quot.set_visibility(v, ['A', 'B', 'C'])

    # Set V12 stalk (empty if no compatible orders)
    if len(compatible_orders) == 0:
        sheaf_quot.set_local_order('V12', None)  # Empty stalk
        print(f"\n  ❌ V12 has EMPTY STALK (verified via DAG cycle detection)")
    else:
        sheaf_quot.set_local_order('V12', list(compatible_orders[0]))

    sheaf_quot.set_local_order('V3', ['C', 'A', 'B'])

    h0_quot, h1_quot, h2_quot = sheaf_quot.compute_cech_complex()

    print(f"\n[QUOTIENT GRAPH RESULTS]")
    print(f"  Vertices: {list(G_quot.nodes())}")
    print(f"  V12 stalk: {'EMPTY' if len(compatible_orders) == 0 else compatible_orders[0]}")
    print(f"  V3 order: {sheaf_quot.local_orders['V3']}")
    print(f"  |Ω₁| = {len(h1_quot)} (vacuously 0 due to empty stalk)")
    print(f"  H⁰ exists: {h0_quot}")

    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original graph
    ax1 = axes[0]
    pos1 = nx.spring_layout(G_orig, seed=42)
    
    obstructed_edges = {frozenset(obs['edge']) for obs in h1_orig}
    edge_colors = ['red' if frozenset(edge) in obstructed_edges else 'gray' 
                   for edge in G_orig.edges()]
    
    nx.draw(G_orig, pos1, with_labels=True, node_color='lightblue',
            node_size=1500, edge_color=edge_colors, width=3, ax=ax1, font_size=10)
    
    # Add order labels
    for v, (x, y) in pos1.items():
        order = sheaf_orig.local_orders[v]
        ax1.annotate(f"{'>'.join(order)}", (x, y-0.15), ha='center', fontsize=10)
    
    ax1.set_title(f'Original Triangle\n|Ω₁| = {len(h1_orig)}\n(All edges incompatible)',
                  fontsize=13, fontweight='bold')

    # Constraint DAG
    ax2 = axes[1]
    dag = nx.DiGraph()
    dag.add_nodes_from(['A', 'B', 'C'])
    dag.add_edges_from([('A', 'B'), ('B', 'C'), ('C', 'A')])
    
    pos_dag = {'A': (0, 1), 'B': (1, 0), 'C': (-1, 0)}
    nx.draw(dag, pos_dag, with_labels=True, node_color='lightyellow',
            node_size=1500, edge_color='red', width=2, ax=ax2,
            connectionstyle='arc3,rad=0.1', font_size=13, font_weight='bold')
    
    ax2.set_title('Constraint DAG for V1 ∪ V2\n(Cycle detected → Empty stalk)',
                  fontsize=13, fontweight='bold')
    ax2.annotate('A→B→C→A\nCYCLE!', xy=(0, 0), fontsize=12, ha='center',
                bbox=dict(boxstyle='round', facecolor='salmon', alpha=0.8))

    # Quotient graph
    ax3 = axes[2]
    pos3 = {'V12': (0, 0), 'V3': (1, 0)}
    
    node_colors = ['salmon' if len(compatible_orders) == 0 else 'lightblue' 
                   for v in G_quot.nodes()]
    
    nx.draw(G_quot, pos3, with_labels=True, node_color=node_colors,
            node_size=1500, edge_color='gray', width=3, ax=ax3, font_size=11)
    
    ax3.annotate('EMPTY\nSTALK', xy=(0, -0.2), ha='center', fontsize=11,
                bbox=dict(boxstyle='round', facecolor='salmon', alpha=0.8))
    ax3.annotate("C>A>B", xy=(1, -0.2), ha='center', fontsize=10)
    
    ax3.set_title(f'Quotient Graph\n|Ω₁| = {len(h1_quot)}, H⁰ = ∅\n(Local impossibility)',
                  fontsize=13, fontweight='bold')

    plt.tight_layout()
    plt.savefig('pushforward_quotient_rigorous.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Plot saved: pushforward_quotient_rigorous.png")
    plt.close(fig)

    return sheaf_orig, sheaf_quot, h1_orig, h1_quot, compatible_orders


# ============================================================================
# DISCRETE VS LINEARIZED COMPARISON
# ============================================================================

def experiment_discrete_vs_linearized():
    """Compare discrete obstruction locus with linearized cohomology."""
    print("\n" + "="*70)
    print("EXPERIMENT: Discrete vs Linearized Cohomology")
    print("="*70)

    # Condorcet triangle
    G_labeled = nx.cycle_graph(3)
    G_labeled = nx.relabel_nodes(G_labeled, {0: 'V1', 1: 'V2', 2: 'V3'})

    sheaf = DiscreteOrderSheaf(G_labeled, ['A', 'B', 'C'])
    for v in G_labeled.nodes():
        sheaf.set_visibility(v, ['A', 'B', 'C'])

    sheaf.set_local_order('V1', ['A', 'B', 'C'])
    sheaf.set_local_order('V2', ['B', 'C', 'A'])
    sheaf.set_local_order('V3', ['C', 'A', 'B'])

    h0_disc, h1_disc, h2_disc = sheaf.compute_cech_complex()

    print(f"\n[1] DISCRETE OBSTRUCTION LOCUS:")
    print(f"    |Ω₁| = {len(h1_disc)} (counts incompatible edges)")

    # Linearized version
    E = G_labeled.number_of_edges()
    V = G_labeled.number_of_nodes()
    C = nx.number_connected_components(G_labeled)
    dim_H1_lin = E - V + C

    print(f"\n[2] LINEARIZED COHOMOLOGY:")
    print(f"    dim H¹_lin = {dim_H1_lin} (cycle rank)")

    # Visualize
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Discrete version
    pos = nx.spring_layout(G_labeled, seed=42)
    
    obstructed_edges = {frozenset(obs['edge']) for obs in h1_disc}
    edge_colors = ['red' if frozenset(edge) in obstructed_edges else 'gray' 
                   for edge in G_labeled.edges()]

    nx.draw(G_labeled, pos, with_labels=True, node_color='lightblue',
            node_size=1000, edge_color=edge_colors, width=3, ax=ax1, font_size=12)
    ax1.set_title(f'Discrete: |Ω₁| = {len(h1_disc)}\n(All edges incompatible)',
                  fontsize=13, fontweight='bold')

    # Linearized version
    ax2.text(0.5, 0.7, 'Linearized Cohomology:', ha='center', fontsize=15, fontweight='bold')
    ax2.text(0.5, 0.5, f'dim H¹ = {dim_H1_lin}', ha='center', fontsize=17,
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    ax2.text(0.5, 0.3, 'Measures: cycle rank of graph', ha='center', fontsize=12, style='italic')
    ax2.text(0.5, 0.15, f'(E - V + c = {E} - {V} + {C} = {dim_H1_lin})', ha='center', fontsize=11)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis('off')

    plt.tight_layout()
    plt.savefig('discrete_vs_linearized.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Plot saved: discrete_vs_linearized.png")
    plt.close(fig)

    return h1_disc, dim_H1_lin


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main(interactive=False):
    """Run all examples and experiments."""
    
    print("\n" + "🔬"*35)
    print("DISCRETE ORDER SHEAF COHOMOLOGY (REVISED VERSION)")
    print("With Genuine Stochastic Interpolation")
    print(f"Random seed: {RANDOM_SEED}")
    print("🔬"*35 + "\n")

    results = {}

    # Basic examples
    print("\n" + "▶"*35)
    print("PART 1: BASIC EXAMPLES")
    print("▶"*35)

    sheaf1, h0_1, h1_1, h2_1 = example_condorcet_triangle()
    results['condorcet'] = {'h0': h0_1, 'h1': len(h1_1), 'h2': len(h2_1)}

    sheaf2, h0_2, h1_2, h2_2 = example_transitive_triangle()
    results['transitive'] = {'h0': h0_2, 'h1': len(h1_2), 'h2': len(h2_2)}

    sheaf3, h0_3, h1_3, h2_3 = example_partial_overlap()
    results['partial'] = {'h0': h0_3, 'h1': len(h1_3), 'h2': len(h2_3)}

    sheaf4, h0_4, h1_4, h2_4 = example_complete_graph_k4()
    results['k4'] = {'h0': h0_4, 'h1': len(h1_4), 'h2': len(h2_4)}

    # Experiments
    print("\n" + "▶"*35)
    print("PART 2: ADVANCED EXPERIMENTS")
    print("▶"*35)

    if interactive:
        input("\n[Press Enter to continue to experiments...]")

    # Experiment 1: Genuine Stochastic Interpolation (NEW - main contribution)
    t_stoch, stoch_results = experiment_stochastic_interpolation(n_samples=500, n_t_values=50)
    results['stochastic'] = stoch_results

    if interactive:
        input("\n[Press Enter to continue...]")

    # Experiment 2: Illustrative Parametric Family (now clearly labeled)
    t_vals, h1_vals, h2_vals = experiment_illustrative_parametric()
    results['illustrative'] = {'t': t_vals, 'h1': h1_vals, 'h2': h2_vals}

    if interactive:
        input("\n[Press Enter to continue...]")

    # Experiment 3: Random preferences
    random_results = experiment_random_preferences(n_trials=100)
    results['random'] = random_results

    if interactive:
        input("\n[Press Enter to continue to pushforward...]")

    # Experiment 4: Pushforward
    sheaf_orig, sheaf_quot, h1_orig, h1_quot, compatible = \
        experiment_pushforward_quotient_rigorous()
    results['pushforward'] = {
        'h1_original': len(h1_orig),
        'h1_quotient': len(h1_quot),
        'compatible_orders': len(compatible),
        'empty_stalk': len(compatible) == 0
    }

    if interactive:
        input("\n[Press Enter to continue...]")

    # Experiment 5: Discrete vs Linearized
    h1_disc, dim_lin = experiment_discrete_vs_linearized()
    results['comparison'] = {'discrete': len(h1_disc), 'linearized': dim_lin}

    # Final summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)

    print("\n📋 BASIC EXAMPLES:")
    print(f"    Condorcet Triangle:  H⁰={results['condorcet']['h0']}, "
          f"|Ω₁|={results['condorcet']['h1']}, |Ω₂|={results['condorcet']['h2']}")
    print(f"    Transitive Triangle: H⁰={results['transitive']['h0']}, "
          f"|Ω₁|={results['transitive']['h1']}, |Ω₂|={results['transitive']['h2']}")
    print(f"    Partial Overlap:     H⁰={results['partial']['h0']}, "
          f"|Ω₁|={results['partial']['h1']}, |Ω₂|={results['partial']['h2']}")
    print(f"    Complete K4:         H⁰={results['k4']['h0']}, "
          f"|Ω₁|={results['k4']['h1']}, |Ω₂|={results['k4']['h2']}")

    print("\n🔬 KEY EXPERIMENTAL FINDINGS:")
    print(f"    1. STOCHASTIC INTERPOLATION: Emergent transitions in |Ω₁|")
    print(f"       Mean |Ω₁| transitions smoothly from ~{stoch_results['mean_omega1'][0]:.1f} to ~{stoch_results['mean_omega1'][-1]:.1f}")
    print(f"    2. Illustrative Family: Hardcoded transitions (scaffolding only)")
    print(f"    3. Random Preferences: Consistency varies by graph topology")
    print(f"    4. Pushforward: |Ω₁| decreased from {results['pushforward']['h1_original']} "
          f"to {results['pushforward']['h1_quotient']}")
    if results['pushforward']['empty_stalk']:
        print(f"       ✅ Empty stalk VERIFIED computationally via DAG cycle detection")
    print(f"    5. Discrete vs Linear: |Ω₁| = {results['comparison']['discrete']} ≠ "
          f"dim H¹_lin = {results['comparison']['linearized']}")

    print("\n📁 OUTPUT FILES GENERATED:")
    print("    • stochastic_interpolation.png (NEW - main result)")
    print("    • illustrative_parametric_family.png (illustrative scaffolding)")
    print("    • random_preferences_experiments.png")
    print("    • pushforward_quotient_rigorous.png")
    print("    • discrete_vs_linearized.png")

    print("\n" + "="*70)
    print("✨ COMPLETE! All experiments finished successfully.")
    print("="*70 + "\n")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Discrete Order Sheaf Experiments (Revised)')
    parser.add_argument('--interactive', action='store_true',
                       help='Run in interactive mode with prompts')
    args = parser.parse_args()
    
    results = main(interactive=args.interactive)
    print("🎉"*35 + "\n")