"""
Neural FCA — interpretable neural networks on concept lattices.

Pipeline (Kuznetsov et al., 2017):
    raw data -> binarization -> formal context K = (G, M, I)
             -> monotone (disjunctive) concept lattice
             -> greedy top-N concept selection
             -> concept-structured sparse network
             -> training / evaluation / interpretation

Modules
-------
data               dataset loading, splitting, EDA summaries
scaling            binarization strategies (fixed / percentile / entropy / domain)
context            formal context + monotone lattice construction
concept_selection  concept-quality metrics + greedy top-N selection
network_builder    ConceptNetwork (semantic init, optional concept-gated head)
train_eval         training / evaluation orchestration + experiment sweeps
baselines          standard ML baselines + interpretable-model exports
evaluation         metric computation and comparison tables
viz                publication-quality figures
interpret          concept cards, activation paths, interpretability studies
experiments        one-command reproduction of every experiment in the report
"""

__version__ = "1.0.0"
