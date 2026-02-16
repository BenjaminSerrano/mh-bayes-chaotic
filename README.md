# Bayesian-Chaotic Framework for Metaheuristic Optimization

A framework that enhances metaheuristic algorithms using Bayesian hyperparameter tuning and chaotic maps for population initialization, evaluated on the CEC2017 benchmark suite.

## Algorithms

Six metaheuristic algorithms are included, each with original and modified (Bayesian + chaotic) variants:

| Algorithm | Abbreviation |
|---|---|
| Genetic Algorithm | GA |
| Particle Swarm Optimization | PSO |
| Black Widow Optimization | BWO |
| Slime Mould Algorithm | SMA |
| Earthworm Optimisation Algorithm | EOA |
| Manta Ray Foraging Optimization | MRFO |

## Repository Structure

```
algorithms/
├── original/       # Unmodified metaheuristic implementations
└── modified/       # Enhanced with Bayesian tuning + chaotic maps
benchmark/          # CEC2017 benchmark functions and support files
results/            # Experimental results (xlsx, 30 independent runs per config)
heatmaps/           # Performance heatmaps per algorithm
analysis/           # Statistical analysis scripts and outputs
paper/              # LaTeX manuscript
```

## Key Results (Dim=10, CEC2017)

- **59 wins / 119 ties / 2 losses** across all algorithms and configurations
- Best performers: SMA (73.3% win rate), EOA (76.7% win rate)
- Chebyshev map is the dominant chaotic map
- Framework is strongest on composition and hybrid functions (38W, 0L)

## Statistical Analysis

- Wilcoxon signed-rank tests with rank-biserial effect size
- Friedman test with Nemenyi post-hoc and Critical Difference diagrams

## Requirements

- Python 3.8+
- NumPy, SciPy, pandas, openpyxl
- scikit-posthocs (for statistical analysis)
- Jupyter Notebook (for running algorithm notebooks)
