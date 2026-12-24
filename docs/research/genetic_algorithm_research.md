# Research: Genetic Algorithms in Agricultural Water Allocation Optimisation

## 1. Background and Problem Motivation

Agricultural irrigation accounts for the largest share of freshwater consumption worldwide. When reservoir or daily water supply $W_{\text{avail}}$ is lower than total crop water demand $\sum_{i=1}^{N} R_i$, conventional rule-of-thumb irrigation schemes—such as equal distribution across plots or uniform proportional scaling—treat all crop zones identically regardless of soil moisture deficit or crop stress urgency.

In a hybrid Computational Intelligence irrigation architecture:
1. **Module 3 (Neural Network)** predicts each crop plot's daily water demand (`WaterPrediction`).
2. **Module 4 (Fuzzy Logic)** evaluates soil moisture and area-normalised demand to assign a priority score $p_i \in [0, 100]$, priority level (`Low`, `Medium`, `High`), and recommended volume $R_i$ (`IrrigationDecision`).
3. **Module 5 (Genetic Algorithm)** solves the constrained resource allocation problem across $N$ heterogeneous crop zones to maximise overall priority-weighted crop satisfaction without violating physical supply limits.

## 2. Genetic Algorithm Applications in Irrigation

Genetic Algorithms (GAs) are widely applied in multi-crop irrigation scheduling and deficit water allocation because:
- Real-world irrigation networks have **continuous, bounded decision variables**, **coupled resource-budget constraints**, and **non-linear crop yield-water response curves**.
- Population-based evolutionary search avoids getting trapped in poor heuristics when priorities, land areas (20 m² to 10,000 m²), and crop demands vary dynamically each day.
- PyGAD provides a modular Python framework supporting real-valued chromosomes, elitism, early saturation stopping, and custom constraint-preserving genetic operators.

## 3. Chromosome Representation Comparison

| Encoding | Representation | Pros | Cons | Choice for Module 5 |
|---|---|---|---|---|
| Binary string | Bitstring per zone converted to litres | Classic GA operators | Discretisation error across 20 m²–10,000 m² scales; slow precision | Not selected |
| Normalised shares | Weights $\theta_i \in [0, 1]$ normalised to budget | Automatically sums to $W_{\text{avail}}$ | Can exceed individual caps $R_i$; fails when supply > total demand | Not selected |
| **Real-valued bounded vector** | $x = [x_1, \dots, x_N]$ in litres with $x_i \in [0, R_i]$ | Exact precision at any farm scale; direct physical interpretability | Requires budget constraint handling | **Selected** |

## 4. Constraint-Handling Strategy

Constrained evolutionary optimisation commonly uses either:
1. **Penalty functions** that subtract a cost proportional to constraint violation from fitness, or
2. **Feasibility repair + convex-preserving operators** that project offspring back onto the feasible polytope $\{x \in \mathbb{R}^N : 0 \le x_i \le R_i, \sum_{i=1}^N x_i \le W_{\text{avail}}\}$.

Module 5 combines **both**:
- **Exact mathematical penalty** inside `evaluate_chromosome_metrics()` ensures any infeasible candidate scores strictly below 0 while every feasible candidate scores in $[0, 1]$.
- **Whole arithmetic crossover** ($\alpha p_1 + (1 - \alpha) p_2$ with $\alpha \in [0, 1]$) preserves convexity of the feasible region.
- **Feasibility repair** (`repair_chromosome()`) clips genes to $[0, R_i]$, scales down budget overflows, and guards against IEEE-754 floating-point overshoot so downstream `EnvironmentalSimulator.consume_water()` calls never fail.

## 5. Fitness Function Design Principles

Agricultural deficit-irrigation literature models crop stress using **concave yield-water response** (equivalently, **convex quadratic deficit loss**):
- A linear objective $\sum w_i (x_i / R_i)$ produces extreme "all-or-nothing" greedy allocations that starve medium-priority crops completely whenever water is slightly scarce.
- A **volume-and-priority-weighted squared relative deficit** objective:
  $$\sum_{i: R_i > 0} w_i R_i \left(1 - \frac{x_i}{R_i}\right)^2$$
  achieves two essential properties:
  1. **Smooth diminishing marginal returns**: strongly protects dry, high-priority crops while still avoiding unnecessary total starvation of moderate-priority crops.
  2. **Scale invariance across farm sizes**: weighting each zone's squared relative deficit by $R_i$ ensures that two plots with equal priority receive the same percentage satisfaction regardless of whether one plot is 10 m² and another is 2,500 m².

## 6. References

- Goldberg, D. E. (1989). *Genetic Algorithms in Search, Optimization, and Machine Learning*. Addison-Wesley.
- Wardlaw, R., & Bhaktikul, K. (2004). Application of genetic algorithms for irrigation water scheduling. *Irrigation and Drainage*, 53(4), 397–414.
- Gad, A. F. (2023). PyGAD: An intuitive genetic algorithm Python library. *Multimedia Tools and Applications*, 83, 58029–58042.
- FAO (2012). *Crop Yield Response to Water* (FAO Irrigation and Drainage Paper 66).
