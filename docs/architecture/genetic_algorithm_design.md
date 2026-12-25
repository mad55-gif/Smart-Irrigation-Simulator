# Module 5: Genetic Algorithm Water Allocation Design

## 1. Purpose

Module 5 optimises daily irrigation water allocation across multiple crop zones using a real-valued Genetic Algorithm implemented with PyGAD and NumPy. Under water scarcity, it prioritises drought-stressed, high-priority zones identified by Module 4 (Fuzzy Logic) while strictly respecting water supply and crop demand limits.

## 2. Shared Module Contract

- **Responsible member**: Azim
- **Implementation**: [genetic_algorithm.py](file:///d:/kerja%20rumah/year%202%20sem%202/COMPUTATIONAL%20INTELLIGENCE/Smart-Irrigation-Simulator/modules/genetic_algorithm.py)
- **Configuration**: [ga_config.py](file:///d:/kerja%20rumah/year%202%20sem%202/COMPUTATIONAL%20INTELLIGENCE/Smart-Irrigation-Simulator/config/ga_config.py)
- **Tests**: [test_genetic_algorithm.py](file:///d:/kerja%20rumah/year%202%20sem%202/COMPUTATIONAL%20INTELLIGENCE/Smart-Irrigation-Simulator/tests/test_genetic_algorithm.py)
- **Inputs**:
  - `decisions`: `Sequence[IrrigationDecision]` (`plot_id`, `priority_score`, `priority_level`, `recommended_water_l`)
  - `available_water_l`: `float` ($\ge 0$)
- **Output**:
  - `list[WaterAllocation]` (`plot_id`, `allocated_water_l`) preserving input zone order.

## 3. Chromosome Representation

Each chromosome is a real-valued NumPy vector of length $N$ (number of crop zones):

$$x = [x_1, x_2, \dots, x_N], \quad x_i \in [0, R_i]$$

where $x_i$ is the allocated irrigation volume in litres (L) for zone $i$, and $R_i = \text{recommended\_water\_l}_i$ is the upper irrigation requirement produced by Module 4.

## 4. Water Allocation Constraints

Every valid allocation $x$ must satisfy:

1. **Non-negativity**: $x_i \ge 0 \quad \forall i \in \{1, \dots, N\}$
2. **Individual demand cap**: $x_i \le R_i \quad \forall i \in \{1, \dots, N\}$
3. **Total water supply constraint**: $\sum_{i=1}^{N} x_i \le W_{\text{avail}}$
4. **Zone completeness**: Every input `IrrigationDecision` maps 1-to-1 to a `WaterAllocation` in matching order.

## 5. Fitness Function Formula

### 5.1 Priority Weight Mapping

Each zone's Fuzzy Logic priority score $p_i \in [0, 100]$ is mapped to a strictly positive importance weight $w_i \in [0.10, 1.00]$:

$$w_i = w_{\min} + (1 - w_{\min}) \left(\frac{p_i}{100}\right)^{\gamma}, \quad w_{\min} = 0.10,\ \gamma = 1.5$$

### 5.2 Priority-Weighted Satisfaction Score $S(x)$

For zones with $R_i > 0$:

$$S(x) = 1 - \frac{\sum_{i: R_i > 0} w_i R_i \left(1 - \frac{\tilde{x}_i}{R_i}\right)^2}{\sum_{i: R_i > 0} w_i R_i} \in [0, 1]$$

where $\tilde{x}_i = \text{clip}(x_i, 0, R_i)$. When all recommended demands are zero, $S(x) = 1.0$.

### 5.3 Water Utilisation Efficiency $U(x)$

Let $W_{\text{target}} = \min\left(W_{\text{avail}}, \sum_{i=1}^{N} R_i\right)$:

$$U(x) = \begin{cases} 1.0, & W_{\text{target}} = 0 \text{ and } \sum x_i \le \varepsilon \\ \min\left(1.0,\ \frac{\sum_{i=1}^{N} \tilde{x}_i}{W_{\text{target}}}\right), & W_{\text{target}} > 0 \end{cases}$$

### 5.4 Combined Fitness and Penalty Function $F(x)$

The feasible base objective combines satisfaction and utilisation ($\alpha = 0.85$):

$$J(x) = \alpha \cdot S(x) + (1 - \alpha) \cdot U(x)$$

Constraint violations are measured as:

$$v_{\text{budget}} = \max\left(0, \sum_{i=1}^{N} x_i - W_{\text{avail}}\right), \quad v_{\text{bounds}} = \sum_{i=1}^{N} \max(0, -x_i) + \sum_{i=1}^{N} \max(0, x_i - R_i)$$

The final scalar fitness maximised by PyGAD is:

$$F(x) = \begin{cases} J(x), & \text{if } v_{\text{budget}} \le \varepsilon \text{ and } v_{\text{bounds}} \le \varepsilon \\ J(x) - \beta - \lambda_{\text{budget}} \frac{v_{\text{budget}}}{\max(W_{\text{avail}}, 1)} - \lambda_{\text{bounds}} \frac{v_{\text{bounds}}}{\max(\sum R_i, 1)}, & \text{otherwise} \end{cases}$$

with $\beta = 1.0$, $\lambda_{\text{budget}} = 10.0$, $\lambda_{\text{bounds}} = 10.0$, and $\varepsilon = 10^{-6}$. Because $J(x) \in [0, 1]$, every feasible allocation strictly outranks every infeasible allocation.

## 6. Genetic Algorithm Operators and Hyperparameters

| Component | Implementation | Default Setting |
|---|---|---|
| Initial Population | Stochastic Dirichlet + Uniform feasible sampling + repair | `sol_per_pop = 40` |
| Selection | $k$-Tournament selection + Elitism | `tournament_k = 3`, `keep_elitism = 2`, `num_parents_mating = 20` |
| Crossover | Whole arithmetic convex blend ($\alpha p_1 + (1-\alpha) p_2$) + repair | `crossover_probability = 0.85` |
| Mutation | Bounded Gaussian $\mathcal{N}(0, (\sigma R_i)^2)$ + repair | `mutation_probability = 0.25`, `mutation_sigma_ratio = 0.18` |
| Stopping Criteria | Max generations or fitness saturation | `num_generations = 80`, `stop_criteria = "saturate_25"` |
| Reproducibility | Seeded NumPy & PyGAD RNG | `random_seed = 42` |

## 7. Genetic Algorithm Flowchart

```mermaid
flowchart TD
    A(["Start: Receive IrrigationDecision[] & W_avail"]) --> B["Validate Inputs, Bounds [0, R_i], Priority Weights w_i"]
    B --> C["Generate Initial Feasible Population (N_pop)"]
    C --> D["Evaluate Fitness F(x) = alpha*S(x) + (1-alpha)*U(x) - Penalty"]
    D --> E{"Stopping Criteria Met?\n(Max Gen or Saturated)"}
    E -- No --> F["Elitism (Keep Top 2) & k-Tournament Selection"]
    F --> G["Whole Arithmetic Crossover + Repair"]
    G --> H["Bounded Gaussian Mutation + Repair"]
    H --> D
    E -- Yes --> I["Repair Best Chromosome & Verify Sum <= W_avail"]
    I --> J(["End: Return WaterAllocation[] & Telemetry"])
```

Rendered diagram: [ga_flowchart.png](file:///d:/kerja%20rumah/year%202%20sem%202/COMPUTATIONAL%20INTELLIGENCE/Smart-Irrigation-Simulator/assets/genetic_algorithm/ga_flowchart.png)

## 8. Optimisation Testing Results

Results generated by [demo_genetic_algorithm.py](file:///d:/kerja%20rumah/year%202%20sem%202/COMPUTATIONAL%20INTELLIGENCE/Smart-Irrigation-Simulator/scripts/demo_genetic_algorithm.py) under 50% water scarcity:

### 8.1 Farming Scenario Scaling (4 Heterogeneous Crop Zones)

| Scenario | Total Area | Supply (50% Demand) | GA Satisfaction | Proportional Satisfaction | Equal-Split Satisfaction | High-Priority Protection (GA vs Prop) |
|---|---|---|---|---|---|---|
| Backyard Garden | 20 m² | 40.50 L | **0.7682** | 0.7500 | 0.6492 | **61.24%** vs 50.00% (**+11.24 pp**) |
| Medium Farm | 500 m² | 1,012.41 L | **0.7682** | 0.7500 | 0.6492 | **61.24%** vs 50.00% (**+11.24 pp**) |
| Large Farm | 10,000 m² | 20,248.25 L | **0.7682** | 0.7500 | 0.6492 | **61.24%** vs 50.00% (**+11.24 pp**) |

### 8.2 Multi-Seed Stability (8-Zone Benchmark, 10 Seeds, 80 Generations, 300 L Supply)

- **Final Best Fitness**: mean `0.83636`, std `0.000156`, range `[0.83618, 0.83661]`
- **99% Convergence Generation**: mean `34.2` generations
- **Execution Time**: mean `298.49 ms` per run
- **High-Priority Satisfaction**: **68.48%** (GA) vs **50.00%** (Conventional Proportional) — **+18.48 pp** gain

### 8.3 Visual Deliverables

- Convergence Graph: [convergence_graph.png](file:///d:/kerja%20rumah/year%202%20sem%202/COMPUTATIONAL%20INTELLIGENCE/Smart-Irrigation-Simulator/assets/genetic_algorithm/convergence_graph.png)
- Allocation Comparison: [allocation_comparison.png](file:///d:/kerja%20rumah/year%202%20sem%202/COMPUTATIONAL%20INTELLIGENCE/Smart-Irrigation-Simulator/assets/genetic_algorithm/allocation_comparison.png)
- GA Flowchart: [ga_flowchart.png](file:///d:/kerja%20rumah/year%202%20sem%202/COMPUTATIONAL%20INTELLIGENCE/Smart-Irrigation-Simulator/assets/genetic_algorithm/ga_flowchart.png)
