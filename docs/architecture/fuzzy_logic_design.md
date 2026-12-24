# Fuzzy Logic Irrigation Decision-Making

## 1. Purpose

Module 4 converts current soil moisture conditions and
predicted daily crop water demand into a crisp irrigation
priority score, priority category, and recommended water
volume using a Mamdani fuzzy inference system.

## 2. Module Contract

Responsible member: Amir

Inputs:
- `CropPlot` (`modules/contracts.py`)
- `WaterPrediction` (`modules/contracts.py`)

Output:
- `IrrigationDecision` (`modules/contracts.py`)
  - `priority_score`: float in `[0, 100]`
  - `priority_level`: `"Low"`, `"Medium"`, or `"High"`
  - `recommended_water_l`: float in `[0, predicted_water_l]`

## 3. Area Normalisation

Predicted water volume scales with plot area across
Backyard Garden (20 m2), Medium Farm (500 m2), and
Large Farm (10,000 m2) scenarios.

    demand_mm = predicted_water_l / plot_area_m2
    recommended_water_l = water_factor x predicted_water_l

## 4. Input and Output Variables

### Inputs

- **Soil moisture (`soil_moisture_pct`)**: 0 to 100%
  volumetric soil moisture. The `Wet` membership reaches
  1.0 at `DEFAULT_FIELD_CAPACITY_PCT` (40%) from
  `config/settings.py`.
  - `Dry`: trapezoidal `[0, 0, 12, 24]`
  - `Moderate`: triangular `[16, 28, 38]`
  - `Wet`: trapezoidal `[32, 40, 100, 100]`
- **Area-normalised demand (`demand_mm`)**: 0 to 15 mm/day
  (values above 15 mm/day are clamped for fuzzy inference).
  - `Low`: trapezoidal `[0, 0, 2.0, 4.5]`
  - `Medium`: triangular `[2.5, 5.0, 8.0]`
  - `High`: trapezoidal `[6.0, 9.0, 15.0, 15.0]`

### Outputs (Centroid Defuzzification)

- **Priority score (`priority_score`)**: 0 to 100
  - `Low`: trapezoidal `[0, 0, 15, 45]`
  - `Medium`: triangular `[25, 50, 75]`
  - `High`: trapezoidal `[55, 85, 100, 100]`
  - Cutoffs: `< 40` Low, `40 to < 70` Medium, `>= 70` High.
- **Water factor (`water_factor`)**: 0.0 to 1.0 multiplier
  - `Minimal`: trapezoidal `[0.0, 0.0, 0.05, 0.20]`
  - `Low`: triangular `[0.10, 0.30, 0.50]`
  - `Medium`: triangular `[0.35, 0.55, 0.75]`
  - `High`: triangular `[0.60, 0.78, 0.95]`
  - `Full`: trapezoidal `[0.80, 0.95, 1.0, 1.0]`

## 5. Rule Base

| Rule | Soil Moisture | Demand (mm/day) | Priority Score | Water Factor |
|---|---|---|---|---|
| R1 | Dry | High | High | Full |
| R2 | Dry | Medium | High | High |
| R3 | Dry | Low | Medium | Medium |
| R4 | Moderate | High | High | High |
| R5 | Moderate | Medium | Medium | Medium |
| R6 | Moderate | Low | Low | Low |
| R7 | Wet | High | Low | Low |
| R8 | Wet | Medium | Low | Minimal |
| R9 | Wet | Low | Low | Minimal |

## 6. Design Notes and Limitations

- Weather inputs (rainfall, temperature, humidity) are not
  duplicated inside the fuzzy system because they are
  expected to be handled upstream by the Neural Network.
- When `predicted_water_l == 0.0`, `recommended_water_l`
  is explicitly `0.0`.
- All four crops currently share the prototype 40% field
  capacity assumption in `config/settings.py`. Crop-specific
  wilting points, growth stages, and flooded rice cultivation
  remain future enhancements.