# Multi-day Simulation Engine

## 1. Purpose

The Multi-day Simulation Engine evaluates irrigation
water consumption and soil moisture changes over
multiple simulated days.

## 2. Supported Farming Scenarios

- Backyard Garden
- Medium Farm
- Large Farm
- Custom land configurations

## 3. Simulation Duration

The system supports:

- 7 days
- 14 days
- 30 days
- Custom duration from 1 to 365 days

## 4. Water Supply Modes

### Daily Replenishment

The configured water supply is restored at the
beginning of each simulated day.

### Finite Reservoir

Water is withdrawn from a limited initial supply.
The remaining water is carried forward to the
following day.

## 5. Simulation Process

1. Read environmental conditions.
2. Calculate irrigation water demand.
3. Allocate available water.
4. Calculate daily soil water balance.
5. Update crop zone soil moisture.
6. Update remaining water resources.
7. Record daily simulation results.
8. Repeat until the simulation ends.

## 6. Evaluation Metrics

- Daily water requirement
- Daily allocated irrigation water
- Daily water shortage
- Cumulative water requirement
- Cumulative water allocation
- Cumulative water shortage
- Irrigation demand coverage
- Area-weighted average soil moisture
- Final remaining water supply

## 7. Integration

The current implementation uses temporary fixed-depth
water demand and proportional water allocation.

These components will later be replaced by:

- Neural Network prediction
- Fuzzy Logic irrigation decisions
- Genetic Algorithm water allocation

## 8. Limitations

The current irrigation demand does not adapt to
rainfall, crop type or changing soil moisture.

Agricultural parameters are prototype assumptions.

The current implementation does not simulate crop
yield, growth stages or flooded rice cultivation.

Daily replenishment resets the available supply
rather than accumulating unused water.

Each independent experiment requires a fresh
scenario manager.

The engine is designed for sequential execution.
Crop zones should not be modified during a run.