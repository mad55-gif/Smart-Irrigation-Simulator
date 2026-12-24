# Shared Module Contracts

## 1. Project

Smart Irrigation and Crop Water Management System
Simulator Using Hybrid Computational Intelligence.

## 2. Common Units

| Parameter | Unit |
|---|---|
| Land area | m2 |
| Water volume | L |
| Irrigation depth | mm/day |
| Rainfall | mm/day |
| Soil moisture | Volumetric percentage |
| Temperature | Celsius |
| Humidity | Percentage |
| Simulation step | One day |

Water volume (L) = Depth (mm) x Area (m2)

## 3. Existing Data Contracts

The shared data structures are defined in:

modules/contracts.py

- CropPlot
- WaterPrediction
- IrrigationDecision
- WaterAllocation
- SimulationResult

## 4. Proposed Neural Network Interface

Responsible member: Farhan

Input:
CropPlot

Output:
WaterPrediction

The model should preferably predict area-normalised
irrigation depth before converting it to litres.

The existing WaterPrediction contract stores litres.

## 5. Proposed Fuzzy Logic Interface

Responsible member: Amir

Inputs:
CropPlot and WaterPrediction

Output:
IrrigationDecision

The fuzzy system should use area-normalised demand
and soil moisture to support different land sizes.

Priority score: Proposed range 0 to 100.

Priority levels: Low, Medium and High.

## 6. Proposed Genetic Algorithm Interface

Responsible member: Azim

Inputs:
List of IrrigationDecision objects
Available water supply in litres

Output:
List of WaterAllocation objects

Constraints:

- Allocation cannot be negative.
- Total allocation cannot exceed available water.
- Individual allocation should not exceed the
  recommended irrigation requirement.
- Every crop zone must have a corresponding result.

## 7. Simulation and Integration

Responsible member: Syed

Responsibilities:

- Scenario management
- Environmental input validation
- Water resource management
- Soil water balance
- Multi-day simulation
- Integration of all AI modules

## 8. Dashboard

Responsible member: Ika

Inputs:

- Scenario configuration
- Crop zone configuration
- Daily simulation results
- Cumulative simulation summary

Outputs:

- Farming scenario selection
- Soil moisture visualisation
- Water consumption charts
- Irrigation shortage analysis
- Scenario comparison

## 9. Integration Status

The data structures already exist in the repository.

The proposed algorithm interfaces must be reviewed
and agreed upon by all team members before final
integration.

Current simulation results use temporary
non-AI water allocation.