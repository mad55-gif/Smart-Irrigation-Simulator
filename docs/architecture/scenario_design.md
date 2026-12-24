# Land Scenario Selection and Configuration

## 1. Background

This feature was introduced following lecturer feedback
during the project proposal presentation.

The simulator supports different agricultural land
sizes to evaluate irrigation water requirements across
multiple farming scenarios.

## 2. Supported Scenarios

| Scenario | Default Area | Default Water Supply |
|---|---:|---:|
| Backyard Garden | 20 m2 | 100 L |
| Medium Farm | 500 m2 | 2000 L |
| Large Farm | 10000 m2 | 40000 L |

These values are configurable prototype assumptions,
not official agricultural classifications.

## 3. Functional Requirements

FR-S01: Users can select a farming scenario.

FR-S02: Users can customise the total land area.

FR-S03: Users can customise the available water supply.

FR-S04: Users can configure multiple crop zones.

FR-S05: The system validates the total cultivated area.

FR-S06: Users can select different crop types.

FR-S07: The system calculates estimated water demand.

FR-S08: The system identifies water shortages.

FR-S09: The system supports comparison between
different farming scenarios.

## 4. Water Requirement Calculation

Water volume (L) =
Irrigation depth (mm) x Cultivated area (m2)

The initial demonstration uses a fixed irrigation
depth for software testing.

The final implementation will obtain crop-specific
water requirements from the Neural Network.

## 5. System Integration

Scenario selection
    -> Crop zone configuration
    -> Environmental simulation
    -> Neural Network
    -> Fuzzy Logic
    -> Genetic Algorithm
    -> Soil water balance
    -> Results dashboard

## 6. Responsibilities

Syed:
Scenario management, land validation and integration.

Farhan:
Area-normalised water requirement prediction.

Amir:
Area-normalised fuzzy irrigation decisions.

Azim:
Water allocation across multiple crop zones.

Ika:
Scenario selection interface and comparison dashboard.

## 7. Limitations

The default land sizes and water supplies are
illustrative simulation parameters.

Agricultural parameters require validation against
reliable agricultural references.

The current implementation does not model detailed
geographical layouts or irrigation pipe networks.