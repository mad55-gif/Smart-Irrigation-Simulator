# Soil Water Balance Model

## 1. Purpose

The Soil Water Balance Model estimates changes in
soil moisture after rainfall, irrigation,
evapotranspiration and drainage.

## 2. Supported Farming Scenarios

- Backyard Garden
- Medium Farm
- Large Farm
- Custom land configurations

## 3. Input Parameters

- Initial soil moisture (%)
- Rainfall (mm/day)
- Allocated irrigation water (L/day)
- Crop zone area (m2)
- Root-zone depth (mm)
- Field capacity (%)
- Irrigation efficiency
- Rainfall efficiency
- Evapotranspiration demand (mm/day)

## 4. Mathematical Model

Initial storage = Soil moisture / 100 x Root depth

Irrigation depth = Allocated water / Plot area

Effective irrigation =
Irrigation depth x Irrigation efficiency

Effective rainfall =
Rainfall x Rainfall efficiency

Final storage =
Initial storage + Effective rainfall
+ Effective irrigation
- Actual evapotranspiration - Drainage

Final soil moisture =
Final storage / Root depth x 100

## 5. Prototype Parameters

| Parameter | Default |
|---|---:|
| Root-zone depth | 300 mm |
| Field capacity | 40% |
| Irrigation efficiency | 90% |
| Rainfall efficiency | 80% |
| Evapotranspiration demand | 4 mm/day |

These parameters are illustrative and require
agricultural validation.

## 6. Integration

The model receives irrigation water allocations
from the Genetic Algorithm.

It calculates the updated soil moisture for each
crop zone and provides results to the dashboard.

## 7. Testing

Unit tests cover:

- Water depth and storage conversion
- Different farming scenarios
- Area scalability
- Rainfall and irrigation effects
- Evapotranspiration
- Drainage
- Invalid inputs
- Water losses
- Conservation of water mass

## 8. Limitations

The current model uses simplified soil parameters.

Crop-specific root depth, soil type, wilting point,
growth stage and weather-dependent evapotranspiration
are not yet implemented.

Flooded rice cultivation requires additional modelling.

The demonstration uses proportional water allocation,
not Genetic Algorithm optimisation.

The current demonstration calculates one-day results
without persisting the updated soil moisture.