
"""
Prepare FAO-based irrigation-depth training data.

Climate source:
NASA POWER Daily API

Location:
Malacca, Malaysia

Target:
Estimated net irrigation requirement (mm/day).

Important:
The climate observations are NASA POWER data.
The irrigation targets are calculated estimates using
FAO-56 methodology, not measured farm irrigation data.
"""

from pathlib import Path
import requests
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS AND LOCATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

LATITUDE = 2.26
LONGITUDE = 102.25
ALTITUDE_M = 9

START_DATE = "20150101"
END_DATE = "20241231"

API_URL = (
    "https://power.larc.nasa.gov/api/temporal/daily/point"
)


# --------------------------------------------------
# 2. CROP COEFFICIENTS
# --------------------------------------------------
# Initial prototype assumptions.
# Verify crop-specific values against agricultural
# references before treating them as final parameters.

CROP_KC = {
    "Rice": 1.10,
    "Corn": 0.95,
    "Tomato": 0.95,
    "Chilli": 0.95,
}


# --------------------------------------------------
# 3. DOWNLOAD NASA POWER DAILY DATA
# --------------------------------------------------

def download_climate_data():

    parameters = [
        "T2M",
        "T2M_MAX",
        "T2M_MIN",
        "RH2M",
        "WS2M",
        "ALLSKY_SFC_SW_DWN",
        "PRECTOTCORR",
    ]

    params = {
        "parameters": ",".join(parameters),
        "community": "AG",
        "longitude": LONGITUDE,
        "latitude": LATITUDE,
        "start": START_DATE,
        "end": END_DATE,
        "format": "JSON",
        "time-standard": "UTC",
    }

    print("Downloading daily climate data from NASA POWER...")

    response = requests.get(
        API_URL,
        params=params,
        timeout=120
    )

    response.raise_for_status()

    result = response.json()

    if "properties" not in result:
        raise ValueError(
            "Unexpected NASA POWER response."
        )

    parameter_data = result["properties"]["parameter"]

    frames = []

    for parameter, values in parameter_data.items():

        series = pd.Series(values, name=parameter)
        frames.append(series)

    df = pd.concat(frames, axis=1)

    df.index.name = "Date"
    df = df.reset_index()

    df["Date"] = pd.to_datetime(
        df["Date"],
        format="%Y%m%d"
    )

    df = df.replace(-999, np.nan)

    output = RAW_DIR / "nasa_power_malacca_daily.csv"

    df.to_csv(output, index=False)

    print("Climate data saved:", output)
    print("Climate dataset shape:", df.shape)

    return df


# --------------------------------------------------
# 4. FAO-56 HELPER FUNCTIONS
# --------------------------------------------------

def saturation_vapour_pressure(temp_c):

    return 0.6108 * np.exp(
        (17.27 * temp_c) / (temp_c + 237.3)
    )


def extraterrestrial_radiation(date, latitude_deg):

    latitude = np.radians(latitude_deg)

    day_of_year = date.dt.dayofyear

    dr = (
        1 + 0.033 *
        np.cos(2 * np.pi * day_of_year / 365)
    )

    solar_declination = (
        0.409 *
        np.sin(
            (2 * np.pi * day_of_year / 365) - 1.39
        )
    )

    sunset_angle = np.arccos(
        -np.tan(latitude) *
        np.tan(solar_declination)
    )

    ra = (
        (24 * 60 / np.pi)
        * 0.0820
        * dr
        * (
            sunset_angle * np.sin(latitude)
            * np.sin(solar_declination)
            +
            np.cos(latitude)
            * np.cos(solar_declination)
            * np.sin(sunset_angle)
        )
    )

    return ra


def calculate_fao_eto(df):

    df = df.copy()

    tmean = df["T2M"]
    tmax = df["T2M_MAX"]
    tmin = df["T2M_MIN"]

    humidity = df["RH2M"]
    wind = df["WS2M"]

    rs = df["ALLSKY_SFC_SW_DWN"]

    # Saturation vapour pressure
    es_max = saturation_vapour_pressure(tmax)
    es_min = saturation_vapour_pressure(tmin)

    es = (es_max + es_min) / 2

    # Approximation using mean relative humidity
    ea = (
        saturation_vapour_pressure(tmean)
        * humidity / 100
    )

    vapour_deficit = es - ea

    # Slope of saturation vapour pressure curve
    delta = (
        4098 * saturation_vapour_pressure(tmean)
        / ((tmean + 237.3) ** 2)
    )

    # Atmospheric pressure
    pressure = (
        101.3
        * ((293 - 0.0065 * ALTITUDE_M) / 293) ** 5.26
    )

    gamma = 0.000665 * pressure

    # Extraterrestrial radiation
    ra = extraterrestrial_radiation(
        df["Date"],
        LATITUDE
    )

    # Clear-sky radiation
    rso = (
        0.75 + 2e-5 * ALTITUDE_M
    ) * ra

    # Net shortwave radiation
    rns = 0.77 * rs

    # Net longwave radiation
    sigma = 4.903e-9

    tmax_k = tmax + 273.16
    tmin_k = tmin + 273.16

    cloud_factor = (
        1.35 * (rs / rso).clip(upper=1.0) - 0.35
    ).clip(lower=0)

    rnl = (
        sigma
        * ((tmax_k ** 4 + tmin_k ** 4) / 2)
        * (0.34 - 0.14 * np.sqrt(ea.clip(lower=0)))
        * cloud_factor
    )

    rn = rns - rnl

    # Daily soil heat flux assumed approximately zero
    g = 0

    # FAO Penman-Monteith equation
    eto = (
        0.408 * delta * (rn - g)
        +
        gamma * (900 / (tmean + 273))
        * wind * vapour_deficit
    ) / (
        delta + gamma * (1 + 0.34 * wind)
    )

    df["ET0_mm"] = eto.clip(lower=0)

    return df


# --------------------------------------------------
# 5. CALCULATE EFFECTIVE RAINFALL AND TARGETS
# --------------------------------------------------

def prepare_training_dataset(climate_df):

    df = climate_df.copy()

    required = [
        "Date",
        "T2M",
        "T2M_MAX",
        "T2M_MIN",
        "RH2M",
        "WS2M",
        "ALLSKY_SFC_SW_DWN",
        "PRECTOTCORR",
    ]

    df = df.dropna(subset=required).copy()

    df = calculate_fao_eto(df)

    # Simple daily effective rainfall approximation.
    # This is a prototype assumption, not a CROPWAT output.
    df["Effective_Rainfall_mm"] = (
        0.8 * df["PRECTOTCORR"]
    ).clip(lower=0)

    records = []

    for crop, kc in CROP_KC.items():

        crop_df = df.copy()

        crop_df["Crop_Type"] = crop
        crop_df["Kc"] = kc

        # Crop evapotranspiration
        crop_df["ETc_mm"] = (
            crop_df["ET0_mm"] * kc
        )

        # Estimated net irrigation depth
        crop_df["Irrigation_Depth_mm"] = (
            crop_df["ETc_mm"]
            - crop_df["Effective_Rainfall_mm"]
        ).clip(lower=0)

        crop_df["Temperature_C"] = crop_df["T2M"]
        crop_df["Humidity"] = crop_df["RH2M"]
        crop_df["Rainfall_mm"] = crop_df["PRECTOTCORR"]

        records.append(crop_df)

    result = pd.concat(
        records,
        ignore_index=True
    )

    result = result.rename(
        columns={
            "T2M": "Temperature_Mean_C",
            "T2M_MAX": "Temperature_Max_C",
            "T2M_MIN": "Temperature_Min_C",
            "RH2M": "Humidity_Pct",
            "WS2M": "Wind_Speed_m_s",
            "ALLSKY_SFC_SW_DWN": "Solar_Radiation_MJ_m2",
            "PRECTOTCORR": "Rainfall_Observed_mm",
        }
    )

    output_columns = [
        "Date",
        "Crop_Type",
        "Temperature_C",
        "Temperature_Mean_C",
        "Temperature_Max_C",
        "Temperature_Min_C",
        "Humidity",
        "Humidity_Pct",
        "Rainfall_mm",
        "Rainfall_Observed_mm",
        "Wind_Speed_m_s",
        "Solar_Radiation_MJ_m2",
        "ET0_mm",
        "Kc",
        "ETc_mm",
        "Effective_Rainfall_mm",
        "Irrigation_Depth_mm",
    ]

    result = result[output_columns]

    result = result.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    output = (
        PROCESSED_DIR
        / "irrigation_training_data.csv"
    )

    result.to_csv(output, index=False)

    print("\nTraining dataset created!")
    print("Saved to:", output)
    print("Dataset shape:", result.shape)

    print("\nCrop distribution:")
    print(result["Crop_Type"].value_counts())

    print("\nTarget summary:")
    print(result["Irrigation_Depth_mm"].describe())

    return result


# --------------------------------------------------
# 6. MAIN
# --------------------------------------------------

if __name__ == "__main__":

    climate = download_climate_data()

    training_data = prepare_training_dataset(
        climate
    )

    print("\nFirst five records:")
    print(training_data.head().to_string(index=False))
