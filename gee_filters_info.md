# Data filters applied to GEE satellite data 

## Overview

| Product | Documented quality assurance (QA) screening | First day available   |
| --- | --- | --- |
| NO2 | 75 % for the tropospheric column, 50% for the other requested bands | 2018-06-28 |
| CO | 50 % | 2018-06-28 |
| Cloud properties | 50 % under the general rule, with an inconsistent catalog example | 2018-07-04 |
| HCHO | 50 % | 2018-12-05 |
| SO2 | All six conditions listed below | 2018-12-05 |
| MCD19A2 | No additional Earth Engine QA threshold documented | 2000-02-24 |

## How to interpret the Sentinel-5P filters

The five TROPOMI collections are offline (OFFL) Level 3 products. The Level 2
processor assigns a quality score (`qa_value`) to each source pixel. Earth Engine
screens these pixels before combining them on a 0.01° grid for each orbit.
Several source pixels can contribute to one grid cell, and missing values can
differ between bands.

> **The published Level 3 bands do not include the original pixel-level `qa_value`.**

## TROPOMI

### NO2

[`COPERNICUS/S5P/OFFL/L3_NO2`](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S5P_OFFL_L3_NO2) · [HARP Level 2 mapping](https://stcorp.github.io/harp/doc/html/ingestions/S5P_L2_NO2.html)

Google specifies **75 % QA** for `tropospheric_NO2_column_number_density`, the
tropospheric vertical column used in PAPIROS. The other requested bands follow
the **50 % QA** rule. This difference can explain why the zenith angles cover
more stations than the column.

The cloud fraction refers to the NO2 spectral fitting window.

### CO

[`COPERNICUS/S5P/OFFL/L3_CO`](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S5P_OFFL_L3_CO) · [HARP Level 2 mapping](https://stcorp.github.io/harp/doc/html/ingestions/S5P_L2_CO.html)

Google applies the general **50 % QA** rule. The CO product also provides cloud height.

### Cloud properties

[`COPERNICUS/S5P/OFFL/L3_CLOUD`](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S5P_OFFL_L3_CLOUD) · [HARP Level 2 mapping](https://stcorp.github.io/harp/doc/html/ingestions/S5P_L2_CLOUD_CAL.html)

Google’s general rule specifies **50 % QA**. OCRA retrieves cloud fraction, while
ROCINN retrieves cloud properties. A cloud fraction can therefore be available
even when cloud pressure or optical depth is missing.

### HCHO

[`COPERNICUS/S5P/OFFL/L3_HCHO`](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S5P_OFFL_L3_HCHO) · [HARP Level 2 mapping](https://stcorp.github.io/harp/doc/html/ingestions/S5P_L2_HCHO.html)

Google applies the general **50 % QA** rule. By default, HARP reads the cloud
fraction from `cloud_fraction_crb` in the HCHO input data.

### SO2

[`COPERNICUS/S5P/OFFL/L3_SO2`](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S5P_OFFL_L3_SO2) · [HARP Level 2 mapping](https://stcorp.github.io/harp/doc/html/ingestions/S5P_L2_SO2.html)

Google adjusts the QA score before HARP processing. For the standard SO2
column used in PAPIROS, each source pixel must satisfy **all six conditions**.

| Level 2 field | Required value |
| --- | --- |
| `snow_ice` | < 0.5 |
| `sulfurdioxide_total_air_mass_factor_polluted` | > 0.1 |
| `sulfurdioxide_total_vertical_column` | > −0.001 mol/m² |
| `qa_value` | > 0.5 |
| `cloud_fraction_crb` | < 0.3 |
| `solar_zenith_angle` | < 60° |

The example HARP command then requires `SO2_column_number_density_validity > 50`.
The lower bound on the vertical column allows slightly negative retrievals.
The cloud fraction comes from the cloud-as-reflecting-boundary (CRB) model.

The separate 70° solar zenith limit applies to the 15 km SO2 band, which
PAPIROS does not request.

## MODIS Terra and Aqua

[`MODIS/061/MCD19A2_GRANULES`](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MCD19A2_GRANULES)

Earth Engine distributes NASA’s gridded MAIAC aerosol product. Google documents
**no additional ingestion thresholds**. The MODIS product already reflects retrieval decisions
and contains missing values.

AOD and QA have **1 km** sampling, while the three geometry bands have **5 km**
sampling. Geometry can be available where no aerosol retrieval exists.

### Decoding `AOD_QA`

The 16-bit `AOD_QA` field describes retrieval conditions in the form of a bitmask.

| Bits | Meaning | Selected codes |
| --- | --- | --- |
| 0–2 | Cloud state | `1` = clear |
| 3–4 | Surface type | |
| 5–7 | Proximity to clouds or snow | |
| 8–11 | Aerosol retrieval quality | `0` = best quality |
| 12 | Sun glint | |
| 13–14 | Aerosol model | |
| 15 | Reserved | |

See the [NASA MAIAC User Guide, section 4.4](https://www.earthdata.nasa.gov/s3fs-public/2025-04/MCD19_User_Guide_V6.pdf?VersionId=MjaIfTc7azbAwXSx3zQsqeWmhhbn7hyn#page=13) for the bitmask and the
[Earth Engine Collection 6.1 band table](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MCD19A2_GRANULES#bands) for the distributed band definitions.
