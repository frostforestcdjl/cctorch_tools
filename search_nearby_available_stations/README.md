
# Earthquake-Based Seismic Station Selection and Data Availability Analysis

A Python toolkit for selecting nearby seismic stations based on earthquake locations, temporal waveform availability, and epicentral distance.

This toolkit is designed for ambient-noise cross-correlation, seismic velocity change (dv/v) measurements, and long-term seismic monitoring associated with earthquake sequences.

Continuous waveform availability is evaluated using the NCEDC and SCEDC public AWS S3 archives without downloading the actual waveform data.

## Overview

The toolkit consists of two Python scripts:

| Script | Description |
|---|---|
| `search_nearby_available_stations.py` | Identifies nearby seismic stations satisfying a minimum waveform availability requirement for each earthquake group. |
| `plot_station_pair_availability.py` | Calculates and visualizes simultaneous waveform availability between selected station pairs. |

## Features

- Automatic processing of multiple earthquake groups.
- Magnitude-weighted earthquake group center calculation.
- Configurable pre-earthquake and post-earthquake observation periods.
- Waveform availability scanning from NCEDC and SCEDC AWS archives.
- Station selection based on both geographic distance and temporal availability.
- Configurable channel and component selection.
- WGS84 geodesic distance calculation.
- Persistent daily availability caching.
- Individual station availability visualization.
- Station-pair availability matrix visualization.
- CSV and TXT outputs for subsequent waveform processing and ambient-noise cross-correlation.

## Workflow

```mermaid
flowchart TD
    A[Earthquake Catalog] --> B[Calculate Earthquake Group Centers]
    B --> C[Determine Observation Periods]
    C --> D[Scan NCEDC and SCEDC AWS Archives]
    E[Station Metadata] --> F[Calculate Station Distances]
    B --> F
    D --> G[Calculate Daily Waveform Availability]
    F --> H[Filter Stations by Availability]
    G --> H
    H --> I[Select Nearest Qualifying Stations]
    I --> J[Generate Local Station Lists]
    I --> K[Plot Individual Station Availability]
    I --> L[Generate Daily Availability Matrices]
    L --> M[Calculate Station-Pair Availability]
    M --> N[Plot Station-Pair Availability Matrices]
    D <--> O[Local Availability Cache]
```

## Repository Structure

```text
.
├── README.md
├── utils.py
├── search_nearby_available_stations.py
├── plot_station_pair_availability.py
├── cache_aws_availability/
└── output_availability/
    └── pair_availability/
```

The cache and output directories are automatically created when the scripts are executed.

The `utils.py` module must provide the following functions:

```python
scan_mseeds_nc()
scan_mseeds_sc()
```

These functions scan continuous waveform archives and return waveform file metadata.

## Dependencies

Python 3.10 or later is recommended.

Install the required Python packages:

```bash
pip install numpy pandas matplotlib pyproj tqdm fsspec s3fs gcsfs obspy scipy scikit-learn
```

The scripts require pandas 2.0 or later.

For Conda or Micromamba environments:

```bash
micromamba install -c conda-forge \
    numpy \
    pandas \
    matplotlib \
    pyproj \
    tqdm \
    fsspec \
    s3fs \
    gcsfs \
    obspy \
    scipy \
    scikit-learn
```

## Data Sources

Continuous seismic waveform availability is obtained from the following public AWS S3 archives:

| Data Center | AWS S3 Archive |
|---|---|
| Northern California Earthquake Data Center (NCEDC) | `s3://ncedc-pds/continuous_waveforms/` |
| Southern California Earthquake Data Center (SCEDC) | `s3://scedc-pds/continuous_waveforms/` |

Only waveform file metadata is scanned. Actual miniSEED waveform files are not downloaded during the availability analysis.

## Input Data

### Earthquake Catalog

The earthquake catalog should contain earthquake origin times, locations, magnitudes, and earthquake group identifiers.

Example filename:

```text
Cal_EQ_M5up.csv
```

Required columns:

| Column | Description |
|---|---|
| `group` | Earthquake group identifier |
| `time` | Earthquake origin time in UTC |
| `latitude` | Epicentral latitude in degrees |
| `longitude` | Epicentral longitude in degrees |
| `mag` | Earthquake magnitude |

Optional columns:

| Column | Description |
|---|---|
| `id` | Earthquake event identifier |
| `place` | Earthquake name or location description |

Example:

```csv
group,time,latitude,longitude,mag,id,place
27,2019-07-04T17:33:49.000Z,35.7053333,-117.5038333,6.4,ci38443183,Ridgecrest Earthquake Sequence
27,2019-07-06T03:19:53.040Z,35.7695,-117.5993333,7.1,ci38457511,Ridgecrest Earthquake Sequence
```

### Station Metadata

Example filename:

```text
stations.csv
```

Required columns:

| Column | Description |
|---|---|
| `network` | Seismic network code |
| `station` | Station code |
| `location` | Location code |
| `channel` | Seismic channel code |
| `longitude` | Station longitude in degrees |
| `latitude` | Station latitude in degrees |

Additional metadata columns are permitted.

Station and location codes are treated as strings to preserve leading zeros.

## Methodology

### 1. Earthquake Group Center

For each earthquake group, a magnitude-weighted geographic center is calculated from the epicentral coordinates of all earthquakes within the group.

$$
\lambda_c =
\frac{\sum_{i=1}^{N_e} M_i \lambda_i}
{\sum_{i=1}^{N_e} M_i}
$$

$$
\phi_c =
\frac{\sum_{i=1}^{N_e} M_i \phi_i}
{\sum_{i=1}^{N_e} M_i}
$$

where:

- $N_e$ is the number of earthquakes in the group.
- $M_i$ is the magnitude of earthquake $i$.
- $\lambda_i$ and $\phi_i$ are the epicentral longitude and latitude.
- $\lambda_c$ and $\phi_c$ are the longitude and latitude of the group center.

The weighting uses earthquake magnitudes directly rather than seismic moments.

### 2. Observation Period

The observation period for each earthquake group is defined as:

$$
t_{\mathrm{start}} =
t_{\mathrm{earliest}} - \Delta t_{\mathrm{before}}
$$

$$
t_{\mathrm{end}} =
t_{\mathrm{latest}} + \Delta t_{\mathrm{after}}
$$

The default observation period extends from six calendar months before the earliest earthquake to six calendar months after the latest earthquake.

For example, an earthquake group containing events between July 4, 2019, and June 4, 2020, has the following observation period:

```text
Earliest earthquake : 2019-07-04
Latest earthquake   : 2020-06-04

Observation start   : 2019-01-04
Observation end     : 2020-12-04

Total duration      : 701 days
```

Both the start and end dates are included in the availability calculation.

### 3. Station Distance

The distance between each station and the earthquake group center is calculated using the WGS84 ellipsoid through `pyproj.Geod`.

Distances are reported in kilometers.

### 4. Individual Station Availability

Daily waveform availability is represented by a binary variable:

$$
a_i(t) =
\begin{cases}
1, & \text{if waveform data are available} \\
0, & \text{otherwise}
\end{cases}
$$

The temporal availability of station $i$ is calculated as:

$$
A_i =
\frac{100}{N_d}
\sum_{t=1}^{N_d} a_i(t)
$$

where $N_d$ is the total number of calendar days in the observation period.

Availability is evaluated independently for each fixed combination of:

```text
network.station.location.instrument
```

This avoids artificially increasing availability by combining different instruments or location codes across the observation period.

### 5. Channel Selection

The following instrument priority is used:

```python
CHANNEL_PRIORITY = [
    "HH", "BH", "EH", "SH", "DP", "EP", "HN"
]
```

For each station, only instruments satisfying the minimum availability requirement are considered.

Among qualifying streams, instrument priority is applied first, followed by temporal availability and location-code priority.

Only one station-location-instrument combination is retained for each unique network-station pair.

### 6. Station Selection

The station selection procedure consists of:

1. Calculating distances from all candidate stations to the earthquake group center.
2. Evaluating temporal waveform availability for each candidate stream.
3. Removing streams below the minimum availability threshold.
4. Selecting the preferred qualifying instrument and location for each station.
5. Sorting qualifying stations by increasing distance.
6. Selecting the nearest requested number of stations.

The default selection criteria are:

```text
Number of stations   : 10
Minimum availability : 60%
Months before        : 6
Months after         : 6
```

If fewer than 10 stations satisfy the selection criteria, all qualifying stations are retained.

### 7. Station-Pair Availability

For ambient-noise cross-correlation, the simultaneous availability of two stations is calculated as:

$$
A_{ij} =
\frac{100}{N_d}
\sum_{t=1}^{N_d} a_i(t)a_j(t)
$$

For a binary daily availability matrix $\mathbf{B}$ with dimensions $N_d \times N_s$, the station-pair availability matrix is calculated as:

$$
\mathbf{P} =
\frac{100}{N_d}
\mathbf{B}^{T}\mathbf{B}
$$

where:

- $N_d$ is the number of observation days.
- $N_s$ is the number of selected stations.
- $\mathbf{B}$ is the binary daily availability matrix.
- $\mathbf{P}$ is the simultaneous station-pair availability matrix.

The diagonal elements represent individual station availability, while the off-diagonal elements represent simultaneous availability between two stations.

For 10 selected stations, the resulting matrix has dimensions of 10 × 10, corresponding to 45 unique cross-correlation pairs and 10 autocorrelation pairs.

Individual station availability does not necessarily guarantee sufficient station-pair availability.

The theoretical lower bound is:

$$
A_{ij} \geq \max(0, A_i + A_j - 100)
$$

For example, two stations with 60% individual availability may have only 20% simultaneous availability.

---

## 1. Station Selection and Availability Analysis

### Script

```text
search_nearby_available_stations.py
```

### Basic Usage

Specify the earthquake catalog and station metadata paths:

```bash
python search_nearby_available_stations.py \
    --stations_csv /path/to/stations.csv \
    --eq_csv /path/to/Cal_EQ_M5up.csv
```

### Process a Specific Earthquake Group

```bash
python search_nearby_available_stations.py \
    --stations_csv /path/to/stations.csv \
    --eq_csv /path/to/Cal_EQ_M5up.csv \
    --groups 27
```

### Process Multiple Earthquake Groups

```bash
python search_nearby_available_stations.py \
    --groups 6 17 22 27
```

### Customize Station Selection Criteria

```bash
python search_nearby_available_stations.py \
    --groups 27 \
    --n_stations 15 \
    --min_availability 0.80 \
    --max_distance 100
```

This example selects up to 15 stations within 100 km of the earthquake group center, requiring at least 80% daily waveform availability.

### Customize the Observation Period

```bash
python search_nearby_available_stations.py \
    --groups 27 \
    --months_before 12 \
    --months_after 12
```

This example extends the observation period to 12 months before the earliest earthquake and 12 months after the latest earthquake.

### Component Selection

Three component-selection modes are supported:

| Mode | Requirement |
|---|---|
| `any` | At least one valid waveform component is available. |
| `vertical` | Component Z or 3 is available. |
| `three` | Complete ENZ or 123 components are available. |

For vertical-component analysis:

```bash
python search_nearby_available_stations.py \
    --groups 27 \
    --component_mode vertical
```

For three-component analysis:

```bash
python search_nearby_available_stations.py \
    --groups 27 \
    --component_mode three
```

### Exclude Future Dates

```bash
python search_nearby_available_stations.py \
    --clip_to_today
```

This option truncates observation periods to the latest completed UTC day.

Without this option, future dates remain part of the requested observation period and are counted as unavailable.

### Refresh Cached Availability

```bash
python search_nearby_available_stations.py \
    --groups 27 \
    --refresh_cache
```

### Display Availability Figures

```bash
python search_nearby_available_stations.py \
    --groups 27 \
    --show_plot
```

### Command-Line Arguments

| Argument | Default | Description |
|---|---|---|
| `--stations_csv` | Script-defined path | Station metadata CSV file |
| `--eq_csv` | Script-defined path | Earthquake catalog CSV file |
| `--max_group` | `90` | Maximum earthquake group identifier |
| `--groups` | `None` | Specific earthquake groups to process |
| `--n_stations` | `10` | Number of nearest qualifying stations |
| `--min_availability` | `0.60` | Minimum individual availability |
| `--months_before` | `6` | Months before the earliest earthquake |
| `--months_after` | `6` | Months after the latest earthquake |
| `--max_distance` | `None` | Maximum station distance in kilometers |
| `--component_mode` | `any` | Component availability requirement |
| `--project` | `M5eq` | Project identifier |
| `--output_dir` | `output_availability` | Output directory |
| `--cache_dir` | `cache_aws_availability` | AWS availability cache directory |
| `--refresh_cache` | `False` | Force AWS rescanning |
| `--clip_to_today` | `False` | Exclude future and incomplete UTC days |
| `--max_retries` | `3` | Maximum scanning attempts per archive |
| `--show_plot` | `False` | Display generated figures |

Use the following command to display all available arguments:

```bash
python search_nearby_available_stations.py --help
```

### Output Files

For earthquake Group 27:

```text
output_availability/
├── local_station_list_M5eq_27.txt
├── station_availability_M5eq_27.csv
├── station_candidates_M5eq_27.csv
├── daily_availability_M5eq_27.csv
├── earthquake_events_M5eq_27.csv
├── availability_M5eq_27.png
└── group_summary_M5eq.csv
```

| Output File | Description |
|---|---|
| `local_station_list_*.txt` | Selected station list for subsequent waveform processing |
| `station_availability_*.csv` | Detailed availability and metadata of selected stations |
| `station_candidates_*.csv` | Availability statistics for all candidate streams |
| `daily_availability_*.csv` | Binary daily availability matrix |
| `earthquake_events_*.csv` | Earthquake origin times, magnitudes, IDs, and names |
| `availability_*.png` | Individual station availability visualization |
| `group_summary_*.csv` | Summary statistics for processed earthquake groups |

### Local Station List

The local station list is compatible with subsequent waveform preprocessing workflows that select stations by network and station codes.

Example output (illustrative distances):

```csv
project,network,station,distance
M5eq,BK,MILL,5.234
M5eq,BK,THOM,7.512
M5eq,BK,UKON,9.316
M5eq,GM,AF01,12.854
M5eq,NC,KBL,14.327
M5eq,NC,KFB,18.512
M5eq,NP,1581,21.734
M5eq,NP,1582,24.516
M5eq,NP,1586,28.417
M5eq,TA,N02C,35.723
```

The distance column is expressed in kilometers.

### Daily Availability Matrix

Example:

```csv
date,CI.CLC..HH,CI.WRC2..HH,CI.SLA..BH
2019-01-04,1,1,0
2019-01-05,1,1,1
2019-01-06,1,0,1
2019-01-07,0,1,1
2019-01-08,1,1,1
```

Each row represents a UTC day, and each column represents a fixed station-location-instrument combination.

- `1`: Waveform data are available.
- `0`: Waveform data are unavailable or the day has not yet occurred.

### Individual Station Availability Visualization

The generated figure displays:

- **Horizontal axis:** Observation date in UTC.
- **Vertical axis:** Selected stations sorted by increasing distance.
- **Blue bars:** Available waveform data.
- **Gray bars:** Unavailable waveform data.
- **Red dashed lines:** Earthquake occurrence times.
- **Orange shading:** Future or incomplete UTC days, if applicable.

Station labels follow the format:

```text
network.station.instrument (distance, availability)
```

For example:

```text
CI.CLC.HH (5.2 km, 96.3%)
```

---

## 2. Station-Pair Availability Analysis

### Script

```text
plot_station_pair_availability.py
```

This script uses the daily availability matrices generated by `search_nearby_available_stations.py`.

No additional AWS scanning or waveform downloading is required.

### Process All Earthquake Groups

```bash
python plot_station_pair_availability.py
```

### Process a Specific Earthquake Group

```bash
python plot_station_pair_availability.py \
    --groups 27
```

### Process Multiple Earthquake Groups

```bash
python plot_station_pair_availability.py \
    --groups 6 17 22 27
```

### Include Station Distances in Axis Labels

```bash
python plot_station_pair_availability.py \
    --groups 27 \
    --show_distance \
    --show_plot
```

### Customize the Color Scale

```bash
python plot_station_pair_availability.py \
    --groups 27 \
    --vmin 40 \
    --vmax 100 \
    --cmap viridis \
    --show_plot
```

A consistent color scale from 0% to 100% is recommended when comparing availability matrices across multiple earthquake groups.

### Specify Input and Output Directories

```bash
python plot_station_pair_availability.py \
    --input_dir output_availability \
    --output_dir output_availability/pair_availability
```

### Command-Line Arguments

| Argument | Default | Description |
|---|---|---|
| `--input_dir` | `output_availability` | Directory containing daily availability matrices |
| `--output_dir` | `None` | Output directory; defaults to `pair_availability` within the input directory |
| `--project` | `M5eq` | Project identifier |
| `--groups` | `None` | Specific earthquake groups to process |
| `--vmin` | `0` | Minimum color scale value |
| `--vmax` | `100` | Maximum color scale value |
| `--cmap` | `viridis` | Matplotlib colormap |
| `--show_distance` | `False` | Include station distances in axis labels |
| `--show_plot` | `False` | Display generated figures |

Use the following command to display all available arguments:

```bash
python plot_station_pair_availability.py --help
```

### Output Files

```text
output_availability/
└── pair_availability/
    ├── pair_availability_M5eq_27.csv
    ├── pair_available_days_M5eq_27.csv
    └── pair_availability_M5eq_27.png
```

| Output File | Description |
|---|---|
| `pair_availability_*.csv` | Simultaneous station-pair availability in percent |
| `pair_available_days_*.csv` | Number of overlapping available days |
| `pair_availability_*.png` | Station-pair availability heatmap |

### Station-Pair Availability Matrix

The generated heatmap displays simultaneous waveform availability for every combination of selected stations.

- Both axes represent selected seismic stations.
- Stations retain their original ordering by distance from the earthquake group center.
- Each cell represents the percentage of days with simultaneous waveform availability.
- Diagonal elements represent individual station availability.
- Off-diagonal elements represent station-pair availability.
- The matrix is symmetric.

The script also reports:

- Number of unique cross-correlation station pairs.
- Minimum station-pair availability.
- Maximum station-pair availability.
- Mean station-pair availability.
- Median station-pair availability.
- Number of station pairs satisfying 60% simultaneous availability.

---

## AWS Availability Cache

Scanning multiple years of continuous waveform archives can require a considerable number of AWS S3 listing requests.

To reduce redundant scanning, waveform availability metadata are cached locally for each UTC day.

```text
cache_aws_availability/
├── 2019/
│   ├── availability_2019_001.csv.gz
│   ├── availability_2019_002.csv.gz
│   └── ...
├── 2020/
│   ├── availability_2020_001.csv.gz
│   └── ...
└── ...
```

Each daily cache contains:

```text
network,station,location,instrument,component
```

The cache mechanism provides the following benefits:

- Each unique observation date is scanned only once per run.
- Overlapping observation periods share cached daily results.
- Interrupted scanning can be resumed using previously generated caches.
- Station selection criteria can be modified without rescanning AWS.
- Different component-selection modes can reuse the same cached waveform metadata.
- Cached files are compressed to reduce storage requirements.

Changing the following arguments does not require rescanning previously cached dates:

```text
--n_stations
--min_availability
--max_distance
--component_mode
```

Use `--refresh_cache` to rebuild cached availability when archive contents or waveform filename parsing logic have changed.

## Example Workflow

### Step 1: Select Nearby Stations

```bash
python search_nearby_available_stations.py \
    --stations_csv /path/to/stations.csv \
    --eq_csv /path/to/Cal_EQ_M5up.csv \
    --groups 27 \
    --n_stations 10 \
    --min_availability 0.60 \
    --months_before 6 \
    --months_after 6 \
    --component_mode any
```

### Step 2: Evaluate Station-Pair Availability

```bash
python plot_station_pair_availability.py \
    --groups 27 \
    --show_distance
```

### Step 3: Inspect the Results

Examine the following outputs:

```text
output_availability/availability_M5eq_27.png

output_availability/pair_availability/pair_availability_M5eq_27.png
```

### Step 4: Adjust Station Selection Criteria

If the simultaneous availability of station pairs is insufficient, increase the minimum individual availability threshold:

```bash
python search_nearby_available_stations.py \
    --groups 27 \
    --n_stations 10 \
    --min_availability 0.80
```

Regenerate the station-pair availability matrix:

```bash
python plot_station_pair_availability.py \
    --groups 27 \
    --show_distance
```

Previously cached AWS availability metadata will be reused.

## Scientific Applications

This toolkit can support:

- Ambient-noise seismic interferometry.
- Seismic velocity change (dv/v) monitoring.
- Coseismic and postseismic velocity change analysis.
- Long-term seismic velocity monitoring.
- Earthquake sequence analysis.
- Seismic network coverage assessment.
- Station-pair selection for cross-correlation.
- Evaluation of temporal waveform coverage before large-scale data processing.

## Limitations

- Daily waveform availability is determined from the existence of archived waveform files, not the actual completeness of waveform samples.
- The presence of a daily waveform file does not necessarily indicate 24 hours of continuous recording.
- Simultaneous daily availability does not guarantee simultaneous waveform coverage within individual days.
- Availability is restricted to waveform files accessible through the NCEDC and SCEDC AWS archives.
- Station metadata must contain the corresponding network, station, location, and instrument information.
- Instrument response changes and station metadata epochs are not explicitly evaluated.
- The station-selection algorithm prioritizes individual station availability and distance rather than directly optimizing simultaneous station-pair availability.
- The local station list does not specify instrument or location codes. Use the detailed station availability CSV when subsequent waveform processing requires the exact selected streams.
- Future dates are counted as unavailable unless `--clip_to_today` is specified.
- Recent cached availability may become outdated as additional waveform files are archived.

For quantitative waveform completeness analysis, individual miniSEED files must be inspected to evaluate data gaps, recording duration, and overlapping waveform samples.

## Acknowledgments

Continuous seismic waveform data are provided by:

- [Northern California Earthquake Data Center (NCEDC)](https://www.ncedc.org/)
- [Southern California Earthquake Data Center (SCEDC)](https://scedc.caltech.edu/)

The availability scanning workflow uses the existing waveform scanning utilities associated with the [CCTorch](https://github.com/AI4EPS/CCTorch) ambient-noise processing workflow.

## Author

Chris Ding-Jyun Lin

Berkeley Seismological Laboratory  
University of California, Berkeley
