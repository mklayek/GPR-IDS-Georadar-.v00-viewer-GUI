# GPR Viewer Application (v00readerV2.py)
@Mrinal Kanti Layek @layek.mk@gmail.com
## Summary of Fixes and Enhancements

This document summarizes the fixes and enhancements made to the GPR viewer application.

---

## 1. SciPy/PyHHT Compatibility Fix

### Problem
```
ImportError: cannot import name 'angle' from 'scipy'
```
The `pyhht` library (v0.1.0) attempts to import `scipy.angle`, which was removed in SciPy 1.12+ and moved to `numpy.angle`.

### Solution
Added a compatibility patch at the top of the file (before importing pyhht):

```python
import scipy
if not hasattr(scipy, 'angle'):
    scipy.angle = np.angle

from pyhht.emd import EMD
```

### Location
Lines 14-23 in `v00readerV2.py`

---

## 2. Decluttering Modules (MS, SVD, RNMF)

### Description
Added three GPR clutter removal methods based on the paper:
> Ge et al. 2024, IEEE TGRS - "Wavelet-GAN: A GPR Noise and Clutter Removal Method Based on Small Real Datasets"

### New GUI Buttons
Three new buttons added to the interface (column 15):
- **MS** - Mean Subtraction
- **SVD** - Singular Value Decomposition
- **RNMF** - Robust Non-negative Matrix Factorization

### Method Details

#### 2.1 Mean Subtraction (MS)
- **Function**: `ms_declutter_dialog()`, `_apply_mean_subtraction()`
- **Algorithm**: Subtracts the mean trace from all traces
- **Use Case**: Removes horizontal clutter (direct wave, ringing noise with strict horizontal distribution)
- **Parameters**: None (one-click operation)

#### 2.2 SVD Declutter
- **Function**: `svd_declutter_dialog()`, `_apply_svd_declutter()`
- **Algorithm**: Uses Singular Value Decomposition to separate clutter from signal
- **Use Case**: Removes first N singular value components which typically capture horizontal clutter
- **Parameters**:
  - Components to remove (default: 1, range: 1-20)

#### 2.3 RNMF Declutter
- **Function**: `rnmf_declutter_dialog()`, `_apply_rnmf_declutter()`
- **Algorithm**: Robust Non-negative Matrix Factorization
- **Use Case**: Separates low-rank clutter from sparse target responses
- **Parameters**:
  - Number of components/rank (default: 5)
  - Max iterations (default: 200)
  - Sparsity weight alpha (default: 0.1)
- **Note**: Includes progress bar during processing

### Key Features
- Original raw data preserved (all processing on copies)
- Each method adds process tag to history (MS, SVD-N, RNMF-N)
- Reset button restores original data
- Full backward compatibility with existing codebase

---

## 3. Predictive Deconvolution Fix

### Problem
The original deconvolution was removing almost all the signal:
- The prediction filter was predicting the entire signal (not just ringing)
- Subtracting prediction left near-zero residuals
- Only the top portion of data was visible; everything below was flat gray

### Solution
Complete rewrite of `predictive_deconvolution()` with proper RADAN-style implementation:

#### Key Changes

1. **Proper Prediction-Error Filter (PEF)**:
   ```python
   # PEF = [1, 0, ..., 0, -f0, -f1, ..., -fn]
   pef = np.zeros(lag + n)
   pef[0] = 1.0  # Unit spike preserves signal
   pef[lag:lag + n] = -f  # Negative filter removes predictable ringing
   ```

2. **Amplitude Preservation**:
   ```python
   # Normalize output to match input amplitude
   filtered = filtered * (trace_std / filtered_std)
   ```

3. **Better Autocorrelation**:
   - Uses unbiased autocorrelation estimate (divides by overlap count)
   - Better numerical stability

4. **Improved Regularization**:
   - Adds prewhitening to both autocorr[0] and the diagonal of R matrix
   - Prevents singular matrix issues

#### Updated Default Parameters
| Parameter | Old Value | New Value |
|-----------|-----------|-----------|
| Prediction lag | 8 | 4 |
| Prewhitening | 0.08 | 0.1 |
| Overall gain | 4.0 | 1.0 |
| Start sample | 60 | 0 |

### Location
- Function: `predictive_deconvolution()` in `GPR2DLoader` class
- Dialog: `deconvolution_dialog()` in `GPR2DViewer` class

---

## 4. Wiggle Plot Enhancement (RADAN7-Style)

### Problem
Basic wiggle implementation lacked features found in commercial software like RADAN7.

### Solution
Complete rewrite with professional-grade features:

#### New Features

1. **Parameter Dialog** (`plot_wiggle()`):
   - Interactive settings before plotting
   - Real-time parameter adjustment

2. **Trace Decimation**:
   - `trace_skip` parameter (1=all, 2=every 2nd, etc.)
   - Auto-adjusts for large datasets (default: n_traces // 200)

3. **Variable Area Fill Modes**:
   - `positive` - Standard VA (fill positive peaks)
   - `negative` - Fill negative peaks
   - `both` - Fill both with different colors
   - `none` - Wiggle lines only

4. **Color Options**:
   - Positive fill color (black, blue, red, gray, darkblue)
   - Negative fill color (white, red, blue, gray, lightgray)
   - Background color (white, lightgray, beige, black)

5. **Display Controls**:
   - Amplitude scale factor
   - Clip percentage (clips outliers)
   - Line width control
   - Show/hide wiggle lines
   - Fill opacity (0-1)

6. **Professional Rendering**:
   - 99th percentile normalization (avoids outlier distortion)
   - Proper trace spacing calculation
   - Depth grid lines
   - Automatic axis scaling

#### Parameters
| Parameter | Default | Description |
|-----------|---------|-------------|
| Trace skip | auto | Plot every Nth trace |
| Amplitude scale | 1.0 | Scale factor for amplitudes |
| Clip (%) | 100 | Clip at % of max amplitude |
| Fill mode | positive | Which peaks to fill |
| Positive color | black | Fill color for positive |
| Negative color | white | Fill color for negative |
| Line width | 0.5 | Wiggle line thickness |
| Show lines | True | Display wiggle traces |
| Fill opacity | 0.85 | Fill transparency |
| Background | white | Plot background color |

### Location
- Dialog: `plot_wiggle()` method
- Renderer: `_render_wiggle()` method

---

## Dependencies

Required Python packages:
```
numpy
scipy
matplotlib
tkinter
pandas
pyproj
geopandas
shapely
contextily
scikit-learn
pyhht
pywt
opencv-python (cv2)
scikit-image
folium (optional)
```

### Installation
```bash
pip install numpy scipy matplotlib pandas pyproj geopandas shapely contextily scikit-learn pyhht pywt opencv-python scikit-image folium
```

---

## Usage

Run the application:
```bash
python v00readerV2.py
```

### Workflow
1. **Load Data**: Use file browser to load .v00, .d00, or .dt files
2. **Apply Processing**: Use toolbar buttons for various processing options
3. **Declutter**: Use MS, SVD, or RNMF buttons for clutter removal
4. **Deconvolution**: Click "Deconvolution" button to remove ringing
5. **Visualization**: Switch between image, wiggle, and other plot modes
6. **Reset**: Click "Reset" to restore original data

---

## File Structure

```
v00readerV2.py
├── GPR2DLoader class
│   ├── Data loading (v00, d00, dt, HDR, GEOX)
│   ├── predictive_deconvolution()  [FIXED]
│   ├── Processing methods
│   └── Data management
│
└── GPR2DViewer class
    ├── GUI setup
    ├── Plot functions
    │   ├── plot_gpr() - Image display
    │   ├── plot_wiggle() - Wiggle dialog [ENHANCED]
    │   └── _render_wiggle() - Wiggle renderer [NEW]
    ├── Decluttering modules [NEW]
    │   ├── ms_declutter_dialog()
    │   ├── _apply_mean_subtraction()
    │   ├── svd_declutter_dialog()
    │   ├── _apply_svd_declutter()
    │   ├── rnmf_declutter_dialog()
    │   └── _apply_rnmf_declutter()
    ├── GPS Location Search [NEW]
    │   ├── gps_location_search_dialog()
    │   ├── _search_profiles_by_gps()
    │   ├── _load_geo_file_for_search()
    │   └── _haversine_distance()
    └── deconvolution_dialog() [FIXED defaults]
```

---

---

## 6. Plot All Profiles in Folders

### Description
Plot all GPR profiles from multiple folders on a single interactive map with Google Earth satellite imagery.

### New GUI Button
- **Plot All Profiles** (purple button, row 1 column 16)

### Features

1. **Multi-Folder Support**
   - Select 1 main folder (required)
   - Add up to 3 additional folders (optional)
   - Each folder's profiles plotted in different color

2. **Color Customization**
   - Default colors: yellow, cyan, magenta, lime
   - Choose from: yellow, cyan, magenta, lime, red, blue, orange, white, green

3. **Marker Point**
   - Input Lat/Lon coordinates
   - Adds a star marker on the map
   - Custom label support

4. **Options**
   - Include/exclude subfolders
   - Show/hide profile labels
   - Adjustable line weight (1-10)

5. **Interactive Map**
   - Opens in web browser
   - ESRI World Imagery (satellite) basemap
   - Zoom, pan, hover for profile names
   - Auto-generated legend

### Dialog Layout
```
┌─────────────────────────────────────────────────────┐
│     Plot All GPR Profiles on Map                     │
├─────────────────────────────────────────────────────┤
│ Data Folders (up to 4)                               │
│ ┌─────────────────────────────────────────────────┐ │
│ │ Main Folder: [______________] [Browse] Color:[▼]│ │
│ │ Folder 2:    [______________] [Browse] Color:[▼]│ │
│ │ Folder 3:    [______________] [Browse] Color:[▼]│ │
│ │ Folder 4:    [______________] [Browse] Color:[▼]│ │
│ └─────────────────────────────────────────────────┘ │
│                                                      │
│ Optional: Add Marker Point                           │
│ ┌─────────────────────────────────────────────────┐ │
│ │ Latitude: [_______] Longitude: [_______]        │ │
│ │ Label: [Target___]                              │ │
│ └─────────────────────────────────────────────────┘ │
│                                                      │
│ Options                                              │
│ [✓] Include subfolders  [ ] Show profile labels     │
│ Line weight: [3]                                     │
│                                                      │
│ [████████████████] 100%                              │
│ Map opened in browser                                │
│                                                      │
│        [Plot Map]  [Close]                           │
└─────────────────────────────────────────────────────┘
```

### Output
- Interactive HTML map opens in default browser
- Legend shows folder colors
- Hover over profiles to see names
- Marker point with star icon

### Example Use Case
```
Main Folder (yellow):  z:\Survey_2024\Area_North
Folder 2 (cyan):       z:\Survey_2024\Area_South
Folder 3 (magenta):    z:\Survey_2025\Area_North
Marker: 37.5665, 126.9780 "Investigation Site"
```

---

## Version History

| Date | Changes |
|------|---------|
| 2026-01-29 | Added MS, SVD, RNMF decluttering modules |
| 2026-01-29 | Fixed pyhht/scipy compatibility issue |
| 2026-01-29 | Fixed predictive deconvolution (amplitude preservation) |
| 2026-01-29 | Enhanced wiggle plot (RADAN7-style features) |
| 2026-01-29 | Added GPS Location Search function |
| 2026-01-29 | Added Plot All Profiles in Folders feature |

---

## 5. GPS Location Search Function

### Description
Search GPR profiles by GPS coordinates within a data folder. Useful for finding which GPR line passes through a specific location.

### New GUI Button
- **GPS Search** (purple button, column 16) - Opens the GPS location search dialog

### Features

1. **Folder Selection**: Browse to any GPR data folder
2. **Coordinate Input**: Enter target Latitude/Longitude (WGS84)
3. **Search Radius**: Configurable radius in meters (default: 50m)
4. **Subfolder Search**: Option to include subfolders recursively
5. **Real-time Results**: Shows progress and findings as it searches
6. **Distance Calculation**: Uses Haversine formula for accurate geodetic distance

### Supported Files
- **GPR data**: `.v00`, `.V00`, `.d00`, `.D00`, `.dt`, `.DT`
- **GPS data** (priority order):
  - `.gec`, `.GEC` - GSSI GPS format (preferred)
  - `.geox`, `.GEOX` - GSSI local coordinates with GPS
  - `.geo`, `.GEO` - Generic geo format
  - `.gps`, `.GPS` - GPS log format
  - `.gpx`, `.GPX` - GPX XML format
  - `.csv`, `.CSV` - CSV with Lat/Lon columns

### Output Information
For each profile found:
- Latitude/Longitude range covered by the profile
- Distance from target coordinates to closest point on profile
- Match indication if within search radius

### Usage
1. Click **GPS Search** button
2. Browse to data folder (e.g., `z:\DATA1\GPRDATA\25_gprdata\03.GPR 현장자료\도로부\250515EMpro`)
3. Enter target Latitude and Longitude
4. Set search radius (default 50m)
5. Check "Include subfolders" if needed
6. Click **Search**

### Technical Details

#### Haversine Distance Formula
```python
R = 6371000  # Earth radius in meters
a = sin²(Δlat/2) + cos(lat1) × cos(lat2) × sin²(Δlon/2)
c = 2 × atan2(√a, √(1-a))
distance = R × c
```

#### Functions Added
| Function | Description |
|----------|-------------|
| `gps_location_search_dialog()` | Main dialog with inputs and results display |
| `_search_profiles_by_gps()` | Fast search using scandir + vectorized operations |
| `_fast_load_gps_coords()` | Optimized GPS file loader (all formats) |
| `_fast_min_distance()` | Vectorized Haversine distance calculation |

#### Performance Optimizations
- Uses `os.scandir()` for fast directory traversal
- Builds file index first, then processes
- Vectorized NumPy operations for distance calculation
- Reads files in bulk (not line-by-line)
- Only reports files with matching .v00/.d00/.dt data

### Example Output
```
Searching for profiles near:
  Latitude:  37.123456
  Longitude: 127.654321
  Radius:    50.0 m
------------------------------------------------------------

Found 15 GPR data file(s) to check...

  LA050001:
    Lat range: 37.120000 to 37.125000
    Lon range: 127.650000 to 127.660000
    Closest point: 23.5 m
    *** MATCH! Within 50m radius ***

  LA050002:
    Lat range: 37.130000 to 37.135000
    Lon range: 127.670000 to 127.680000
    Closest point: 1523.2 m

============================================================
FOUND 1 MATCHING PROFILE(S):

  >> z:\DATA1\GPRDATA\...\LA050001.V00
     Distance: 23.5 m
     Lat: 37.123456, Lon: 127.654321
```

---

## References

1. Ge et al. 2024, IEEE TGRS - "Wavelet-GAN: A GPR Noise and Clutter Removal Method Based on Small Real Datasets"
2. GSSI RADAN 7 User Manual
3. Yilmaz, O. (2001). Seismic Data Analysis (for deconvolution theory)
