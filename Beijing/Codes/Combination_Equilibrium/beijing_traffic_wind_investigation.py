import xarray as xr
import numpy as np
import pandas as pd
import aerosol.functions as af
import matplotlib.pyplot as plt
import aerosol.plotting as ap
import aerosol.lab as al

import matplotlib
import matplotlib.cm as cm

if not hasattr(cm, "get_cmap"):
    cm.get_cmap = matplotlib.colormaps.get_cmap

ds = xr.open_dataset("/home/kivekia/Python/beijing_all.nc")

ds = ds.sortby('time')

negp_og=ds["neg_particles"]
negi_og=ds["neg_ions"]

negp_og=negp_og.copy()
negi_og=negi_og.copy()

negp_og2=negp_og.dropna(dim="diameter", how="all")
negp=negp_og2.dropna(dim="time", how="all")

negi_og2=negi_og.dropna(dim="diameter", how="all")
negi=negi_og2.dropna(dim="time", how="all")

neg_p=negp.to_pandas()
neg_i=negi.to_pandas()

common_index = neg_p.index.intersection(neg_i.index)

neg_p = neg_p.loc[common_index]
neg_i = neg_i.loc[common_index]

neg_p.columns = neg_p.columns.astype(float)
neg_i.columns = neg_i.columns.astype(float)

neg_p.index = neg_p.index.tz_localize("UTC").tz_convert("Asia/Shanghai")
neg_i.index = neg_i.index.tz_localize("UTC").tz_convert("Asia/Shanghai")

# Preserve the complete original NAIS particle distribution
neg_p_nais_original = neg_p.copy()

# Preserve the complete original NAIS particle distribution
neg_p_nais_original = neg_p.copy()
neg_i_1 = neg_i.copy()

# Open and sort the DMPS dataset
dmps_df = pd.read_excel("/home/kivekia/Python/DMPS_BUCT_to_D_concentration.xlsx",
                        index_col=0,
                        parse_dates=True)

# DMPS timestamps are already Beijing local time
dmps_df.index = pd.to_datetime(dmps_df.index)

if dmps_df.index.tz is None:
    dmps_df.index = dmps_df.index.tz_localize("Asia/Shanghai")

dmps_df = dmps_df[
    ~dmps_df.index.duplicated(keep="first")]

dmps_df = dmps_df.sort_index()

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Convert NAIS particle and ion distributions
nais_particles_dN = af.dndlogdp2dn(
    neg_p_nais_original.sort_index(axis=1)
)

nais_ions_dN = af.dndlogdp2dn(
    neg_i.sort_index(axis=1)
)

# Convert DMPS distribution
dmps_dN = af.dndlogdp2dn(
    dmps_df.sort_index(axis=1)
)

# --------------------------------------------------
# Interpolate DMPS in time to NAIS timestamps
# --------------------------------------------------

dmps_dN_10min = dmps_dN.reindex(
    nais_particles_dN.index.union(dmps_dN.index)
).sort_index()

dmps_dN_10min = dmps_dN_10min.interpolate(
    method="time",
    limit_area="inside"
)

dmps_dN_10min = dmps_dN_10min.reindex(
    nais_particles_dN.index
)

# --------------------------------------------------
# Interpolate DMPS onto the NAIS diameter grid
# --------------------------------------------------

# NAIS diameter grid (metres)
nais_dp = nais_particles_dN.columns.to_numpy(dtype=float)

# DMPS diameter grid (nm)
dmps_dp = dmps_dN_10min.columns.to_numpy(dtype=float)

# Start with NAIS particle distribution in dN
combined_dN = nais_particles_dN.copy()

# Select NAIS diameters between 10 and 40 nm
dmps_mask = (
    (nais_dp >= 10e-9) &
    (nais_dp <= 40e-9)
)

# Interpolate DMPS dN onto the NAIS diameter grid
for timestamp in nais_particles_dN.index:

    values = dmps_dN_10min.loc[timestamp].to_numpy(dtype=float)

    valid = (
        np.isfinite(values) &
        np.isfinite(dmps_dp) &
        (dmps_dp > 0)
    )

    if valid.sum() < 2:
        combined_dN.loc[timestamp, nais_dp[dmps_mask]] = np.nan
        continue

    combined_dN.loc[timestamp, nais_dp[dmps_mask]] = np.interp(
        np.log10(nais_dp[dmps_mask] * 1e9),
        np.log10(dmps_dp[valid]),
        values[valid],
        left=np.nan,
        right=np.nan
    )

# Use the combined particle distribution and converted NAIS ions
neg_p = combined_dN.copy()
neg_i = nais_ions_dN.copy()

# Remove negative concentrations
neg_i[neg_i < 0] = np.nan
neg_p[neg_p < 0] = np.nan

del dmps_dN_10min
del dmps_dN

# Particle and ion concentrations on identical NAIS diameters
neg_p_charge = neg_p.copy()
neg_i_charge = neg_i.copy()

neg_i_charge[neg_i_charge < 0] = np.nan
neg_p_charge[neg_p_charge < 0] = np.nan

concentrations = af.calc_conc_interp(neg_p_nais_original, 4e-9, 6e-9).squeeze()

start = "2020-10-01 00:00:00"
end = "2022-06-29 23:59:59"
concentrations = concentrations.loc[start:end]

dk = xr.open_dataset("/home/kivekia/Python/wind_data.grib", engine="cfgrib")

# Calculate wind direction from ERA5 u10 and v10
u = dk["u10"].sel(
    latitude=40.0,
    longitude=116.3,
    method="nearest"
).to_pandas()

v = dk["v10"].sel(
    latitude=40.0,
    longitude=116.3,
    method="nearest"
).to_pandas()

wind_direction = (270 - np.degrees(np.arctan2(v, u))) % 360

wind = pd.DataFrame(
    {"wind_direction": wind_direction}
)

# Convert timestamps to Beijing local time
wind.index = pd.to_datetime(wind.index)

if wind.index.tz is None:
    wind.index = wind.index.tz_localize("UTC")

wind.index = wind.index.tz_convert("Asia/Shanghai")

# --------------------------------------------------
# Interpolate wind direction to NAIS 10-minute timestamps
# --------------------------------------------------

# Convert wind direction into u/v-like directional components
wind_rad = np.deg2rad(wind["wind_direction"])

wind_components = pd.DataFrame(
    {
        "sin": np.sin(wind_rad),
        "cos": np.cos(wind_rad)
    },
    index=wind.index
)

# Interpolate components to NAIS timestamps
wind_components_10min = wind_components.reindex(
    wind_components.index.union(neg_p_nais_original.index)
).sort_index()

wind_components_10min = wind_components_10min.interpolate(
    method="time",
    limit_area="inside"
)

wind_components_10min = wind_components_10min.reindex(
    neg_p_nais_original.index
)

# Reconstruct wind direction
wind_direction_10min = (
    np.degrees(
        np.arctan2(
            wind_components_10min["sin"],
            wind_components_10min["cos"]
        )
    ) + 360
) % 360

# --------------------------------------------------
# Select wind directions between 45 and 225 degrees
# --------------------------------------------------

wind_mask = (
    (wind_direction_10min >= 45) &
    (wind_direction_10min <= 225)
)

# Apply wind filter to concentrations
concentrations_wind = concentrations.where(wind_mask)

# Print statistics
print("Total 10-minute observations:", len(concentrations_wind))
print("Observations with wind direction 45–225:",
      wind_mask.sum())

print(
    "Wind direction range:",
    wind_direction_10min.loc[wind_mask].min(),
    "-",
    wind_direction_10min.loc[wind_mask].max()
)

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(
    concentrations_wind.index,
    concentrations_wind,
    linewidth=0.8,
    color="blue",
    label="N (4–6 nm), wind 45–225°"
)

ax.set_xlabel("Time (Beijing time)")
ax.set_ylabel("Particle concentration (cm$^{-3}$)")

ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))

ax.legend()
ax.set_title("Beijing: 4–6 nm concentration, wind direction 45–225°")

fig.autofmt_xdate()
plt.tight_layout()
plt.savefig("concentration_wind_traffic", bbox_inches='tight', dpi=300)