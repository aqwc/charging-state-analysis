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
posi_og=ds["pos_ions"]

negp_og=negp_og.copy()
negi_og=negi_og.copy()
posi_og=posi_og.copy()

negp_og2=negp_og.dropna(dim="diameter", how="all")
negp=negp_og2.dropna(dim="time", how="all")

negi_og2=negi_og.dropna(dim="diameter", how="all")
negi=negi_og2.dropna(dim="time", how="all")

posi_og2=posi_og.dropna(dim="diameter", how="all")
posi=posi_og2.dropna(dim="time", how="all")

neg_p=negp.to_pandas()
neg_i=negi.to_pandas()
pos_i=posi.to_pandas()

common_index = neg_p.index.intersection(pos_i.index)

neg_p = neg_p.loc[common_index]
#neg_i = neg_i.loc[common_index]
pos_i = pos_i.loc[common_index]

neg_p.columns = neg_p.columns.astype(float)
neg_i.columns = neg_i.columns.astype(float)
pos_i.columns = pos_i.columns.astype(float)

neg_p.index = neg_p.index.tz_localize("UTC").tz_convert("Asia/Shanghai")
neg_i.index = neg_i.index.tz_localize("UTC").tz_convert("Asia/Shanghai")
pos_i.index = pos_i.index.tz_localize("UTC").tz_convert("Asia/Shanghai")


# Define the diameter ranges (m)
diameter_ranges = {
    #"3–5 nm": (3e-9, 5e-9),
    "5–7 nm": (5e-9, 7e-9),
    "7–22 nm": (7e-9, 22e-9)
}

# Calculate mean concentration for each diameter range
diurnal_cycles = {}

for label, (d_min, d_max) in diameter_ranges.items():

    # Select negative ions within the diameter range
    selected = neg_i.loc[
        :,
        (neg_i.columns >= d_min) & (neg_i.columns < d_max)
    ]

    # Calculate total concentration within the diameter range
    #concentration = selected.sum(axis=1, min_count=1)

    concentration = af.calc_conc(neg_i, d_min, d_max)
    concentration = concentration.iloc[:, 0]
    #threshold = concentration.quantile(0.9999)

    #concentration = concentration.where(
    #concentration <= threshold)

    # Calculate mean diurnal cycle (local Beijing time)
    diurnal_cycles[label] = concentration.groupby(
        concentration.index.hour
    ).mean()

# Convert results to DataFrame
diurnal_df = pd.DataFrame(diurnal_cycles)

# Plot
fig, ax = plt.subplots(figsize=(10, 6))

colors = {
    #"3–5 nm": "blue",
    "5–7 nm": "orange",
    "7–22 nm": "green"
}

for column in diurnal_df.columns:
    ax.plot(
        diurnal_df.index,
        diurnal_df[column],
        marker="o",
        linewidth=2,
        color=colors[column],
        label=column
    )

ax.set_xlabel("Hour of day (Beijing time)", fontsize=12)
ax.set_ylabel("Particle concentration (cm$^{-3}$)", fontsize=12)
ax.set_title("Mean diurnal cycle of negative particles", fontsize=14)

#ax.set_yscale("log")

ax.set_xticks(range(24))
ax.set_xlim(0, 23)

ax.grid(True, alpha=0.3)
ax.legend(title="Diameter range")

plt.tight_layout()
plt.savefig(
    "diurnal_cycle_ions.png",
    bbox_inches="tight",
    dpi=300
)