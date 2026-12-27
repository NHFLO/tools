"""Represent PWN infiltration ponds as a MODFLOW river package."""

import logging
import os

import flopy
import geopandas as gpd
import nlmod
import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)


def get_oppervlakte_pwn_shapes(data_path_panden):
    """Get oppervlakte shapes for PWN area.

    Serves as input to

    Parameters
    ----------
    data_path_panden : str
        Path to the panden data.

    Returns
    -------
    gpd.GeoDataFrame
        GeoDataFrame with oppervlakte shapes.
    """
    panden_shp = gpd.read_file(os.path.join(data_path_panden, "Panden_ICAS_IKIEF.shp"))
    panden_shp["geometry"] = panden_shp.make_valid()  # fix geometry
    panden_shp["c"] = 1.0  # bodemweerstand
    panden_shp["stage"] = np.nan
    panden_shp.loc[panden_shp.Naam.str.contains("ICAS"), "stage"] = 2.8  # mNAP
    panden_shp.loc[panden_shp.Naam.str.contains("IKIEF"), "stage"] = 5.8  # mNAP
    # Only the ICAS and IKIEF infiltration panden get a stage; drop any other features (e.g. a
    # "VIJVER" pond) that carry neither name, so they are not modelled as infiltration panden.
    unassigned = panden_shp["stage"].isna()
    if unassigned.any():
        dropped = sorted(panden_shp.loc[unassigned, "Naam"].astype(str).unique())
        logger.warning(
            "Dropping %d pand(en) with a Naam matching neither 'ICAS' nor 'IKIEF': %s",
            int(unassigned.sum()),
            dropped,
        )
        panden_shp = panden_shp[~unassigned]
    panden_shp["rbot"] = panden_shp["stage"] - 2.0
    return panden_shp


def riv_from_oppervlakte_pwn(ds, gwf, data_path_panden):
    """Create RIV package from oppervlakte shapes for PWN area.

    Parameters
    ----------
    ds : xarray.Dataset
        dataset with model data.
    gwf : flopy ModflowGwf
        groundwaterflow object.
    data_path_panden : str
        Path to the panden data.

    Returns
    -------
    flopy.mf6.ModflowGwfriv or None
        RIV package, or None when no data intersects the model extent. As a side effect
        ``ds['panden_coverage']`` is set: the panden-covered fraction of each cell, used by
        :func:`nhflotools.lakes.recharge_pond_mask` for the fractional recharge mask.

    Raises
    ------
    ValueError
        If this function has already attached a panden RIV package to the same in-memory
        model. Build a fresh model before adding the ponds again.
    """
    panden_shp = get_oppervlakte_pwn_shapes(data_path_panden=data_path_panden)
    rivdata = nlmod.grid.gdf_to_grid(panden_shp, ds)
    if rivdata.empty:
        logger.warning("No RIV data found within the provided extent.")
        return None

    if any(getattr(pkg, "nhflotools_panden", False) for pkg in gwf.packagelist):
        msg = "This model already has a panden RIV package. Adding another could double the pond conductance."
        raise ValueError(msg)

    piece_area = rivdata.groupby("cellid")["area"].sum()
    coverage = xr.zeros_like(ds["area"], dtype=float)
    coverage.loc[{"icell2d": piece_area.index.to_numpy()}] = (
        piece_area.to_numpy() / ds["area"].sel(icell2d=piece_area.index.to_numpy()).to_numpy()
    ).clip(max=1.0)
    ds["panden_coverage"] = coverage

    rivdata["cond"] = rivdata["area"] / rivdata["c"]
    agg = nlmod.grid.aggregate_vector_per_cell(
        rivdata,
        fields_methods={
            "stage": "area_weighted",
            "cond": "sum",
            "rbot": "min",
            "Naam": "first",
        },
    )
    agg["aux"] = 0.0
    agg.rename(columns={"Naam": "boundname"}, inplace=True)

    riv_spd = nlmod.gwf.build_spd(agg, "RIV", ds, layer_method="lay_of_rbot")

    riv = flopy.mf6.ModflowGwfriv(
        gwf,
        auxiliary="CONCENTRATION",
        boundnames=True,
        stress_period_data={0: riv_spd},
        save_flows=True,
    )
    # Mark only this package. Other RIVs can coexist, and FloPy assigns a new name on each call.
    riv.nhflotools_panden = True
    # Register with SSM so the RIV CONCENTRATION aux is used as the source concentration.
    if ds.transport:
        ssm_sources = list(ds.attrs.get("ssm_sources", []))
        if riv.package_name not in ssm_sources:
            ds.attrs["ssm_sources"] = [*ssm_sources, riv.package_name]
    return riv
