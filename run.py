import os
import datetime
from typing import List

import ee
import streamlit as st

# Configuration (override with env vars if needed)
PROJECT_ID = os.environ.get("EE_PROJECT_ID", "python-projects-438008")
AOI_ASSET_ID = os.environ.get(
    "EE_AOI_ASSET_ID", "projects/hasarpartners2024/assets/Nyerseg"
)
DATA_YEAR = int(os.environ.get("EE_YEAR", "2024"))

# Display settings
SCALE_DATA = 5560  # ~5.56 km native CHIRPS resolution
DEFAULT_DIM_PX = 1200  # thumbnail width in pixels; higher = sharper
ANALYSIS_SCALE = SCALE_DATA  # scale used for statistics
MIN_MM = 0
MAX_MM = 400  # adjust if your climate has heavier totals
PALETTE = ["#0B2C6F", "#1E88E5", "#43A047", "#FDD835", "#FB8C00", "#E53935"]


def init_ee():
    """Initialize the Earth Engine client with the configured project."""
    ee.Initialize(project=PROJECT_ID)


def load_aoi(asset_id: str) -> ee.geometry.Geometry:
    """
    Return a geometry for the AOI asset.
    Supports FeatureCollection/Table and Image assets.
    """
    info = ee.data.getAsset(asset_id)
    if not info:
        raise ValueError(f"Asset not found: {asset_id}")

    asset_type = info.get("type", "").upper()

    if asset_type in ("TABLE", "FEATURE_COLLECTION"):
        geom = ee.FeatureCollection(asset_id).geometry()
    elif asset_type == "IMAGE":
        geom = ee.Image(asset_id).geometry()
    else:
        raise ValueError(f"Unsupported AOI asset type: {asset_type} for {asset_id}")

    return geom


def monthly_thumb(image: ee.Image, region, dimensions: int) -> str:
    """
    Return a high-quality thumbnail URL for the given image and region.
    Uses pixel dimensions (width) to control sharpness instead of scale.
    """
    styled = image.visualize(min=MIN_MM, max=MAX_MM, palette=PALETTE)
    return styled.getThumbURL({
        "region": region,
        "dimensions": dimensions,
        "crs": "EPSG:4326"
    })


def compute_evenness(image: ee.Image, region, scale: int):
    """
    Compute a 0-1 evenness score over the region.
    1 = perfectly uniform precipitation, 0 = highly uneven.
    evenness = 1 / (1 + coefficient_of_variation)
    """
    band = image.select(0).rename("b")
    reducer = ee.Reducer.mean().combine(ee.Reducer.stdDev(), sharedInputs=True)
    stats = band.reduceRegion(
        reducer=reducer,
        geometry=region,
        scale=scale,
        maxPixels=1e13,
        bestEffort=True,
    )
    mean = ee.Number(stats.get("b_mean"))
    std_dev = ee.Number(stats.get("b_stdDev"))
    # Avoid divide-by-zero when mean is zero or missing
    cv = ee.Number(ee.Algorithms.If(mean.eq(0), 0, std_dev.divide(mean)))
    evenness = ee.Number(1).divide(ee.Number(1).add(cv))
    return {
        "mean": mean,
        "stdDev": std_dev,
        "cv": cv,
        "evenness": evenness,
    }


def compute_daily_evenness(chirps_ic: ee.ImageCollection, region, scale: int, year: int):
    """Compute evenness metrics for each day in the year and return as a list of dicts."""
    start = ee.Date.fromYMD(year, 1, 1)
    end = start.advance(1, "year")
    days = end.difference(start, "day").int()
    day_list = ee.List.sequence(0, days.subtract(1))

    def per_day(d):
        day = start.advance(ee.Number(d), "day")
        day_end = day.advance(1, "day")
        img = chirps_ic.filterDate(day, day_end).mean().rename("precip_mm_day")
        stats = compute_evenness(img, region, scale)
        return ee.Feature(None, {
            "date": day.format("YYYY-MM-dd"),
            "mean_mm_day": stats["mean"],
            "stdDev": stats["stdDev"],
            "cv": stats["cv"],
            "evenness_0_1": stats["evenness"],
        })

    fc = ee.FeatureCollection(day_list.map(per_day))
    dates = fc.aggregate_array("date").getInfo()
    means = fc.aggregate_array("mean_mm_day").getInfo()
    stds = fc.aggregate_array("stdDev").getInfo()
    cvs = fc.aggregate_array("cv").getInfo()
    evens = fc.aggregate_array("evenness_0_1").getInfo()

    results = []
    for i in range(len(dates)):
        results.append({
            "date": dates[i],
            "mean_mm_day": means[i],
            "stdDev": stds[i],
            "cv": cvs[i],
            "evenness_0_1": evens[i],
        })
    return results


def compute_viz_range(image: ee.Image, region, scale: int, default_min=0, default_max=MAX_MM):
    """
    Compute a reasonable visualization range (min, max) using percentiles.
    Falls back to defaults if stats cannot be computed.
    """
    try:
        stats = image.reduceRegion(
            reducer=ee.Reducer.percentile([5, 95]),
            geometry=region,
            scale=scale,
            maxPixels=1e13,
            bestEffort=True,
        )
        p5 = ee.Number(stats.get("precip_mm_day_p5")).getInfo()
        p95 = ee.Number(stats.get("precip_mm_day_p95")).getInfo()
        # If p95 is too low or p5 is None, fallback to defaults
        if p95 is None or p95 <= 0:
            return default_min, default_max
        # Ensure min < max
        min_v = max(default_min, p5 or 0)
        max_v = max(min_v + 0.1, p95)  # avoid identical min/max
        return min_v, max_v
    except Exception:
        return default_min, default_max


def main():
    st.title("CHIRPS precipitation | AOI viewer")
    st.caption(
        f"Project: `{PROJECT_ID}` | AOI: `{AOI_ASSET_ID}` | Year: {DATA_YEAR} "
        "(run `earthengine authenticate --force` if auth fails)"
    )
    st.markdown(
        "_Evenness_ measures how uniformly precipitation is distributed across the AOI.\n\n"
        "- We compute mean (μ) and standard deviation (σ) of precipitation over the AOI at ~5.56 km scale.\n"
        "- Coefficient of variation (CV) = σ / μ (set to 0 when μ = 0).\n"
        "- Evenness = 1 / (1 + CV). Range: 1 = perfectly uniform, 0 = highly uneven."
    )

    try:
        init_ee()
    except Exception as exc:
        st.error(f"Failed to initialize Earth Engine: {exc}")
        st.stop()

    try:
        aoi_geom = load_aoi(AOI_ASSET_ID)
    except Exception as exc:
        st.error(f"Failed to load AOI `{AOI_ASSET_ID}`: {exc}")
        st.stop()

    # Data
    chirps = (
        ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
        .filterDate(f"{DATA_YEAR}-01-01", f"{DATA_YEAR + 1}-01-01")
        .filterBounds(aoi_geom)
    )

    st.sidebar.header("Options")
    thumb_px = DEFAULT_DIM_PX  # fixed thumbnail width; slider removed per request
    exclude_zero_daily = st.sidebar.checkbox(
        "Hide zero-precip days",
        value=True,
        help="If checked, days with mean precipitation = 0 mm/day are removed from the table.",
    )
    smoothing_days = st.sidebar.radio(
        "Evenness chart smoothing",
        options=[3, 5],
        index=0,
        format_func=lambda d: f"{d}-day average",
        help="Choose rolling window for evenness chart.",
    )
    daily_date = st.sidebar.date_input(
        "Select date",
        value=datetime.date(DATA_YEAR, 1, 1),
        min_value=datetime.date(DATA_YEAR, 1, 1),
        max_value=datetime.date(DATA_YEAR, 12, 31),
        help="Choose a date to view daily precipitation distribution.",
    )

    # Use full AOI geometry so thumbnails cover the entire study area
    region = aoi_geom.getInfo()

    st.subheader("Daily spatial evenness (0-1)")
    with st.spinner("Computing daily evenness for the year..."):
        try:
            daily_stats = compute_daily_evenness(chirps, aoi_geom, ANALYSIS_SCALE, DATA_YEAR)
            if exclude_zero_daily:
                daily_stats = [d for d in daily_stats if d.get("mean_mm_day") not in (0, None)]
            st.dataframe(daily_stats, hide_index=True, use_container_width=True)
            try:
                import pandas as pd

                df = pd.DataFrame(daily_stats)
                df["date"] = pd.to_datetime(df["date"])
                df = df.sort_values("date")
                even_series = df.set_index("date")["evenness_0_1"]
                smoothed = even_series.rolling(window=smoothing_days, min_periods=1).mean()
                st.line_chart(smoothed, use_container_width=True)
                st.caption(f"Evenness chart uses a {smoothing_days}-day rolling average.")
            except Exception as chart_exc:
                st.warning(f"Could not render chart: {chart_exc}")
            st.caption(
                "Evenness = 1 / (1 + CV). Higher = more uniform precipitation over the AOI. "
                "Daily values are in mm/day."
            )
        except Exception as exc:
            st.error(f"Failed to compute daily evenness: {exc}")
    # Daily precipitation map for selected date
    if daily_date:
        st.subheader(f"Daily precipitation map for {daily_date}")
        try:
            day_str = daily_date.strftime("%Y-%m-%d")
            day = ee.Date(day_str)
            day_end = day.advance(1, "day")
            day_img = chirps.filterDate(day, day_end).mean().rename("precip_mm_day").clip(aoi_geom)

            # Compute dynamic min/max for better contrast; fallback to defaults.
            vmin, vmax = compute_viz_range(day_img, aoi_geom, ANALYSIS_SCALE, default_min=0, default_max=MAX_MM)

            viz = day_img.visualize(
                min=vmin,
                max=vmax,
                palette=["#ffffff", "#d0e5ff", "#7bb6ff", "#0b5cc4", "#08306b"],
            )
            thumb_url = viz.getThumbURL({
                "region": region,
                "dimensions": thumb_px,
                "crs": "EPSG:4326"
            })
            st.image(
                thumb_url,
                use_container_width=True,
                caption=f"White = no precipitation; darker blue = higher precipitation. Range: {vmin:.2f}–{vmax:.2f} mm/day",
            )
        except Exception as map_exc:
            st.warning(f"Could not render daily map: {map_exc}")

    st.markdown(
        "Run locally with: `streamlit run run.py` (requires `earthengine` CLI auth)."
    )


if __name__ == "__main__":
    main()
