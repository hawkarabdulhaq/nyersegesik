
import os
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
SCALE_THUMB = 5000  # thumbnail resolution for visualization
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


def build_monthly_mean_mm_month(image_collection: ee.ImageCollection, year: int) -> ee.ImageCollection:
    """Return an ImageCollection of 12 images, one per month, in mm/month."""
    months: List[int] = list(range(1, 13))

    def month_image(m):
        start = ee.Date.fromYMD(year, m, 1)
        end = start.advance(1, "month")
        days = end.difference(start, "day")  # days in this month

        # CHIRPS daily mean for this month (mm/day)
        mean_mm_per_day = image_collection.filterDate(start, end).mean()

        # Convert to mm/month
        mean_mm_per_month = (
            mean_mm_per_day.multiply(days)
            .rename("precip_mm")  # band will be 'precip_mm' in mm/month
        )

        return mean_mm_per_month.set({
            "year": year,
            "month": m,
            "days_in_month": days,
            "unit": "mm",  # final unit
            "system:time_start": start.millis()
        })

    # Wrap Python list into an EE ImageCollection
    return ee.ImageCollection([month_image(m) for m in months])


def monthly_thumb(image: ee.Image, region, scale: int) -> str:
    """Return a thumbnail URL for the given image and region."""
    styled = image.visualize(min=MIN_MM, max=MAX_MM, palette=PALETTE)
    return styled.getThumbURL({
        "region": region,
        "scale": scale,
        "crs": "EPSG:4326"
    })


def main():
    st.title("CHIRPS precipitation | AOI viewer")
    st.caption(
        f"Project: `{PROJECT_ID}` | AOI: `{AOI_ASSET_ID}` | Year: {DATA_YEAR} "
        "(run `earthengine authenticate --force` if auth fails)"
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

    monthly_ic = build_monthly_mean_mm_month(chirps, DATA_YEAR)
    months = list(range(1, 13))

    st.sidebar.header("Options")
    month = st.sidebar.selectbox(
        "Select month", months, format_func=lambda m: f"{DATA_YEAR}-{m:02d}"
    )

    # Select the month image
    img = ee.Image(monthly_ic.toList(12).get(month - 1)).clip(aoi_geom)
    label = ee.Date(img.get("system:time_start")).format("YYYY-MM").getInfo()

    # Build thumbnail
    region = aoi_geom.bounds().getInfo()
    thumb_url = monthly_thumb(img, region, SCALE_THUMB)

    st.subheader(f"{label} precipitation (mm/month)")
    st.image(thumb_url, use_column_width=True, caption=f"AOI: {AOI_ASSET_ID}")

    # Annual mean preview (mm/day)
    with st.expander("Annual mean (mm/day) preview"):
        annual_mean_mm_day = chirps.mean().clip(aoi_geom).rename("precip_mm_day")
        annual_thumb_url = ee.Image(annual_mean_mm_day).visualize(
            min=0, max=20, palette=PALETTE
        ).getThumbURL({
            "region": region,
            "scale": SCALE_THUMB,
            "crs": "EPSG:4326"
        })
        st.image(annual_thumb_url, use_column_width=True, caption="Annual mean mm/day")
        st.write("Scale:", SCALE_DATA, "meters")

    st.markdown(
        "Run locally with: `streamlit run run.py` (requires `earthengine` CLI auth)."
    )


if __name__ == "__main__":
    main()

