import requests
import zipfile
import io
import os
import geopandas as gpd
import numpy as np
import json
from rasterio import features
from rasterio.transform import from_bounds
from PIL import Image

STATES_PROVINCES_ZIP_URL = (
    "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_1_states_provinces.zip"
)
RIVERS_LAKES_ZIP_URL = (
    "https://naciscdn.org/naturalearth/10m/physical/ne_10m_rivers_lake_centerlines.zip"
)

OUT_DIR = "output"
OUT_WH = (8192, 4096)


def generate_provinces_bitmap():
    # download map data
    r = requests.get(STATES_PROVINCES_ZIP_URL)
    r.raise_for_status()

    z = zipfile.ZipFile(io.BytesIO(r.content))
    shpfile_name = [name for name in z.namelist() if name.endswith(".shp")][0]
    print(f"Reading shapefile: {shpfile_name}...")

    gdf = gpd.read_file(io.BytesIO(r.content))
    print(f"Loaded {len(gdf)} states/provinces")

    gdf["state_code"] = gdf["iso_3166_2"].fillna("UNKNOWN").astype(str)
    mask = gdf["iso_3166_2"].isna()
    gdf.loc[mask, "state_code"] = (
        gdf.loc[mask, "adm0_a3"].fillna("UNK") + "_" + gdf.loc[mask].index.astype(str)
    )

    unique_codes = gdf["state_code"].unique()
    code_to_id = {code: idx + 1 for idx, code in enumerate(unique_codes)}
    gdf["state_id"] = gdf["state_code"].map(code_to_id)

    id_to_info_map = (
        gdf[["state_id", "state_code", "name", "adm0_a3"]]
        .set_index("state_id")
        .apply(
            lambda row: {
                "code": row["state_code"],
                "name": row["name"],
                "country": row["adm0_a3"],
            },
            axis=1,
        )
        .to_dict()
    )

    # rasterize
    print("Rasterizing...")
    shapes_to_burn = [(geom, val) for geom, val in zip(gdf.geometry, gdf["state_id"])]
    transform = from_bounds(-180, -90, 180, 90, OUT_WH[0], OUT_WH[1])
    state_id_array = np.zeros((OUT_WH[1], OUT_WH[0]), dtype=np.uint32)

    features.rasterize(
        shapes=shapes_to_burn,
        out=state_id_array,
        transform=transform,
        fill=0,
        dtype=np.uint32,
    )

    # save as bitmap image
    print("Saving bitmap image...")
    img_array = np.zeros((OUT_WH[1], OUT_WH[0], 3), dtype=np.uint8)

    # R
    img_array[..., 0] = (state_id_array % 256).astype(np.uint8)
    # G
    img_array[..., 1] = ((state_id_array // 256) % 256).astype(np.uint8)
    # B
    img_array[..., 2] = ((state_id_array // (256 * 256)) % 256).astype(np.uint8)

    img = Image.fromarray(img_array, mode="RGB")
    img.save(f"{OUT_DIR}/provinces.bmp")
    print("Saved provinces.bmp")

    # save id to info map
    with open(f"{OUT_DIR}/provinces.json", "w", encoding="utf-8") as f:
        json.dump(id_to_info_map, f, ensure_ascii=False, indent=2)
    print("Saved provinces.json")


def generate_rivers_bitmap():
    # download map data
    r = requests.get(RIVERS_LAKES_ZIP_URL)
    r.raise_for_status()

    z = zipfile.ZipFile(io.BytesIO(r.content))
    shpfile_name = [name for name in z.namelist() if name.endswith(".shp")][0]
    print(f"Reading shapefile: {shpfile_name}...")

    gdf = gpd.read_file(io.BytesIO(r.content))
    print(f"Loaded {len(gdf)} river/lake centerlines")

    # rasterize
    print("Rasterizing...")
    shapes_to_burn = [(geom, 255) for geom in gdf.geometry]
    transform = from_bounds(-180, -90, 180, 90, OUT_WH[0], OUT_WH[1])
    river_array = np.zeros((OUT_WH[1], OUT_WH[0]), dtype=np.uint8)

    features.rasterize(
        shapes=shapes_to_burn,
        out=river_array,
        transform=transform,
        fill=0,
        dtype=np.uint8,
    )

    # save as bitmap image
    print("Saving bitmap image...")
    img = Image.fromarray(river_array, mode="L")
    img.save(f"{OUT_DIR}/rivers.bmp")
    print("Saved rivers.bmp")


if __name__ == "__main__":
    # create output directory
    os.makedirs(OUT_DIR, exist_ok=True)

    generate_provinces_bitmap()
    generate_rivers_bitmap()
