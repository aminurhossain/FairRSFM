#!/usr/bin/env python3
"""Look up a terrestrial biome and macro-group from WGS84 coordinates."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point


def lookup_biome(latitude: float, longitude: float, ecoregions: Path) -> dict:
    """Intersect a patch centroid with a RESOLVE Ecoregions 2017 vector file."""
    if not math.isfinite(latitude) or not -90 <= latitude <= 90:
        raise ValueError("Latitude must be a finite WGS84 value between -90 and 90.")
    if not math.isfinite(longitude) or not -180 <= longitude <= 180:
        raise ValueError("Longitude must be a finite WGS84 value between -180 and 180.")

    polygons = gpd.read_file(ecoregions)
    if polygons.crs is None:
        raise ValueError("The ecoregion file must declare its coordinate reference system.")
    if "BIOME_NUM" not in polygons.columns:
        raise ValueError("The ecoregion file must contain the RESOLVE BIOME_NUM field.")
    polygons = polygons.to_crs("EPSG:4326")
    matches = polygons.sindex.query(Point(longitude, latitude), predicate="intersects")
    codes = pd.to_numeric(polygons.iloc[matches]["BIOME_NUM"], errors="coerce")
    biome_ids = sorted({int(value) for value in codes if value in range(1, 15)})

    taxonomy_path = Path(__file__).resolve().parents[1] / "metadata" / "taxonomy.json"
    taxonomy = json.loads(taxonomy_path.read_text())
    biome_id = biome_ids[0] if len(biome_ids) == 1 else 0
    group_id = taxonomy["resolve_to_macro6"].get(str(biome_id), 0)
    result = {
        "latitude": latitude,
        "longitude": longitude,
        "resolve_biome_id": biome_id,
        "biome_name": taxonomy["resolve_biomes"].get(str(biome_id), "Unknown"),
        "macro6_id": group_id,
        "macro_group_name": taxonomy["macro6_groups"].get(str(group_id), "Unknown"),
        "status": "matched" if biome_id else (
            "ambiguous_boundary" if biome_ids else "no_terrestrial_biome"
        ),
    }
    if len(biome_ids) > 1:
        result["candidate_biome_ids"] = biome_ids
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latitude", type=float, required=True)
    parser.add_argument("--longitude", type=float, required=True)
    parser.add_argument("--ecoregions", type=Path, required=True,
                        help="RESOLVE Ecoregions 2017 shapefile or GeoPackage")
    args = parser.parse_args()
    try:
        result = lookup_biome(args.latitude, args.longitude, args.ecoregions)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
