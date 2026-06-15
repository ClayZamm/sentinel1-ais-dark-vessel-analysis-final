"""Small shared file and vector utilities."""

from __future__ import annotations

from pathlib import Path


def ensure_parent(path: str | Path) -> Path:
    """Create a path's parent directory and return the normalized Path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def read_vector(path: str | Path):
    """Read a vector layer, supporting optional ``file.gpkg:layer`` syntax."""
    import geopandas as gpd

    value = str(path)
    if ".gpkg:" in value:
        file_part, layer = value.rsplit(":", 1)
        return gpd.read_file(file_part, layer=layer)
    return gpd.read_file(value)


def write_vector(gdf, path: str | Path, layer: str | None = None) -> Path:
    """Write a vector dataset, preferring GeoPackage for portable outputs."""
    path = ensure_parent(path)
    if path.suffix.lower() == ".gpkg":
        gdf.to_file(path, layer=layer or path.stem, driver="GPKG")
    else:
        gdf.to_file(path)
    return path
