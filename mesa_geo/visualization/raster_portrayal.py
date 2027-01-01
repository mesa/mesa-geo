"""Backend-independent description of which raster bands to draw, and how."""

from __future__ import annotations

from dataclasses import dataclass, field

import geopandas as gpd
from matplotlib import colormaps
from matplotlib.colors import Colormap, Normalize

from mesa_geo.raster_layers import RasterLayer


@dataclass(kw_only=True)
class RasterStyle:
    """How a raster band looks.

    :param cmap: Name of a Matplotlib colormap, or a ``Colormap`` object.
    :param vmin: Value mapped to the start of the colormap. If ``None``, the
        lowest valid value of the band at the current step is used.
    :param vmax: Value mapped to the end of the colormap. If ``None``, the
        highest valid value of the band at the current step is used.
    :param norm: Matplotlib ``Normalize`` object, such as ``LogNorm`` or
        ``BoundaryNorm``. Cannot be combined with ``vmin`` or ``vmax``.
    :param alpha: Overall opacity, from 0 (invisible) to 1 (solid).
    :raises TypeError: If ``cmap`` is neither a name nor a ``Colormap``.
    :raises ValueError: If ``cmap`` is an unknown name, if ``norm`` is combined
        with ``vmin`` or ``vmax``, or if ``vmin`` is greater than ``vmax``.
    """

    cmap: str | Colormap = "viridis"
    vmin: float | None = None
    vmax: float | None = None
    norm: Normalize | None = None
    alpha: float = 1.0

    def __post_init__(self):
        if not isinstance(self.cmap, (str, Colormap)):
            raise TypeError(
                "'cmap' must be a colormap name or a matplotlib Colormap, "
                f"got {type(self.cmap).__name__}."
            )
        if isinstance(self.cmap, str) and self.cmap not in colormaps:
            raise ValueError(f"Unknown colormap name: {self.cmap!r}.")
        if self.norm is not None and (self.vmin is not None or self.vmax is not None):
            raise ValueError(
                "'norm' cannot be combined with 'vmin' or 'vmax'. "
                "Set the limits on the norm instead."
            )
        if self.vmin is not None and self.vmax is not None and self.vmin > self.vmax:
            raise ValueError(
                f"'vmin' ({self.vmin}) must be less than or equal to "
                f"'vmax' ({self.vmax})."
            )


@dataclass(kw_only=True)
class RasterPortrayal:
    """Which raster to draw, and the style to draw it with.

    :param layer: Name the layer was registered with in ``GeoSpace.add_layer()``.
    :param band: Name of the band to draw. Required for a ``RasterLayer``. Leave
        it as ``None`` for an ``ImageLayer``, which has no bands.
    :param style: How the band looks.
    """

    layer: str
    band: str | None = None
    style: RasterStyle = field(default_factory=RasterStyle)


def _ordered_portrayals(space, raster_portrayal):
    """Turn either form of ``raster_portrayal`` into one list, in drawing order.

    :param space: The ``GeoSpace`` holding the layers.
    :param raster_portrayal: A list of ``RasterPortrayal``, or a callable
        ``(layer_name, band_name) -> RasterStyle | None``.
    :return: A list of ``(layer, band, style)``. Later items are drawn on top.
        For an ``ImageLayer``, ``band`` and ``style`` are ``None``.
    """
    if callable(raster_portrayal):
        return _from_callable(space, raster_portrayal)
    # A generator would be empty after the first step, so only accept sequences.
    if isinstance(raster_portrayal, (list, tuple)):
        return [_from_entry(space, entry) for entry in raster_portrayal]
    raise TypeError(
        "'raster_portrayal' must be a list of RasterPortrayal or a callable "
        "(layer_name, band_name) -> RasterStyle | None, "
        f"got {type(raster_portrayal).__name__}."
    )


def _from_entry(space, entry):
    """Check one ``RasterPortrayal`` against the layers in *space*."""
    if not isinstance(entry, RasterPortrayal):
        raise TypeError(
            "'raster_portrayal' must contain only RasterPortrayal objects, "
            f"got {type(entry).__name__}."
        )
    layer = space.get_layer(entry.layer)

    if isinstance(layer, gpd.GeoDataFrame):
        raise TypeError(f"Layer {entry.layer!r} is a vector layer, not a raster.")

    if isinstance(layer, RasterLayer):
        if entry.band not in layer.attributes:
            raise ValueError(
                f"Layer {entry.layer!r} has no band {entry.band!r}. "
                f"Available bands: {sorted(layer.attributes)}."
            )
        _check_style(entry.style, entry.layer, entry.band)
        return layer, entry.band, entry.style

    # An ImageLayer already holds its colours.
    if entry.band is not None or entry.style != RasterStyle():
        raise ValueError(
            f"Layer {entry.layer!r} is an image, so 'band' and 'style' "
            "cannot be used with it."
        )
    return layer, None, None


def _from_callable(space, portrayal):
    """Ask *portrayal* for a style for every band, in the order they were added."""
    ordered = []
    for layer_name, layer in space._layers.items():
        if isinstance(layer, gpd.GeoDataFrame):
            continue
        if not isinstance(layer, RasterLayer):
            ordered.append((layer, None, None))
            continue
        # _data is a dict, so it keeps the order; attributes is a set.
        for band in layer._data:
            style = portrayal(layer_name, band)
            if style is not None:
                _check_style(style, layer_name, band)
                ordered.append((layer, band, style))
    return ordered


def _check_style(style, layer_name, band):
    if not isinstance(style, RasterStyle):
        raise TypeError(
            f"Style for band {band!r} of layer {layer_name!r} must be a "
            f"RasterStyle, got {type(style).__name__}."
        )
