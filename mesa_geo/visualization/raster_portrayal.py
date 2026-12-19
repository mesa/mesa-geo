"""Backend-independent description of which raster bands to draw, and how."""

from __future__ import annotations

from dataclasses import dataclass, field

from matplotlib.colors import Colormap, Normalize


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
    :raises ValueError: If ``norm`` is combined with ``vmin`` or ``vmax``, or
        if ``vmin`` is greater than ``vmax``.
    """

    cmap: str | Colormap = "viridis"
    vmin: float | None = None
    vmax: float | None = None
    norm: Normalize | None = None
    alpha: float = 1.0

    def __post_init__(self):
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
