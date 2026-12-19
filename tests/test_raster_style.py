import pytest
from matplotlib.colors import LogNorm

from mesa_geo.visualization import RasterPortrayal, RasterStyle


def test_style_defaults():
    style = RasterStyle()
    assert style.cmap == "viridis"
    assert style.vmin is None
    assert style.vmax is None
    assert style.norm is None
    assert style.alpha == 1.0


@pytest.mark.parametrize("limits", [{"vmin": 0}, {"vmax": 10}])
def test_norm_with_limits_raises(limits):
    with pytest.raises(ValueError, match="norm"):
        RasterStyle(norm=LogNorm(), **limits)


def test_vmin_above_vmax_raises():
    with pytest.raises(ValueError, match="vmin"):
        RasterStyle(vmin=10, vmax=0)


def test_unknown_colormap_name_raises():
    with pytest.raises(ValueError, match="virdis"):
        RasterStyle(cmap="virdis")


@pytest.mark.parametrize("cmap", [None, 5, ["red", "blue"]])
def test_wrong_colormap_type_raises(cmap):
    with pytest.raises(TypeError, match="cmap"):
        RasterStyle(cmap=cmap)


def test_portrayals_do_not_share_a_default_style():
    first = RasterPortrayal(layer="terrain", band="elevation")
    second = RasterPortrayal(layer="terrain", band="water")
    first.style.alpha = 0.5
    assert second.style.alpha == 1.0


def test_band_is_optional():
    assert RasterPortrayal(layer="basemap").band is None
