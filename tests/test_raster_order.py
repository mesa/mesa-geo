import geopandas as gpd
import mesa
import numpy as np
import pytest
from shapely.geometry import Point

import mesa_geo as mg
from mesa_geo.visualization import RasterPortrayal, RasterStyle
from mesa_geo.visualization.raster_portrayal import _ordered_portrayals

BOUNDS = [0, 0, 1, 1]


@pytest.fixture
def space():
    """Layers in this order: terrain (elevation, water), photo, city (people), roads."""
    model = mesa.Model()
    space = mg.GeoSpace(crs="epsg:4326", warn_crs_conversion=False)

    def raster(*bands):
        layer = mg.RasterLayer(2, 2, "epsg:4326", BOUNDS, model)
        for band in bands:
            layer.set_band(band, np.ones((2, 2)))
        return layer

    space.add_layer(raster("elevation", "water"), name="terrain")
    space.add_layer(
        mg.ImageLayer(np.ones((4, 2, 2)), "epsg:4326", BOUNDS), name="photo"
    )
    space.add_layer(raster("people"), name="city")
    space.add_layer(
        gpd.GeoDataFrame(geometry=[Point(0, 0)], crs="epsg:4326"), name="roads"
    )
    return space


def names(space, ordered):
    """Replace layer objects with their names, to make results easy to compare."""
    return [
        (next(n for n, la in space._layers.items() if la is layer), band)
        for layer, band, _ in ordered
    ]


def test_list_sets_the_order_and_hides_the_rest(space):
    portrayal = [
        RasterPortrayal(layer="city", band="people"),
        RasterPortrayal(layer="terrain", band="water"),
        RasterPortrayal(layer="photo"),
    ]
    assert names(space, _ordered_portrayals(space, portrayal)) == [
        ("city", "people"),
        ("terrain", "water"),
        ("photo", None),
    ]


def test_empty_list_draws_nothing(space):
    assert _ordered_portrayals(space, []) == []


def test_callable_keeps_the_order_layers_were_added(space):
    calls = []

    def portrayal(layer_name, band_name):
        calls.append((layer_name, band_name))
        return None if band_name == "water" else RasterStyle()

    ordered = _ordered_portrayals(space, portrayal)
    assert calls == [
        ("terrain", "elevation"),
        ("terrain", "water"),
        ("city", "people"),
    ]
    assert names(space, ordered) == [
        ("terrain", "elevation"),
        ("photo", None),
        ("city", "people"),
    ]


@pytest.mark.parametrize(
    ("entry", "error", "message"),
    [
        ({"layer": "terain", "band": "water"}, KeyError, "terain"),
        ({"layer": "terrain", "band": "watr"}, ValueError, "elevation"),
        ({"layer": "terrain"}, ValueError, "elevation"),
        ({"layer": "photo", "band": "red"}, ValueError, "image"),
        ({"layer": "photo", "style": RasterStyle(alpha=0.5)}, ValueError, "image"),
        ({"layer": "roads"}, TypeError, "vector"),
        ({"layer": "terrain", "band": "water", "style": "Blues"}, TypeError, "str"),
    ],
)
def test_bad_entries_raise(space, entry, error, message):
    with pytest.raises(error, match=message):
        _ordered_portrayals(space, [RasterPortrayal(**entry)])


@pytest.mark.parametrize(
    "portrayal",
    [
        {"layer": "terrain", "band": "water"},
        RasterStyle(),
        RasterPortrayal(layer="terrain", band="water"),
        (p for p in [RasterPortrayal(layer="terrain", band="water")]),
        [RasterStyle()],
        lambda layer_name, band_name: "viridis",
    ],
)
def test_wrong_types_raise(space, portrayal):
    with pytest.raises(TypeError):
        _ordered_portrayals(space, portrayal)
