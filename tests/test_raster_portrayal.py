"""Tests for the vectorized raster portrayal path.

Covers pixel-exact correctness, vmin/vmax handling, NaN transparency,
list and callable portrayals, drawing order, norms, multi-layer selective
styling, and legacy-path byte-identity.
"""

import base64
import warnings
from io import BytesIO
from typing import ClassVar

import geopandas as gpd
import ipyleaflet
import matplotlib
import matplotlib.colors
import mesa
import numpy as np
import pytest
import solara
import xyzservices.providers as xyz
from mesa.visualization.solara_viz import SolaraViz
from PIL import Image
from shapely.geometry import Point, Polygon

import mesa_geo as mg
import mesa_geo.visualization as mgv
import mesa_geo.visualization.components.geospace_component as gc
from mesa_geo.raster_layers import ImageLayer, RasterLayer
from mesa_geo.visualization import (
    RasterPortrayal,
    RasterStyle,
    make_geospace_component,
)
from mesa_geo.visualization.components.geospace_component import MapModule

# ---- Helpers ----


@pytest.fixture(autouse=True)
def _reset_agent_portrayal_warned():
    """Keep the module-level warn-once flag from leaking across tests."""
    gc._AGENT_PORTRAYAL_STATE["warned"] = False
    yield
    gc._AGENT_PORTRAYAL_STATE["warned"] = False


def _make_model_with_raster(data, *, crs="epsg:4326", band_name="band0"):
    """Create a Model+GeoSpace+RasterLayer with a single band, CRS 4326 so
    to_crs('epsg:4326') is an identity transform."""
    model = mesa.Model()
    model.space = mg.GeoSpace(crs=crs, warn_crs_conversion=False)
    h, w = data.shape
    layer = RasterLayer(w, h, crs=crs, total_bounds=[0, 0, 1, 1], model=model)
    layer.set_band(band_name, data)
    model.space.add_layer(layer, name="test_layer")
    return model, layer


def _decode_data_url_to_rgba(data_url):
    """Decode a data:image/png;base64,... URL into a (H, W, 4) uint8 array."""
    _, b64 = data_url.split(",", 1)
    raw = base64.b64decode(b64)
    img = Image.open(BytesIO(raw)).convert("RGBA")
    return np.array(img)


def _render_rasters(model, raster_portrayal):
    """Shortcut: render via MapModule and return the rasters list."""
    mm = MapModule(
        portrayal_method=None,
        tiles=xyz.OpenStreetMap.Mapnik,
        raster_portrayal=raster_portrayal,
    )
    result = mm.render(model)
    return result["layers"]["rasters"]


def _flat(color):
    """A style that draws every valid cell in one colour."""
    return RasterStyle(cmap=matplotlib.colors.ListedColormap([color]))


# ---- Tests ----


class TestPixelExactColormap:
    """Asymmetric raster, cmap="viridis", vmin=0, vmax=100."""

    def test_viridis_pixel_exact(self):
        # Asymmetric: 3 rows by 5 cols, distinct values
        data = np.array(
            [
                [0, 25, 50, 75, 100],
                [10, 30, 60, 80, 90],
                [5, 15, 45, 65, 95],
            ],
            dtype=float,
        )

        model, _ = _make_model_with_raster(data, band_name="elev")
        style = RasterStyle(cmap="viridis", vmin=0, vmax=100, alpha=1.0)
        rasters = _render_rasters(model, lambda ln, bn: style)

        assert len(rasters) == 1
        decoded = _decode_data_url_to_rgba(rasters[0]["url"])

        # Compute expected via the same matplotlib pipeline
        norm = matplotlib.colors.Normalize(vmin=0, vmax=100)
        cmap = matplotlib.colormaps["viridis"]
        expected = (cmap(norm(data)) * 255).astype(np.uint8)

        # The CRS is epsg:4326 -> epsg:4326, so the transform is identity.
        np.testing.assert_array_equal(decoded, expected)

    def test_alpha_sets_the_opacity(self):
        data = np.array([[10, 20], [30, 40]], dtype=float)
        model, _ = _make_model_with_raster(data, band_name="elev")

        def alpha_of(style):
            rasters = _render_rasters(model, lambda ln, bn: style)
            return _decode_data_url_to_rgba(rasters[0]["url"])[0, 0, 3]

        assert alpha_of(RasterStyle()) == 255
        assert alpha_of(RasterStyle(alpha=0.5)) == int(0.5 * 255)


class TestVminZeroRespected:
    """vmin=0 is honoured rather than being treated as unset."""

    def test_vmin_zero_not_autoranged(self):
        data = np.array([[50, 100], [75, 25]], dtype=float)
        model, _ = _make_model_with_raster(data, band_name="b")

        style_explicit = RasterStyle(cmap="viridis", vmin=0, vmax=100)
        style_auto = RasterStyle(cmap="viridis", vmin=None, vmax=None)

        rasters_explicit = _render_rasters(model, lambda ln, bn: style_explicit)
        rasters_auto = _render_rasters(model, lambda ln, bn: style_auto)

        px_explicit = _decode_data_url_to_rgba(rasters_explicit[0]["url"])
        px_auto = _decode_data_url_to_rgba(rasters_auto[0]["url"])

        # With vmin=0, the 25 pixel should map differently than with
        # vmin=25 (auto-ranged). The images should differ.
        assert not np.array_equal(px_explicit, px_auto)


class TestVmaxZeroRespected:
    """vmax=0 is honoured rather than being treated as unset."""

    def test_vmax_zero_not_autoranged(self):
        model, _ = _make_model_with_raster(np.array([[-10.0, -5.0]]))

        rasters = _render_rasters(model, lambda ln, bn: RasterStyle(vmin=-10, vmax=0))

        decoded = _decode_data_url_to_rgba(rasters[0]["url"])
        viridis = matplotlib.colormaps["viridis"]
        expected = (viridis(np.array([[0.0, 0.5]])) * 255).astype(np.uint8)
        np.testing.assert_array_equal(decoded, expected)


class TestAutoRange:
    """vmin/vmax of None auto-range with nan-aware min/max."""

    def test_auto_range_nan_aware(self):
        data = np.array([[np.nan, 20], [40, 60]], dtype=float)
        model, _ = _make_model_with_raster(data, band_name="b")

        style = RasterStyle(cmap="magma", vmin=None, vmax=None, alpha=1.0)
        rasters = _render_rasters(model, lambda ln, bn: style)

        assert len(rasters) == 1
        decoded = _decode_data_url_to_rgba(rasters[0]["url"])

        # Auto-range should be nanmin=20, nanmax=60
        norm = matplotlib.colors.Normalize(vmin=20, vmax=60)
        cmap = matplotlib.colormaps["magma"]
        expected = (cmap(norm(data)) * 255).astype(np.uint8)
        # NaN pixel should be alpha=0
        expected[0, 0, 3] = 0
        np.testing.assert_array_equal(decoded, expected)


class TestSingleColor:
    """A one-colour ListedColormap draws every valid cell in that colour."""

    def test_flat_red_with_transparent_nan(self):
        data = np.array([[50, 100], [np.nan, 75]], dtype=float)
        model, _ = _make_model_with_raster(data, band_name="b")

        style = RasterStyle(cmap=matplotlib.colors.ListedColormap(["red"]))
        rasters = _render_rasters(model, lambda ln, bn: style)

        decoded = _decode_data_url_to_rgba(rasters[0]["url"])
        red = [255, 0, 0, 255]
        assert decoded[0].tolist() == [red, red]
        assert decoded[1, 1].tolist() == red
        assert decoded[1, 0, 3] == 0

    def test_colormap_opacity_is_combined_with_alpha(self):
        model, _ = _make_model_with_raster(np.array([[0.0, 1.0]]))
        fade = matplotlib.colors.LinearSegmentedColormap.from_list(
            "fade", [(1, 0, 0, 0), (1, 0, 0, 1)]
        )

        rasters = _render_rasters(
            model, lambda ln, bn: RasterStyle(cmap=fade, alpha=0.5)
        )

        decoded = _decode_data_url_to_rgba(rasters[0]["url"])
        assert decoded[0, :, 3].tolist() == [0, 127]


class TestNanTransparency:
    """A NaN cell is fully transparent."""

    def test_nan_alpha_zero(self):
        data = np.array([[np.nan, 50], [25, 75]], dtype=float)
        model, _ = _make_model_with_raster(data, band_name="b")

        style = RasterStyle(cmap="viridis", vmin=0, vmax=100)
        rasters = _render_rasters(model, lambda ln, bn: style)

        decoded = _decode_data_url_to_rgba(rasters[0]["url"])
        assert decoded[0, 0, 3] == 0  # NaN pixel is fully transparent


class TestCallableReturnsNone:
    """A callable returning None for a band produces no overlay."""

    def test_none_skips_band(self):
        data = np.array([[10, 20], [30, 40]], dtype=float)
        model, layer = _make_model_with_raster(data, band_name="visible")
        layer.set_band("hidden", np.ones((2, 2)))

        def selective(layer_name, band_name):
            if band_name == "hidden":
                return None
            return RasterStyle(cmap="viridis", vmin=0, vmax=100)

        rasters = _render_rasters(model, selective)
        # Only 'visible' should produce an overlay
        assert len(rasters) == 1


class TestSelectiveMultiLayer:
    """With two raster layers, only the styled one is drawn."""

    def test_two_layers_one_styled(self):
        model = mesa.Model()
        model.space = mg.GeoSpace(crs="epsg:4326", warn_crs_conversion=False)

        layer1 = RasterLayer(
            2, 2, crs="epsg:4326", total_bounds=[0, 0, 1, 1], model=model
        )
        layer1.set_band("elev", np.array([[10, 20], [30, 40]], dtype=float))
        model.space.add_layer(layer1, name="styled")

        layer2 = RasterLayer(
            2, 2, crs="epsg:4326", total_bounds=[0, 0, 1, 1], model=model
        )
        layer2.set_band("temp", np.array([[5, 6], [7, 8]], dtype=float))
        model.space.add_layer(layer2, name="unstyled")

        def portrayal(layer_name, band_name):
            if layer_name == "styled":
                return RasterStyle(cmap="viridis", vmin=0, vmax=100)
            return None

        rasters = _render_rasters(model, portrayal)
        # Only the "styled" layer produced an overlay
        assert len(rasters) == 1


class TestLegacyPathUntouched:
    """raster_portrayal=None keeps the original to_image path."""

    def test_legacy_renders(self):
        """When raster_portrayal is None the old to_image codepath runs."""
        model = mesa.Model()
        model.space = mg.GeoSpace(crs="epsg:4326", warn_crs_conversion=False)
        layer = RasterLayer(
            2, 2, crs="epsg:4326", total_bounds=[0, 0, 1, 1], model=model
        )
        layer.apply_raster(np.array([[[10, 20], [30, 40]]]))
        model.space.add_layer(layer)

        def old_portrayal(cell):
            # apply_raster with no attr_name generates "attribute_0"
            v = cell.attribute_0
            return (min(v * 2, 255), v, 0, 255)

        mm_legacy = MapModule(
            portrayal_method=old_portrayal, tiles=xyz.OpenStreetMap.Mapnik
        )
        result = mm_legacy.render(model)
        rasters = result["layers"]["rasters"]
        assert len(rasters) == 1
        assert rasters[0]["url"].startswith("data:image/png;base64,")


class TestBandZOrder:
    """With a callable, overlays follow the order in which bands were added."""

    def test_overlay_order_matches_insertion(self):
        model, layer = _make_model_with_raster(np.ones((2, 2)), band_name="b")
        layer.set_band("a", np.ones((2, 2)))
        layer.set_band("c", np.ones((2, 2)))
        color = {"a": "red", "b": "lime", "c": "blue"}

        rasters = _render_rasters(model, lambda ln, bn: _flat(color[bn]))

        pixels = [_decode_data_url_to_rgba(r["url"])[0, 0].tolist() for r in rasters]
        assert pixels == [[0, 255, 0, 255], [255, 0, 0, 255], [0, 0, 255, 255]]


class TestAllNanBandSkipped:
    """An all-NaN band is skipped, without warning or overlay."""

    def test_all_nan_no_overlay(self):
        data = np.full((3, 3), np.nan)
        model, _ = _make_model_with_raster(data, band_name="nan_band")

        style = RasterStyle(cmap="viridis")
        rasters = _render_rasters(model, lambda ln, bn: style)
        assert len(rasters) == 0


class TestConstantBandRendered:
    """A constant band is drawn flat rather than skipped."""

    def test_constant_value_renders_flat_color(self):
        data = np.full((3, 3), 42.0)
        model, _ = _make_model_with_raster(data, band_name="const_band")

        style = RasterStyle(cmap="viridis", alpha=1.0)
        rasters = _render_rasters(model, lambda ln, bn: style)
        assert len(rasters) == 1
        decoded = _decode_data_url_to_rgba(rasters[0]["url"])

        # Verify it's a uniform flat color and not transparent (alpha=255)
        assert decoded[0, 0, 3] == 255

        # Since vmin==vmax, Normalize maps it to 0 (low end of colormap)
        norm = matplotlib.colors.Normalize(vmin=42.0, vmax=42.0)
        cmap = matplotlib.colormaps["viridis"]
        expected = (cmap(norm(data)) * 255).astype(np.uint8)
        np.testing.assert_array_equal(decoded, expected)


class TestAgentPortrayalNoneGuard:
    """When both agent_portrayal and raster_portrayal are None and a RasterLayer exists, raise ValueError."""

    def test_agent_portrayal_none_raises_clear_error(self):
        data = np.array([[10, 20], [30, 40]], dtype=float)
        model, _ = _make_model_with_raster(data, band_name="a")

        mm = MapModule(
            portrayal_method=None,
            tiles=xyz.OpenStreetMap.Mapnik,
            raster_portrayal=None,
        )
        with pytest.raises(
            ValueError,
            match=r"neither 'raster_portrayal' nor 'agent_portrayal' was provided",
        ):
            mm.render(model)


class TestRenderByteIdentitySnapshot:
    """Byte-identity snapshot test for rendering refactor.

    Ensures that internal separation into _RasterRenderer and _VectorRenderer
    produces bit-for-bit identical outputs for both legacy and new portrayal paths.
    """

    @pytest.fixture
    def fixture_model(self):
        model = mesa.Model()
        model.space = mg.GeoSpace(crs="epsg:4326", warn_crs_conversion=False)

        # 1. Raster layer
        rl = mg.RasterLayer(
            2, 2, crs="epsg:4326", total_bounds=[0, 0, 2, 2], model=model
        )
        rl.apply_raster(np.array([[[10, 20], [30, 40]]]))
        model.space.add_layer(rl, name="grid")

        # 2. Vector GeoDataFrame layer
        gdf = gpd.GeoDataFrame(
            geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 0)])],
            crs="epsg:4326",
        )
        model.space.add_layer(gdf)

        # 3. Agents
        creator = mg.AgentCreator(agent_class=mg.GeoAgent, model=model, crs="epsg:4326")
        pa = creator.create_agent(Point(0.5, 0.5))
        pya = creator.create_agent(Polygon([(0, 0), (2, 0), (2, 2), (0, 0)]))
        model.space.add_agents([pa, pya])

        return model

    def test_legacy_path_snapshot(self, fixture_model):
        def legacy_p(agent_or_cell):
            if isinstance(agent_or_cell, mg.Cell):
                v = agent_or_cell.attribute_0
                return (v, v, v, 255)
            if isinstance(agent_or_cell.geometry, Point):
                return {
                    "marker_type": "Circle",
                    "radius": 10,
                    "color": "red",
                    "description": "point",
                }
            return {"color": "blue", "weight": 2, "description": "poly"}

        mm = MapModule(portrayal_method=legacy_p, tiles=xyz.OpenStreetMap.Mapnik)
        out = mm.render(fixture_model)

        decoded = _decode_data_url_to_rgba(out["layers"]["rasters"][0]["url"])
        # Legacy to_image+write_png normalises float data by per-channel max:
        # 10/40*255 ≈ 63, 20/40*255 ≈ 127, etc. The new portrayal path avoids this.
        expected_rgba = np.array(
            [
                [[63, 63, 63, 255], [127, 127, 127, 255]],
                [[191, 191, 191, 255], [255, 255, 255, 255]],
            ],
            dtype=np.uint8,
        )
        np.testing.assert_array_equal(decoded, expected_rgba)
        assert out["layers"]["rasters"][0]["bounds"] == [[0.0, 0.0], [2.0, 2.0]]
        assert out["layers"]["total_bounds"] == [[0.0, 0.0], [2.0, 2.0]]
        assert len(out["layers"]["vectors"]) == 1
        assert len(out["agents"][0]["features"]) == 1
        assert out["agents"][0]["features"][0]["properties"]["style"] == {
            "color": "#0000ff",
            "weight": 2,
        }
        assert len(out["agents"][1]) == 1
        assert out["agents"][1][0].location == [0.5, 0.5]
        assert out["agents"][1][0].radius == 10
        assert out["agents"][1][0].color == "#ff0000"

    def test_new_portrayal_path_snapshot(self, fixture_model):
        def agent_p(a):
            if isinstance(a.geometry, Point):
                return {
                    "marker_type": "Circle",
                    "radius": 10,
                    "color": "red",
                    "description": "point",
                }
            return {"color": "blue", "weight": 2, "description": "poly"}

        mm = MapModule(
            portrayal_method=agent_p,
            tiles=xyz.OpenStreetMap.Mapnik,
            raster_portrayal=[RasterPortrayal(layer="grid", band="attribute_0")],
        )
        out = mm.render(fixture_model)

        decoded = _decode_data_url_to_rgba(out["layers"]["rasters"][0]["url"])
        data = np.array([[10, 20], [30, 40]], dtype=float)
        norm = matplotlib.colors.Normalize(vmin=10, vmax=40)
        cmap = matplotlib.colormaps["viridis"]
        expected_rgba = (cmap(norm(data)) * 255).astype(np.uint8)
        np.testing.assert_array_equal(decoded, expected_rgba)
        assert out["layers"]["rasters"][0]["bounds"] == [[0.0, 0.0], [2.0, 2.0]]
        assert out["layers"]["total_bounds"] == [[0.0, 0.0], [2.0, 2.0]]
        assert len(out["layers"]["vectors"]) == 1
        assert len(out["agents"][0]["features"]) == 1
        assert out["agents"][0]["features"][0]["properties"]["style"] == {
            "color": "#0000ff",
            "weight": 2,
        }
        assert len(out["agents"][1]) == 1
        assert out["agents"][1][0].location == [0.5, 0.5]
        assert out["agents"][1][0].radius == 10
        assert out["agents"][1][0].color == "#ff0000"


class TestLiveCellAttributeMutation:
    """Mutating cell attributes between render calls must be reflected in output."""

    def test_cell_attribute_mutation_reflected(self):
        data = np.array([[10.0, 20.0], [30.0, 40.0]])
        model, layer = _make_model_with_raster(data, band_name="elevation")
        style = RasterStyle(cmap="viridis", vmin=0, vmax=100)
        mm = MapModule(
            portrayal_method=lambda _: {},
            tiles=xyz.OpenStreetMap.Mapnik,
            raster_portrayal=lambda ln, bn: style,
        )

        out1 = mm.render(model)
        decoded1 = _decode_data_url_to_rgba(out1["layers"]["rasters"][0]["url"])

        # Mutate cell attribute directly
        layer.cells[0][1].elevation = 99.0

        out2 = mm.render(model)
        decoded2 = _decode_data_url_to_rgba(out2["layers"]["rasters"][0]["url"])

        assert not np.array_equal(decoded1, decoded2)
        cmap = matplotlib.colormaps["viridis"]
        norm = matplotlib.colors.Normalize(vmin=0, vmax=100)
        expected_pixel = (np.array(cmap(norm(99.0))) * 255).astype(np.uint8)
        np.testing.assert_array_equal(decoded2[0, 0], expected_pixel)


class TestPortrayalDictNotMutated:
    """Portrayal dict returned by agent_portrayal must not be mutated in-place."""

    def test_portrayal_dict_not_mutated_across_agents(self):
        model = mesa.Model()
        model.space = mg.GeoSpace(crs="epsg:4326")
        creator = mg.AgentCreator(agent_class=mg.GeoAgent, model=model, crs="epsg:4326")
        agent1 = creator.create_agent(Point(1.0, 2.0))
        agent2 = creator.create_agent(Point(3.0, 4.0))
        model.space.add_agents([agent1, agent2])

        shared_dict = {
            "marker_type": "CircleMarker",
            "radius": 15,
            "color": "red",
            "fillColor": "blue",
            "description": "shared_popup",
        }

        def agent_p(_):
            return shared_dict

        mm = MapModule(portrayal_method=agent_p, tiles=xyz.OpenStreetMap.Mapnik)
        out = mm.render(model)

        assert shared_dict["marker_type"] == "CircleMarker"
        assert shared_dict["description"] == "shared_popup"
        assert shared_dict["radius"] == 15
        assert shared_dict["fillColor"] == "blue"

        markers = out["agents"][1]
        assert len(markers) == 2
        assert isinstance(markers[0], ipyleaflet.CircleMarker)
        assert isinstance(markers[1], ipyleaflet.CircleMarker)
        assert markers[0].radius == markers[1].radius == 15
        assert markers[0].color == markers[1].color == "#ff0000"
        assert markers[0].fill_color == markers[1].fill_color == "#0000ff"


class TestVectorColorNormalization:
    """Test matplotlib color normalization to CSS hex strings in _VectorRenderer."""

    def test_css_color_utility_directly(self):
        css = gc._VectorRenderer._css_color
        assert css("tab:blue") == "#1f77b4"
        assert css("C0") == "#1f77b4"
        assert css("C1") == "#ff7f0e"
        assert css("xkcd:sky blue") == "#75bbfd"
        assert css("red") == "#ff0000"
        assert css("#123456") == "#123456"
        assert css((1.0, 0.0, 0.0)) == "#ff0000"
        assert css((0.0, 1.0, 0.0, 0.5)) == "#00ff0080"
        assert css("#ff000080") == "#ff000080"
        assert css(None) is None
        assert css("transparent") == "transparent"

    def test_point_marker_color_and_fillcolor_normalized(self):
        model = mesa.Model()
        model.space = mg.GeoSpace(crs="epsg:4326")
        creator = mg.AgentCreator(agent_class=mg.GeoAgent, model=model, crs="epsg:4326")
        agent = creator.create_agent(Point(1.0, 2.0))
        model.space.add_agents([agent])

        def agent_p(_):
            return {
                "marker_type": "Circle",
                "color": "tab:blue",
                "fillColor": "C0",
            }

        mm = MapModule(portrayal_method=agent_p, tiles=xyz.OpenStreetMap.Mapnik)
        out = mm.render(model)
        marker = out["agents"][1][0]
        assert marker.color == "#1f77b4"
        assert marker.fill_color == "#1f77b4"

    def test_circlemarker_color_normalized(self):
        model = mesa.Model()
        model.space = mg.GeoSpace(crs="epsg:4326")
        creator = mg.AgentCreator(agent_class=mg.GeoAgent, model=model, crs="epsg:4326")
        agent = creator.create_agent(Point(1.0, 2.0))
        model.space.add_agents([agent])

        def agent_p(_):
            return {
                "marker_type": "CircleMarker",
                "color": "C2",
                "fillColor": "red",
            }

        mm = MapModule(portrayal_method=agent_p, tiles=xyz.OpenStreetMap.Mapnik)
        out = mm.render(model)
        marker = out["agents"][1][0]
        assert marker.color == "#2ca02c"
        assert marker.fill_color == "#ff0000"

    def test_polygon_color_and_fillcolor_normalized(self):
        model = mesa.Model()
        model.space = mg.GeoSpace(crs="epsg:4326")
        creator = mg.AgentCreator(agent_class=mg.GeoAgent, model=model, crs="epsg:4326")
        poly_agent = creator.create_agent(Polygon([(0, 0), (1, 0), (1, 1), (0, 0)]))
        model.space.add_agents([poly_agent])

        def agent_p(_):
            return {
                "color": "xkcd:sky blue",
                "fillColor": "tab:orange",
                "weight": 3,
            }

        mm = MapModule(portrayal_method=agent_p, tiles=xyz.OpenStreetMap.Mapnik)
        out = mm.render(model)
        style = out["agents"][0]["features"][0]["properties"]["style"]
        assert style["color"] == "#75bbfd"
        assert style["fillColor"] == "#ff7f0e"
        assert style["weight"] == 3

    def test_polygon_fill_color_is_renamed_for_leaflet(self):
        model = mesa.Model()
        model.space = mg.GeoSpace(crs="epsg:4326")
        creator = mg.AgentCreator(agent_class=mg.GeoAgent, model=model, crs="epsg:4326")
        polygon = Polygon([(0, 0), (1, 0), (1, 1), (0, 0)])
        model.space.add_agents([creator.create_agent(polygon)])

        mm = MapModule(lambda _: {"fill_color": "tab:orange"}, xyz.OpenStreetMap.Mapnik)
        out = mm.render(model)
        style = out["agents"][0]["features"][0]["properties"]["style"]
        assert style == {"fillColor": "#ff7f0e"}

    def test_none_and_css_keyword_preserved(self):
        model = mesa.Model()
        model.space = mg.GeoSpace(crs="epsg:4326")
        creator = mg.AgentCreator(agent_class=mg.GeoAgent, model=model, crs="epsg:4326")
        poly_agent = creator.create_agent(Polygon([(0, 0), (1, 0), (1, 1), (0, 0)]))
        model.space.add_agents([poly_agent])

        def agent_p(_):
            return {
                "color": None,
                "fillColor": "transparent",
            }

        mm = MapModule(portrayal_method=agent_p, tiles=xyz.OpenStreetMap.Mapnik)
        out = mm.render(model)
        style = out["agents"][0]["features"][0]["properties"]["style"]
        assert style["color"] is None
        assert style["fillColor"] == "transparent"


class TestColormapObject:
    """A Colormap object works without being registered with Matplotlib."""

    def test_unregistered_colormap_instance_renders(self):
        data = np.array([[10.0, 20.0], [30.0, 40.0]])
        model, _ = _make_model_with_raster(data, band_name="val")
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
            "unregistered", ["red", "blue"]
        )
        style = RasterStyle(cmap=cmap, vmin=0, vmax=100)

        rasters = _render_rasters(model, lambda ln, bn: style)
        decoded = _decode_data_url_to_rgba(rasters[0]["url"])
        expected = (np.array(cmap(0.1)) * 255).astype(np.uint8)
        np.testing.assert_array_equal(decoded[0, 0], expected)


class TestVminVmaxOrdering:
    """Inverted normalization bounds fail loudly instead of blanking the map."""

    def test_vmin_above_the_data_raises(self):
        data = np.array([[10.0, 20.0], [30.0, 40.0]])
        model, _ = _make_model_with_raster(data, band_name="val")

        with pytest.raises(ValueError, match=r"'val'.*'vmin' \(50\).*'vmax' \(40.0\)"):
            _render_rasters(model, lambda ln, bn: RasterStyle(vmin=50))

    def test_equal_bounds_still_render(self):
        data = np.array([[10.0, 10.0], [10.0, 10.0]])
        model, _ = _make_model_with_raster(data, band_name="val")

        rasters = _render_rasters(model, lambda ln, bn: RasterStyle(vmin=10, vmax=10))
        assert len(rasters) == 1


class TestNorm:
    """A Matplotlib norm replaces vmin/vmax and is never changed by rendering."""

    @staticmethod
    def _render(model, style):
        rasters = _render_rasters(model, lambda ln, bn: style)
        return _decode_data_url_to_rgba(rasters[0]["url"])

    def test_log_norm_pixel_exact(self):
        data = np.array([[1.0, 10.0], [100.0, 1000.0]])
        model, _ = _make_model_with_raster(data)
        norm = matplotlib.colors.LogNorm(vmin=1, vmax=1000)

        decoded = self._render(model, RasterStyle(norm=norm))

        # Each value is 10 times the last, so the colours are evenly spaced.
        steps = np.array([[0, 1 / 3], [2 / 3, 1]])
        expected = (matplotlib.colormaps["viridis"](steps) * 255).astype(np.uint8)
        np.testing.assert_array_equal(decoded, expected)

    def test_boundary_norm_colours_categories(self):
        data = np.array([[0.0, 1.0], [2.0, np.nan]])
        model, _ = _make_model_with_raster(data)
        style = RasterStyle(
            cmap=matplotlib.colors.ListedColormap(["red", "lime", "blue"]),
            norm=matplotlib.colors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5], ncolors=3),
        )

        decoded = self._render(model, style)

        assert decoded[0, 0].tolist() == [255, 0, 0, 255]
        assert decoded[0, 1].tolist() == [0, 255, 0, 255]
        assert decoded[1, 0].tolist() == [0, 0, 255, 255]
        assert decoded[1, 1, 3] == 0

    def test_unset_limits_follow_the_data_at_each_step(self):
        model, layer = _make_model_with_raster(np.array([[0.0, 10.0]]), band_name="v")
        norm = matplotlib.colors.Normalize()
        style = RasterStyle(norm=norm)
        self._render(model, style)

        layer.cells[1][0].v = 1000.0
        layer.cells[0][0].v = 500.0
        decoded = self._render(model, style)

        assert (norm.vmin, norm.vmax) == (None, None)
        viridis = matplotlib.colormaps["viridis"]
        expected = (viridis(np.array([[0.0, 1.0]])) * 255).astype(np.uint8)
        np.testing.assert_array_equal(decoded, expected)

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    @pytest.mark.parametrize(
        "style", [RasterStyle(), RasterStyle(norm=matplotlib.colors.Normalize())]
    )
    def test_invalid_cells_do_not_affect_the_limits(self, bad, style):
        model, _ = _make_model_with_raster(np.array([[0.0, 10.0, bad]]))

        decoded = self._render(model, style)

        viridis = matplotlib.colormaps["viridis"]
        expected = (viridis(np.array([0.0, 1.0])) * 255).astype(np.uint8)
        np.testing.assert_array_equal(decoded[0, :2], expected)
        assert decoded[0, 2, 3] == 0


class TestListPortrayal:
    """The list decides which rasters reach the map, and which one is on top."""

    @staticmethod
    def _model():
        model = mesa.Model()
        model.space = mg.GeoSpace(crs="epsg:4326", warn_crs_conversion=False)
        bounds = [0, 10, 2, 13]
        for name in ("first", "second", "third"):
            layer = RasterLayer(1, 1, "epsg:4326", bounds, model)
            layer.set_band("v", 1.0)
            model.space.add_layer(layer, name=name)
        pixel = np.array([10, 20, 30, 255], np.uint8).reshape(4, 1, 1)
        model.space.add_layer(ImageLayer(pixel, "epsg:4326", bounds), name="photo")
        return model

    portrayal: ClassVar = [
        RasterPortrayal(layer="photo"),
        RasterPortrayal(layer="third", band="v", style=_flat("blue")),
        RasterPortrayal(layer="first", band="v", style=_flat("red")),
    ]
    expected: ClassVar = [[10, 20, 30, 255], [0, 0, 255, 255], [255, 0, 0, 255]]

    def test_overlays_follow_the_list_across_layers(self):
        rasters = _render_rasters(self._model(), self.portrayal)

        pixels = [_decode_data_url_to_rgba(r["url"])[0, 0].tolist() for r in rasters]
        assert pixels == self.expected
        assert [r["bounds"] for r in rasters] == [[[10, 0], [13, 2]]] * 3

    def test_map_draws_rasters_in_list_order_below_agents(self):
        model = self._model()
        creator = mg.AgentCreator(agent_class=mg.GeoAgent, model=model, crs="epsg:4326")
        model.space.add_agents([creator.create_agent(Point(1.0, 11.0))])
        component = make_geospace_component(
            lambda _: {"color": "red"}, raster_portrayal=self.portrayal
        )

        _, rc = solara.render(component(model), handle_error=False)
        layers = rc.find(ipyleaflet.Map).widget.layers
        rc.close()

        overlays = [x for x in layers if isinstance(x, ipyleaflet.ImageOverlay)]
        pixels = [_decode_data_url_to_rgba(x.url)[0, 0].tolist() for x in overlays]
        assert pixels == self.expected
        assert isinstance(layers[0], ipyleaflet.TileLayer)
        assert isinstance(layers[-1], ipyleaflet.Circle)


class TestMissingAgentPortrayalWarns:
    """A space with agents and no agent_portrayal warns once, not silently."""

    @staticmethod
    def _model_with_agent():
        model = mesa.Model()
        model.space = mg.GeoSpace(crs="epsg:4326")
        creator = mg.AgentCreator(agent_class=mg.GeoAgent, model=model, crs="epsg:4326")
        model.space.add_agents([creator.create_agent(Point(1.0, 2.0))])
        return model

    def test_warns_when_agents_present_and_no_portrayal(self):
        model = self._model_with_agent()
        mm = MapModule(portrayal_method=None, tiles=xyz.OpenStreetMap.Mapnik)

        with pytest.warns(UserWarning, match="no 'agent_portrayal' was provided"):
            mm.render(model)

    def test_warns_once_across_renders(self):
        model = self._model_with_agent()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(3):
                MapModule(portrayal_method=None, tiles=xyz.OpenStreetMap.Mapnik).render(
                    model
                )
            relevant = [w for w in caught if "agent_portrayal" in str(w.message)]
        assert len(relevant) == 1

    def test_no_warning_when_space_has_no_agents(self):
        data = np.array([[10.0, 20.0], [30.0, 40.0]])
        model, _ = _make_model_with_raster(data, band_name="val")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _render_rasters(model, lambda ln, bn: RasterStyle())
            relevant = [w for w in caught if "agent_portrayal" in str(w.message)]
        assert relevant == []

    def test_no_warning_when_portrayal_given(self):
        model = self._model_with_agent()
        mm = MapModule(
            portrayal_method=lambda _: {"color": "red"},
            tiles=xyz.OpenStreetMap.Mapnik,
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mm.render(model)
            relevant = [w for w in caught if "agent_portrayal" in str(w.message)]
        assert relevant == []


class TestMarkerAlphaRouting:
    """Marker alpha travels as opacity; the GeoJSON path keeps 8-digit hex."""

    @staticmethod
    def _render_marker(portrayal):
        model = mesa.Model()
        model.space = mg.GeoSpace(crs="epsg:4326")
        creator = mg.AgentCreator(agent_class=mg.GeoAgent, model=model, crs="epsg:4326")
        model.space.add_agents([creator.create_agent(Point(1.0, 2.0))])
        mm = MapModule(
            portrayal_method=lambda _: portrayal, tiles=xyz.OpenStreetMap.Mapnik
        )
        return mm.render(model)["agents"][1][0]

    def test_translucent_color_split_into_opacity(self):
        marker = self._render_marker(
            {
                "marker_type": "Circle",
                "color": "#ff000080",
                "fillColor": (0.0, 0.0, 1.0, 0.25),
            }
        )
        assert marker.color == "#ff0000"
        assert marker.opacity == pytest.approx(128 / 255)
        assert marker.fill_color == "#0000ff"
        assert marker.fill_opacity == pytest.approx(0.25)

    def test_opaque_color_leaves_opacity_at_default(self):
        marker = self._render_marker({"marker_type": "Circle", "color": "red"})
        assert marker.color == "#ff0000"
        assert marker.opacity == 1.0

    def test_explicit_opacity_not_overridden(self):
        marker = self._render_marker(
            {"marker_type": "Circle", "color": "#ff000080", "opacity": 0.9}
        )
        assert marker.opacity == pytest.approx(0.9)

    def test_geojson_path_keeps_eight_digit_hex(self):
        model = mesa.Model()
        model.space = mg.GeoSpace(crs="epsg:4326")
        creator = mg.AgentCreator(agent_class=mg.GeoAgent, model=model, crs="epsg:4326")
        model.space.add_agents(
            [creator.create_agent(Polygon([(0, 0), (1, 0), (1, 1), (0, 0)]))]
        )
        mm = MapModule(
            portrayal_method=lambda _: {"fillColor": (0.0, 1.0, 0.0, 0.5)},
            tiles=xyz.OpenStreetMap.Mapnik,
        )
        style = mm.render(model)["agents"][0]["features"][0]["properties"]["style"]
        assert style["fillColor"] == "#00ff0080"


class TestReprojectedRasterPixelExact:
    """The uint8 cast must happen after to_crs, which discards earlier casts."""

    @staticmethod
    def _mercator_model(data):
        model = mesa.Model()
        model.space = mg.GeoSpace(crs="epsg:3857", warn_crs_conversion=False)
        h, w = data.shape
        layer = RasterLayer(
            w,
            h,
            crs="epsg:3857",
            total_bounds=[0, 0, 1_000_000, 1_000_000],
            model=model,
        )
        layer.set_band("val", data)
        model.space.add_layer(layer, name="merc")
        return model, layer

    def test_reprojected_render_matches_cast_after_warp(self):
        data = np.array([[0.0, 25.0, 50.0], [75.0, 100.0, 10.0], [90.0, 40.0, 60.0]])
        model, layer = self._mercator_model(data)
        style = RasterStyle(cmap="viridis", vmin=0, vmax=100, alpha=0.8)

        rasters = _render_rasters(model, lambda ln, bn: style)
        assert len(rasters) == 1
        decoded = _decode_data_url_to_rgba(rasters[0]["url"])

        cmap = matplotlib.colormaps["viridis"]
        norm = matplotlib.colors.Normalize(vmin=0, vmax=100)
        rgba = cmap(norm(layer.get_band("val")))
        rgba[..., 3] *= style.alpha
        warped = ImageLayer(
            values=np.clip(rgba, 0, 1).transpose([2, 0, 1]),
            crs=layer.crs,
            total_bounds=layer.total_bounds,
        ).to_crs("epsg:4326")
        expected = (np.clip(warped.values.transpose([1, 2, 0]), 0, 1) * 255).astype(
            np.uint8
        )

        np.testing.assert_array_equal(decoded, expected)

    def test_reprojection_actually_warped(self):
        """Guard the guard: a no-op transform would make the test above vacuous."""
        data = np.array([[0.0, 50.0], [100.0, 25.0]])
        model, _ = self._mercator_model(data)

        rasters = _render_rasters(model, lambda ln, bn: RasterStyle(vmin=0, vmax=100))
        bounds = rasters[0]["bounds"]
        assert bounds != [[0, 0], [1_000_000, 1_000_000]]
        assert -90 < bounds[0][0] < 90
        assert -180 < bounds[0][1] < 180


class TestMarkerOverridePoint:
    """MapModule._get_marker stays an override point after the renderer split."""

    @staticmethod
    def _model_with_point():
        model = mesa.Model()
        model.space = mg.GeoSpace(crs="epsg:4326")
        creator = mg.AgentCreator(agent_class=mg.GeoAgent, model=model, crs="epsg:4326")
        model.space.add_agents([creator.create_agent(Point(1.0, 2.0))])
        return model

    def test_subclass_override_is_called(self):
        class SentinelError(Exception):
            pass

        class OverridingMap(MapModule):
            def _get_marker(self, location, properties):
                raise SentinelError

        mm = OverridingMap(
            portrayal_method=lambda _: {"color": "red"},
            tiles=xyz.OpenStreetMap.Mapnik,
        )
        with pytest.raises(SentinelError):
            mm.render(self._model_with_point())

    def test_override_return_value_reaches_output(self):
        sentinel = object()

        class SentinelMap(MapModule):
            def _get_marker(self, location, properties):
                return sentinel

        mm = SentinelMap(
            portrayal_method=lambda _: {"color": "red"},
            tiles=xyz.OpenStreetMap.Mapnik,
        )
        assert mm.render(self._model_with_point())["agents"][1] == [sentinel]

    def test_subclass_can_extend_default(self):
        class TitledMap(MapModule):
            def _get_marker(self, location, properties):
                marker = super()._get_marker(location, properties)
                marker.title = "custom"
                return marker

        mm = TitledMap(
            portrayal_method=lambda _: {"color": "red"},
            tiles=xyz.OpenStreetMap.Mapnik,
        )
        marker = mm.render(self._model_with_point())["agents"][1][0]
        assert marker.title == "custom"
        assert marker.color == "#ff0000"


class TestCircleRadiusDefault:
    """Without a marker type the radius is always 5, as before raster_portrayal."""

    @staticmethod
    def _render_marker(portrayal):
        model = mesa.Model()
        model.space = mg.GeoSpace(crs="epsg:4326")
        creator = mg.AgentCreator(agent_class=mg.GeoAgent, model=model, crs="epsg:4326")
        model.space.add_agents([creator.create_agent(Point(1.0, 2.0))])
        mm = MapModule(
            portrayal_method=lambda _: portrayal, tiles=xyz.OpenStreetMap.Mapnik
        )
        return mm.render(model)["agents"][1][0]

    def test_absent_marker_type_gets_radius_five(self):
        assert self._render_marker({"color": "red"}).radius == 5

    def test_explicit_circle_keeps_ipyleaflet_default(self):
        marker = self._render_marker({"marker_type": "Circle", "color": "red"})
        assert marker.radius == ipyleaflet.Circle().radius

    @pytest.mark.parametrize("radius", [12, 2.5, "2", None])
    def test_radius_without_marker_type_is_replaced(self, radius):
        assert self._render_marker({"radius": radius, "color": "red"}).radius == 5

    def test_radius_with_marker_type_is_used(self):
        marker = self._render_marker({"marker_type": "Circle", "radius": 12})
        assert marker.radius == 12

    @pytest.mark.parametrize("fill", [(255, 0, 0), "Light Blue", "rgb(255 0 0 / 50%)"])
    def test_unreadable_fillcolor_is_ignored(self, fill):
        assert self._render_marker({"fillColor": fill}).fill_color is None

    @pytest.mark.parametrize("color", ["none", "#ff000080"])
    def test_color_does_not_change_icon_opacity(self, color):
        for icon in (
            {"marker_type": "Marker"},
            {"marker_type": "AwesomeIcon", "name": "bus"},
            {"marker_type": "Icon", "icon_url": "bus.png"},
        ):
            assert self._render_marker({**icon, "color": color}).opacity == 1.0


class TestNoneAndTransparentPassthrough:
    """'none' and 'transparent' are not interchangeable with #00000000 in Leaflet."""

    @pytest.mark.parametrize("keyword", ["none", "transparent", "None", " none "])
    def test_css_color_passes_keyword_through(self, keyword):
        assert gc._VectorRenderer._css_color(keyword) == keyword

    def test_geojson_path_keeps_none(self):
        model = mesa.Model()
        model.space = mg.GeoSpace(crs="epsg:4326")
        creator = mg.AgentCreator(agent_class=mg.GeoAgent, model=model, crs="epsg:4326")
        model.space.add_agents(
            [creator.create_agent(Polygon([(0, 0), (1, 0), (1, 1), (0, 0)]))]
        )
        mm = MapModule(
            portrayal_method=lambda _: {"color": "none", "fillColor": "transparent"},
            tiles=xyz.OpenStreetMap.Mapnik,
        )
        style = mm.render(model)["agents"][0]["features"][0]["properties"]["style"]
        assert style["color"] == "none"
        assert style["fillColor"] == "transparent"


class TestRasterPortrayalForwarding:
    """raster_portrayal is forwarded only when set, and does reach MapModule."""

    @staticmethod
    def _render_component(mocker, **component_kwargs):
        model = mesa.Model()
        mocker.patch.object(mesa.Model, "__new__", return_value=model)
        mocker.patch.object(mesa.Model, "__init__", return_value=None)
        solara.render(
            SolaraViz(
                model,
                components=[
                    make_geospace_component({"color": "gray"}, **component_kwargs)
                ],
            )
        )
        return model

    def test_portrayal_reaches_geospace_leaflet_and_mapmodule(self, mocker):
        leaflet_spy = mocker.spy(mgv.components.geospace_component, "GeoSpaceLeaflet")
        mapmodule_spy = mocker.spy(mgv.components.geospace_component, "MapModule")
        portrayal = [RasterPortrayal(layer="terrain", band="elevation")]

        model = self._render_component(mocker, raster_portrayal=portrayal)

        leaflet_spy.assert_called_with(
            model,
            {"color": "gray"},
            None,
            xyz.OpenStreetMap.Mapnik,
            raster_portrayal=portrayal,
        )
        assert mapmodule_spy.call_args.kwargs["raster_portrayal"] is portrayal

    def test_default_call_omits_the_keyword(self, mocker):
        leaflet_spy = mocker.spy(mgv.components.geospace_component, "GeoSpaceLeaflet")

        model = self._render_component(mocker)

        leaflet_spy.assert_called_with(
            model, {"color": "gray"}, None, xyz.OpenStreetMap.Mapnik
        )
        assert "raster_portrayal" not in leaflet_spy.call_args.kwargs


class TestPortrayalDictReuse:
    """A portrayal dict survives rendering and renders identically every time."""

    @staticmethod
    def _model_with_point():
        model = mesa.Model()
        model.space = mg.GeoSpace(crs="epsg:4326")
        creator = mg.AgentCreator(agent_class=mg.GeoAgent, model=model, crs="epsg:4326")
        model.space.add_agents([creator.create_agent(Point(1.0, 2.0))])
        return model

    def test_same_dict_rendered_twice_is_stable(self):
        portrayal = {"marker_type": "CircleMarker", "color": "red", "radius": 7}
        before = dict(portrayal)
        model = self._model_with_point()
        mm = MapModule(
            portrayal_method=lambda _: portrayal, tiles=xyz.OpenStreetMap.Mapnik
        )

        first = mm.render(model)["agents"][1][0]
        second = mm.render(model)["agents"][1][0]

        assert portrayal == before
        assert "marker_type" in portrayal
        assert type(first) is type(second)
        assert (first.color, first.radius) == (second.color, second.radius)

    def test_default_marker_dict_keeps_its_keys(self):
        portrayal = {"color": "red"}
        before = dict(portrayal)
        model = self._model_with_point()
        mm = MapModule(
            portrayal_method=lambda _: portrayal, tiles=xyz.OpenStreetMap.Mapnik
        )

        first = mm.render(model)["agents"][1][0]
        second = mm.render(model)["agents"][1][0]

        assert portrayal == before
        assert "marker_type" not in portrayal
        assert first.radius == second.radius == 5
