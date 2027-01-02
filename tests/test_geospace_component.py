import ipyleaflet
import mesa
import pytest
import solara
import xyzservices
from mesa.visualization.solara_viz import SolaraViz
from shapely.geometry import Point

import mesa_geo as mg
import mesa_geo.visualization as mgv
from mesa_geo.visualization import make_geospace_component


def test_geospace_component(mocker):
    mock_geospace_component = mocker.spy(
        mgv.components.geospace_component, "GeoSpaceLeaflet"
    )

    model = mesa.Model()
    mocker.patch.object(mesa.Model, "__new__", return_value=model)
    mocker.patch.object(mesa.Model, "__init__", return_value=None)

    agent_portrayal = {
        "Shape": "circle",
        "color": "gray",
    }
    # initialize with space drawer unspecified (use default)
    # component must be rendered for code to run
    solara.render(
        SolaraViz(model, components=[make_geospace_component(agent_portrayal)])
    )
    # should call default method with class instance and agent portrayal
    mock_geospace_component.assert_called_with(
        model, agent_portrayal, None, xyzservices.providers.OpenStreetMap.Mapnik
    )


@pytest.mark.parametrize("view", [None, [18.5, 73.8]])
def test_empty_space_center(view):
    model = mesa.Model()
    model.space = mg.GeoSpace()
    component = make_geospace_component(lambda agent: {}, view=view)
    _, context = solara.render(component(model), handle_error=False)
    try:
        center = context.find(ipyleaflet.Map).widget.center
        assert list(center) == ([0, 0] if view is None else view)
    finally:
        context.close()


@pytest.mark.parametrize("crs", ["epsg:4326", "epsg:3857"])
def test_populated_space_center_uses_lat_lon_midpoint(crs):
    model = mesa.Model()
    model.space = mg.GeoSpace(crs=crs, warn_crs_conversion=False)
    agents = [
        mg.GeoAgent(model, Point(10, 20), crs="epsg:4326"),
        mg.GeoAgent(model, Point(30, 60), crs="epsg:4326"),
    ]
    model.space.add_agents(agents)
    component = make_geospace_component(lambda agent: {})
    _, context = solara.render(component(model), handle_error=False)
    try:
        center = context.find(ipyleaflet.Map).widget.center
        assert list(center) == pytest.approx([40.0, 20.0])
    finally:
        context.close()


def test_space_center_after_removing_last_agent():
    model = mesa.Model()
    model.space = mg.GeoSpace(crs="epsg:4326")
    agent = mg.GeoAgent(model, Point(10, 20), crs="epsg:4326")
    model.space.add_agents(agent)
    model.space.remove_agent(agent)
    assert model.space.total_bounds is None
    component = make_geospace_component(lambda agent: {})
    _, context = solara.render(component(model), handle_error=False)
    try:
        center = context.find(ipyleaflet.Map).widget.center
        assert list(center) == [0, 0]
    finally:
        context.close()
