import geopandas as gpd
import ipyleaflet
import mesa
import solara
import xyzservices
from mesa.visualization.solara_viz import SolaraViz
from shapely.geometry import box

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


def test_vector_layer_is_drawn():
    model = mesa.Model()
    model.space = mg.GeoSpace(crs="epsg:4326")
    park = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="epsg:4326")
    model.space.add_layer(park)

    component = make_geospace_component(lambda agent: {"color": "gray"})
    _, rc = solara.render(component(model), handle_error=False)
    try:
        layers = rc.find(ipyleaflet.Map).widget.layers
        drawn = [
            feature["geometry"]
            for layer in layers
            if isinstance(layer, ipyleaflet.GeoJSON)
            for feature in layer.data.get("features", [])
        ]
    finally:
        rc.close()

    assert drawn == [park.__geo_interface__["features"][0]["geometry"]]
