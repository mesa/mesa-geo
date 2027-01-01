import copy
import random
import re
import unittest
import warnings

import geopandas as gpd
import mesa
import numpy as np
import pytest
from shapely.geometry import Point, Polygon

import mesa_geo as mg


class TestGeoSpace(unittest.TestCase):
    def setUp(self) -> None:
        self.model = mesa.Model()
        self.model.space = mg.GeoSpace(crs="epsg:4326")
        self.agent_creator = mg.AgentCreator(
            agent_class=mg.GeoAgent, model=self.model, crs="epsg:3857"
        )
        self.geometries = [Point(1, 1)] * 7
        self.agents = [
            self.agent_creator.create_agent(
                geometry=geometry,
            )
            for geometry in self.geometries
        ]
        self.polygon_agent = mg.GeoAgent(
            model=self.model,
            geometry=Polygon([(0, 0), (0, 2), (2, 2), (2, 0)]),
            crs="epsg:3857",
        )
        self.touching_agent = mg.GeoAgent(
            model=self.model,
            geometry=Polygon([(2, 0), (2, 2), (4, 2), (4, 0)]),
            crs="epsg:3857",
        )
        self.disjoint_agent = mg.GeoAgent(
            model=self.model,
            geometry=Polygon([(10, 10), (10, 12), (12, 12), (12, 10)]),
            crs="epsg:3857",
        )
        self.image_layer = mg.ImageLayer(
            values=np.random.uniform(low=0, high=255, size=(3, 500, 500)),
            crs="epsg:4326",
            total_bounds=[
                -122.26638888878,
                42.855833333,
                -121.94972222209202,
                43.01472222189958,
            ],
        )
        self.vector_layer = gpd.GeoDataFrame(
            {"name": ["point_1", "point_2"], "geometry": [Point(1, 2), Point(2, 1)]},
            crs="epsg:4326",
        )
        self.geo_space = mg.GeoSpace()
        self.geo_space_with_different_crs = mg.GeoSpace(crs="epsg:2283")

    def tearDown(self) -> None:
        pass

    def test_add_agents_with_the_same_crs(self):
        self.assertEqual(len(self.geo_space.agents), 0)
        self.geo_space.add_agents(self.agents)
        self.assertEqual(len(self.geo_space.agents), len(self.agents))

        for agent in self.geo_space.agents:
            self.assertEqual(agent.crs, self.geo_space.crs)

    def test_add_agents_with_different_crs(self):
        self.assertEqual(len(self.geo_space_with_different_crs.agents), 0)
        with self.assertWarns(Warning):
            self.geo_space_with_different_crs.add_agents(self.agents)

        self.geo_space_with_different_crs.warn_crs_conversion = False
        # assert no warning
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.geo_space_with_different_crs.add_agents(self.agents)

        self.geo_space_with_different_crs.add_agents(self.agents)
        self.assertEqual(
            len(self.geo_space_with_different_crs.agents), len(self.agents)
        )

        for agent in self.geo_space_with_different_crs.agents:
            self.assertEqual(agent.crs, self.geo_space_with_different_crs.crs)

    def test_remove_agent(self):
        self.geo_space.add_agents(self.agents)
        agent_to_remove = random.choice(self.agents)
        self.geo_space.remove_agent(agent_to_remove)
        remaining_agent_idx = {agent.unique_id for agent in self.geo_space.agents}

        self.assertEqual(len(self.geo_space.agents), len(self.agents) - 1)
        self.assertTrue(agent_to_remove.unique_id not in remaining_agent_idx)

    def test_remove_agent_after_geometry_change(self):
        self.geo_space.add_agents(self.agents)
        # build the spatial index
        list(self.geo_space.agents_at((1, 1)))

        moved_agent = self.agents[0]
        moved_agent.geometry = Point(50, 50)
        self.geo_space.remove_agent(moved_agent)

        # the stale index entry must not be returned (previously raised KeyError)
        agents_at = list(self.geo_space.agents_at((1, 1)))
        self.assertEqual(len(agents_at), len(self.agents) - 1)
        self.assertNotIn(moved_agent, agents_at)

    def test_change_geometry(self):
        self.geo_space.add_agents(self.agents)
        # build the spatial index
        list(self.geo_space.agents_at((1, 1)))
        np.testing.assert_array_equal(self.geo_space.total_bounds, [1, 1, 1, 1])

        moved_agent = self.agents[0]
        moved_agent.geometry = Point(50, 50)

        self.assertEqual(moved_agent.geometry, Point(50, 50))
        self.assertEqual(list(self.geo_space.agents_at((50, 50))), [moved_agent])
        self.assertNotIn(moved_agent, list(self.geo_space.agents_at((1, 1))))
        np.testing.assert_array_equal(self.geo_space.total_bounds, [1, 1, 50, 50])

        self.geo_space.remove_agent(moved_agent)
        self.assertEqual(list(self.geo_space.agents_at((50, 50))), [])

    def test_change_geometry_shape(self):
        self.geo_space.add_agents([self.polygon_agent, self.disjoint_agent])
        self.assertEqual(list(self.geo_space.agents_at((5, 5))), [])
        self.assertEqual(self.geo_space.get_neighbors(self.polygon_agent), [])

        # grow the polygon until it touches the other one
        self.polygon_agent.geometry = Polygon([(0, 0), (0, 10), (10, 10), (10, 0)])
        self.assertEqual(list(self.geo_space.agents_at((5, 5))), [self.polygon_agent])
        self.assertEqual(
            self.geo_space.get_neighbors(self.polygon_agent), [self.disjoint_agent]
        )

    def test_change_geometry_before_index_is_built(self):
        agent = self.agents[0]
        self.geo_space.add_agents(agent)
        np.testing.assert_allclose(self.geo_space.total_bounds, [1, 1, 1, 1])

        agent.geometry = Point(20, 20)
        np.testing.assert_allclose(self.geo_space.total_bounds, [20, 20, 20, 20])
        self.assertEqual(list(self.geo_space.agents_at((20, 20))), [agent])

    def test_change_geometry_of_copy(self):
        agent = self.agents[0]
        self.geo_space.add_agents(agent)
        list(self.geo_space.agents_at((1, 1)))  # build the index

        # a copy has the same unique_id, but isn't in the space
        agent_copy = copy.copy(agent)
        agent_copy.geometry = Point(50, 50)
        self.assertEqual(list(self.geo_space.agents_at((1, 1))), [agent])
        self.assertEqual(list(self.geo_space.agents_at((50, 50))), [])

    def test_change_geometry_after_removal_from_other_space(self):
        agent = self.agents[0]
        other_space = mg.GeoSpace()
        other_space.add_agents(agent)
        self.geo_space.add_agents(agent)
        list(self.geo_space.agents_at((1, 1)))  # build the index

        other_space.remove_agent(agent)
        agent.geometry = Point(50, 50)
        self.assertEqual(list(self.geo_space.agents_at((50, 50))), [agent])

    def test_change_geometry_to_none_and_back(self):
        agent = self.agents[0]
        self.geo_space.add_agents(self.agents)
        list(self.geo_space.agents_at((1, 1)))  # build the index

        agent.geometry = None
        self.assertNotIn(agent, list(self.geo_space.agents_at((1, 1))))
        agent.geometry = Point(50, 50)
        self.assertEqual(list(self.geo_space.agents_at((50, 50))), [agent])

        agent.geometry = None
        self.geo_space.remove_agent(agent)
        self.assertNotIn(agent, self.geo_space.agents)

    def test_change_geometry_of_few_or_many_agents(self):
        agents = [self.agent_creator.create_agent(Point(i, 0)) for i in range(200)]
        self.geo_space.add_agents(agents)
        list(self.geo_space.agents_at((0, 0)))  # build the index

        # updates the index for one agent, rebuilds it for all
        for y, moved_agents in enumerate((agents[:1], agents), start=1):
            with self.subTest(moved=len(moved_agents)):
                for i, agent in enumerate(moved_agents):
                    agent.geometry = Point(i, y)
                for i, agent in enumerate(moved_agents):
                    self.assertEqual(list(self.geo_space.agents_at((i, y))), [agent])
                self.assertEqual(list(self.geo_space.agents_at((0, y - 1))), [])

    def test_agents_are_indexed_after_index_is_emptied(self):
        for as_list in (False, True):
            with self.subTest(as_list=as_list):
                geo_space = mg.GeoSpace()
                geo_space.add_agents(self.polygon_agent)
                list(geo_space.agents_at((1, 1)))  # build the index
                geo_space.remove_agent(self.polygon_agent)

                agent = self.agent_creator.create_agent(Point(10, 10))
                geo_space.add_agents([agent] if as_list else agent)
                self.assertEqual(list(geo_space.agents_at((10, 10))), [agent])

                agent.geometry = Point(30, 30)
                self.assertEqual(list(geo_space.agents_at((10, 10))), [])
                self.assertEqual(list(geo_space.agents_at((30, 30))), [agent])

    def test_add_agents_list_after_index_built(self):
        # https://github.com/mesa/mesa-geo/issues/352
        self.geo_space.add_agents([self.disjoint_agent])
        # querying builds the rtree index
        self.assertEqual(
            list(self.geo_space.agents_at((11, 11))), [self.disjoint_agent]
        )

        self.geo_space.add_agents([self.polygon_agent, self.touching_agent])

        # each agent is indexed exactly once
        self.assertEqual(len(self.geo_space._agent_layer._idx), 3)
        self.assertEqual(list(self.geo_space.agents_at((1, 1))), [self.polygon_agent])
        self.assertEqual(
            list(self.geo_space.get_intersecting_agents(self.polygon_agent)),
            [self.touching_agent],
        )

        # removing an agent leaves no stale index entry behind
        self.geo_space.remove_agent(self.polygon_agent)
        self.assertEqual(list(self.geo_space.agents_at((1, 1))), [])
        self.assertEqual(
            list(self.geo_space.get_intersecting_agents(self.touching_agent)), []
        )

    def test_add_image_layer(self):
        with self.assertWarns(Warning):
            self.geo_space.add_layer(self.image_layer)
        self.assertEqual(len(self.geo_space.layers), 1)
        assert self.geo_space.layers[0] is self.image_layer
        assert self.geo_space.get_layer("layer_0") is self.image_layer

        self.geo_space.warn_crs_conversion = False
        # should warn about adding the same layer again with same layer object
        with self.assertWarns(UserWarning):
            self.geo_space.add_layer(self.image_layer)
        assert self.geo_space.layers[1] is self.image_layer
        assert self.geo_space.get_layer("layer_1") is self.image_layer
        self.assertEqual(len(self.geo_space.layers), 2)

        # should warn about adding the same layer again with same layer object
        with self.assertWarns(UserWarning):
            self.geo_space.add_layer(self.image_layer, name="custom_name")
        assert self.geo_space.layers[2] is self.image_layer
        assert self.geo_space.get_layer("custom_name") is self.image_layer
        self.assertEqual(len(self.geo_space.layers), 3)

    def test_add_vector_layer(self):
        with self.assertWarns(Warning):
            self.geo_space.add_layer(self.vector_layer)
        self.assertEqual(len(self.geo_space.layers), 1)
        assert self.geo_space.layers[0] is self.vector_layer
        assert self.geo_space.get_layer("layer_0") is self.vector_layer

        self.geo_space.warn_crs_conversion = False
        # should warn about adding the same layer again with same layer object
        with self.assertWarns(UserWarning):
            self.geo_space.add_layer(self.vector_layer)
        assert self.geo_space.layers[1] is self.vector_layer
        assert self.geo_space.get_layer("layer_1") is self.vector_layer
        self.assertEqual(len(self.geo_space.layers), 2)

        # should warn about adding the same layer again with same layer object
        with self.assertWarns(UserWarning):
            self.geo_space.add_layer(self.vector_layer, name="custom_name")
        assert self.geo_space.layers[2] is self.vector_layer
        assert self.geo_space.get_layer("custom_name") is self.vector_layer
        self.assertEqual(len(self.geo_space.layers), 3)

    def test_add_layer_without_name(self):
        # layer_0
        self.geo_space.add_layer(self.image_layer)
        # layer_1
        self.geo_space.add_layer(self.vector_layer)
        self.geo_space.remove_layer("layer_0")

        # name should be layer_2 even though there is only one layer in the space
        # since layer_0 was removed
        self.geo_space.add_layer(self.image_layer)
        assert self.geo_space.get_layer("layer_2") is self.image_layer

    def test_add_duplicate_layer_name(self):
        self.geo_space.add_layer(self.image_layer, name="duplicate_name")
        with pytest.raises(
            ValueError,
            match=re.escape(
                "A layer named 'duplicate_name' already exists. "
                "Please choose a different name. "
                "Currently registered layer names: ['duplicate_name']"
            ),
        ):
            self.geo_space.add_layer(self.vector_layer, name="duplicate_name")

    def test_remove_layer(self):
        with self.assertRaises(KeyError):
            self.geo_space.remove_layer("layer_does_not_exist")
        self.geo_space.add_layer(self.image_layer, name="image_layer")
        self.geo_space.add_layer(self.vector_layer, name="vector_layer")
        self.assertEqual(len(self.geo_space.layers), 2)

        self.geo_space.remove_layer("image_layer")
        self.assertEqual(len(self.geo_space.layers), 1)
        assert self.geo_space.get_layer("vector_layer") is self.vector_layer

        with self.assertRaises(KeyError):
            self.geo_space.get_layer("image_layer")

        with self.assertRaises(KeyError):
            self.geo_space.remove_layer("layer_does_not_exist")

    def test_get_neighbors_within_distance(self):
        self.geo_space.add_agents(self.agents)
        agent_to_check = random.choice(self.agents)

        neighbors = list(
            self.geo_space.get_neighbors_within_distance(
                agent_to_check, distance=1.0, center=True
            )
        )
        self.assertEqual(len(neighbors), 7)

        neighbors = list(
            self.geo_space.get_neighbors_within_distance(agent_to_check, distance=1.0)
        )
        self.assertEqual(len(neighbors), 7)

    def test_get_agents_as_GeoDataFrame(self):
        self.geo_space.add_agents(self.agents)

        agents_list = [{"geometry": agent.geometry} for agent in self.agents]
        agents_gdf = gpd.GeoDataFrame.from_records(agents_list)
        # workaround for geometry column not being set in `from_records`
        # see https://github.com/geopandas/geopandas/issues/3152
        # may be removed when the issue is resolved
        agents_gdf.set_geometry("geometry", inplace=True)
        agents_gdf.crs = self.geo_space.crs

        self.assertEqual(
            self.geo_space.get_agents_as_GeoDataFrame().crs, agents_gdf.crs
        )

    def test_get_agents_as_GeoDataFrame_when_empty(self):
        agents_gdf = self.geo_space.get_agents_as_GeoDataFrame()

        self.assertIsInstance(agents_gdf, gpd.GeoDataFrame)
        self.assertEqual(len(agents_gdf), 0)
        self.assertEqual(agents_gdf.crs, self.geo_space.crs)
        self.assertEqual(agents_gdf.geometry.name, "geometry")

    def test_get_agents_as_GeoDataFrame_when_no_agents_match_agent_cls(self):
        class OtherAgent(mg.GeoAgent):
            pass

        class DifferentAgent(mg.GeoAgent):
            pass

        agent = OtherAgent(
            model=self.model,
            geometry=Point(1, 1),
            crs="epsg:3857",
        )
        self.geo_space.add_agents(agent)

        agents_gdf = self.geo_space.get_agents_as_GeoDataFrame(agent_cls=DifferentAgent)

        self.assertIsInstance(agents_gdf, gpd.GeoDataFrame)
        self.assertEqual(len(agents_gdf), 0)
        self.assertEqual(agents_gdf.crs, self.geo_space.crs)
        self.assertEqual(agents_gdf.geometry.name, "geometry")

    def test_get_relation_contains(self):
        self.geo_space.add_agents(self.polygon_agent)
        self.assertEqual(
            list(self.geo_space.get_relation(self.polygon_agent, relation="contains")),
            [],
        )

        self.geo_space.add_agents(self.agents)
        agents_id = {agent.unique_id for agent in self.agents}
        contained_agents_id = {
            agent.unique_id
            for agent in self.geo_space.get_relation(
                self.polygon_agent, relation="contains"
            )
        }
        self.assertEqual(contained_agents_id, agents_id)

    def test_get_relation_within(self):
        self.geo_space.add_agents(self.agents[0])
        self.assertEqual(
            list(self.geo_space.get_relation(self.agents[0], relation="within")), []
        )
        self.geo_space.add_agents(self.polygon_agent)
        within_agent = next(
            self.geo_space.get_relation(self.agents[0], relation="within")
        )
        self.assertEqual(within_agent.unique_id, self.polygon_agent.unique_id)

    def test_get_relation_touches(self):
        self.geo_space.add_agents(self.polygon_agent)
        self.assertEqual(
            list(self.geo_space.get_relation(self.polygon_agent, relation="touches")),
            [],
        )
        self.geo_space.add_agents(self.touching_agent)
        self.assertEqual(
            len(
                list(
                    self.geo_space.get_relation(self.polygon_agent, relation="touches")
                )
            ),
            1,
        )
        self.assertEqual(
            next(
                self.geo_space.get_relation(self.polygon_agent, relation="touches")
            ).unique_id,
            self.touching_agent.unique_id,
        )

    def test_get_relation_intersects(self):
        self.geo_space.add_agents(self.polygon_agent)
        self.assertEqual(
            list(
                self.geo_space.get_relation(self.polygon_agent, relation="intersects")
            ),
            [],
        )

        self.geo_space.add_agents(self.agents)
        agents_id = {agent.unique_id for agent in self.agents}
        intersecting_agents_id = {
            agent.unique_id
            for agent in self.geo_space.get_relation(
                self.polygon_agent, relation="intersects"
            )
        }
        self.assertEqual(intersecting_agents_id, agents_id)

        # disjoint agent should not be returned since it is not intersecting
        self.geo_space.add_agents(self.disjoint_agent)
        intersecting_agents_id = {
            agent.unique_id
            for agent in self.geo_space.get_relation(
                self.polygon_agent, relation="intersects"
            )
        }
        self.assertEqual(intersecting_agents_id, agents_id)

    def test_get_intersecting_agents(self):
        self.geo_space.add_agents(self.polygon_agent)
        self.assertEqual(
            list(self.geo_space.get_intersecting_agents(self.polygon_agent)),
            [],
        )

        self.geo_space.add_agents(self.agents)
        agents_id = {agent.unique_id for agent in self.agents}
        intersecting_agents_id = {
            agent.unique_id
            for agent in self.geo_space.get_intersecting_agents(self.polygon_agent)
        }
        self.assertEqual(intersecting_agents_id, agents_id)

        # disjoint agent should not be returned since it is not intersecting
        self.geo_space.add_agents(self.disjoint_agent)
        intersecting_agents_id = {
            agent.unique_id
            for agent in self.geo_space.get_intersecting_agents(self.polygon_agent)
        }
        self.assertEqual(intersecting_agents_id, agents_id)

    def test_agents_at(self):
        self.geo_space.add_agents(self.agents)
        self.assertEqual(
            len(list(self.geo_space.agents_at(self.agents[0].geometry))),
            len(self.agents),
        )
        agents_id = {agent.unique_id for agent in self.agents}
        agents_id_found = {
            agent.unique_id for agent in self.geo_space.agents_at((1, 1))
        }
        self.assertEqual(agents_id_found, agents_id)

    def test_get_neighbors(self):
        self.geo_space.add_agents(self.polygon_agent)
        self.assertEqual(len(self.geo_space.get_neighbors(self.polygon_agent)), 0)
        self.geo_space.add_agents(self.touching_agent)
        self.assertEqual(len(self.geo_space.get_neighbors(self.polygon_agent)), 1)
        self.assertEqual(
            self.geo_space.get_neighbors(self.polygon_agent)[0].unique_id,
            self.touching_agent.unique_id,
        )

    def test_get_neighbors_no_warnings(self):
        """Disconnected agents are fine, so finding neighbors shouldn't warn."""
        self.geo_space.add_agents(
            [self.polygon_agent, self.touching_agent, self.disjoint_agent]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            neighbors = self.geo_space.get_neighbors(self.polygon_agent)
            disjoint_neighbors = self.geo_space.get_neighbors(self.disjoint_agent)
        self.assertEqual(neighbors, [self.touching_agent])
        self.assertEqual(disjoint_neighbors, [])

    def test_to_crs_not_inplace(self):
        model = mesa.Model()
        space = mg.GeoSpace(crs="EPSG:3395")

        agent = mg.GeoAgent(model=model, geometry=Point(0, 0), crs="EPSG:3395")
        space.add_agents([agent])
        # layer name is 'layer_0' by default since no name is provided
        space.add_layer(self.image_layer.to_crs("EPSG:3395", inplace=False))
        space.add_layer(
            self.image_layer.to_crs("EPSG:3395", inplace=False), name="image_layer"
        )
        space.add_layer(
            self.vector_layer.to_crs("EPSG:3395", inplace=False), name="vector_layer"
        )
        # layer name is 'layer_3' by default since no name is provided
        space.add_layer(self.vector_layer.to_crs("EPSG:3395", inplace=False))

        new_space = space.to_crs("EPSG:3857", inplace=False)

        self.assertEqual(space.crs.to_epsg(), 3395)
        self.assertEqual(space.transformer.source_crs.to_epsg(), space.crs.to_epsg())
        self.assertEqual(new_space.crs.to_epsg(), 3857)
        self.assertEqual(
            new_space.transformer.source_crs.to_epsg(), new_space.crs.to_epsg()
        )

        self.assertEqual(space.agents[0].crs.to_epsg(), 3395)
        new_agent = new_space.agents[0]
        self.assertIsNot(new_agent, agent)
        self.assertEqual(new_agent.crs.to_epsg(), 3857)

        self.assertEqual(space.get_layer("layer_0").crs.to_epsg(), 3395)
        new_layer_0 = new_space.get_layer("layer_0")
        self.assertIsNot(new_layer_0, space.get_layer("layer_0"))
        self.assertEqual(new_layer_0.crs.to_epsg(), 3857)

        self.assertEqual(space.get_layer("image_layer").crs.to_epsg(), 3395)
        new_image_layer = new_space.get_layer("image_layer")
        self.assertIsNot(new_image_layer, space.get_layer("image_layer"))
        self.assertEqual(new_image_layer.crs.to_epsg(), 3857)

        self.assertEqual(space.get_layer("vector_layer").crs.to_epsg(), 3395)
        new_vector_layer = new_space.get_layer("vector_layer")
        self.assertIsNot(new_vector_layer, space.get_layer("vector_layer"))
        self.assertEqual(new_vector_layer.crs.to_epsg(), 3857)

        self.assertEqual(space.get_layer("layer_3").crs.to_epsg(), 3395)
        new_layer_3 = new_space.get_layer("layer_3")
        self.assertIsNot(new_layer_3, space.get_layer("layer_3"))
        self.assertEqual(new_layer_3.crs.to_epsg(), 3857)

    def test_to_crs_inplace(self):
        model = mesa.Model()
        space = mg.GeoSpace(crs="EPSG:3395")

        agent = mg.GeoAgent(model=model, geometry=Point(0, 0), crs="EPSG:3395")
        space.add_agents([agent])
        # layer name is 'layer_0' by default since no name is provided
        space.add_layer(self.image_layer.to_crs("EPSG:3395", inplace=False))
        space.add_layer(
            self.image_layer.to_crs("EPSG:3395", inplace=False), name="image_layer"
        )
        space.add_layer(
            self.vector_layer.to_crs("EPSG:3395", inplace=False), name="vector_layer"
        )
        # layer name is 'layer_3' by default since no name is provided
        space.add_layer(self.vector_layer.to_crs("EPSG:3395", inplace=False))

        self.assertEqual(space.crs.to_epsg(), 3395)
        self.assertEqual(space.agents[0].crs.to_epsg(), 3395)
        self.assertEqual(space.get_layer("layer_0").crs.to_epsg(), 3395)
        self.assertEqual(space.get_layer("image_layer").crs.to_epsg(), 3395)
        self.assertEqual(space.get_layer("vector_layer").crs.to_epsg(), 3395)
        self.assertEqual(space.get_layer("layer_3").crs.to_epsg(), 3395)

        space.to_crs("EPSG:3857", inplace=True)

        self.assertEqual(space.crs.to_epsg(), 3857)
        self.assertEqual(space.agents[0].crs.to_epsg(), 3857)
        self.assertEqual(space.get_layer("layer_0").crs.to_epsg(), 3857)
        self.assertEqual(space.transformer.source_crs.to_epsg(), space.crs.to_epsg())

        self.assertEqual(space.get_layer("image_layer").crs.to_epsg(), 3857)
        self.assertEqual(space.get_layer("vector_layer").crs.to_epsg(), 3857)
        self.assertEqual(space.get_layer("layer_3").crs.to_epsg(), 3857)
