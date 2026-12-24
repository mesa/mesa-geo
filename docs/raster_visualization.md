# Visualizing Raster Layers

`make_geospace_component` draws a model's {class}`~mesa_geo.geospace.GeoSpace` on a
Leaflet map. Vector layers and agents are styled through `agent_portrayal`, and raster
layers are styled through `raster_portrayal`, which colours whole bands at once with
matplotlib colormaps instead of asking for one RGBA tuple per cell.

`raster_portrayal` is keyword-only and optional. Without it, raster layers fall back to
the [legacy per-cell path](#legacy-per-cell-path), so existing raster layers look the same
as before.

## Quick start

Pass a list of `RasterPortrayal`. Each one says *which* band to draw, and its
`RasterStyle` says *how* the band looks:

```python
from mesa_geo.visualization import (
    RasterPortrayal,
    RasterStyle,
    make_geospace_component,
)


def agent_portrayal(agent):
    return {"color": "tab:blue"}


component = make_geospace_component(
    agent_portrayal,
    raster_portrayal=[
        RasterPortrayal(
            layer="terrain",
            band="elevation",
            style=RasterStyle(cmap="terrain", vmin=0, vmax=3000),
        ),
        RasterPortrayal(
            layer="terrain",
            band="water",
            style=RasterStyle(cmap="Blues", alpha=0.5),
        ),
    ],
)
```

`layer` is the name given to `space.add_layer(layer, name="terrain")`, and `band` is the
name of a band in that layer. A wrong name raises an error when the map is drawn, and the
error lists the available names. Use `NaN` where there is no water, so those cells stay
clear.

The component is then passed to `SolaraViz` through the `components=` keyword, where
`model` and `model_params` are your own model instance and parameters:

```python
from mesa.visualization import SolaraViz

page = SolaraViz(
    model,
    name="Geo Model",
    model_params=model_params,
    components=[component],
)
```

## What is drawn, and in which order

Only the listed rasters are drawn, in the order of the list. Later items are
drawn on top of earlier ones, so in the quick start the water covers the elevation. The
order can mix bands from different layers. Vector layers and agents are not part of the
list, and are always drawn above the rasters.

An {class}`~mesa_geo.raster_layers.ImageLayer` already holds its colours and has no bands.
List it without `band` and `style`:

```python
raster_portrayal = [
    RasterPortrayal(layer="satellite_photo"),
    RasterPortrayal(layer="terrain", band="water", style=RasterStyle(cmap="Blues")),
]
```

An image layer that is not listed is not drawn.

Each render reads the layer's current band values, so updating cell attributes in
`model.step()`, or replacing a whole band there with `set_band`, shows up in the next
frame.

## Styling fields

| Field | Meaning |
| --- | --- |
| `cmap` | Name of a matplotlib colormap, or a `Colormap` object. Default `"viridis"`. |
| `vmin` / `vmax` | Values at the two ends of the colormap. When omitted, the lowest and highest valid values of the band at the current step are used. |
| `norm` | A matplotlib `Normalize` object, for scales that are not linear. Cannot be combined with `vmin` or `vmax`. |
| `alpha` | Overall opacity, from 0 to 1. Default `1.0`. |

A `RasterStyle` can be reused for several bands. Mistakes such as an unknown colormap
name, or `norm` together with `vmin`, raise an error when the style is created.

### Keeping colours comparable between steps

Without `vmin` and `vmax`, the colours are scaled to the data of each step, so the same
value can change colour during a run. Set both to keep the scale fixed:

```python
RasterStyle(cmap="Reds", vmin=0, vmax=100)
```

A limit of `0` is kept as a real limit. `vmin` above `vmax` raises `ValueError`, also when
one of them comes from the data. To avoid this during a run, set both.

### Categories

Use a `ListedColormap` with one colour per category, and a `BoundaryNorm` with edges
between the category values. This draws 0 as water, 1 as forest and 2 as city:

```python
from matplotlib.colors import BoundaryNorm, ListedColormap

land_use = RasterStyle(
    cmap=ListedColormap(["tab:blue", "tab:green", "tab:gray"]),
    norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5], ncolors=3),
)
```

### Other scales

Any matplotlib norm works, for example `LogNorm` for values that cover several orders of
magnitude:

```python
from matplotlib.colors import LogNorm

RasterStyle(cmap="magma", norm=LogNorm(vmin=1, vmax=10_000))
```

A norm created without limits takes them from the data at each step, like `RasterStyle`
does. Your norm object is never changed.

### A single colour

A colormap with one colour draws every valid cell in that colour:

```python
RasterStyle(cmap=ListedColormap(["tab:red"]), alpha=0.5)
```

To let the value control the opacity instead, use a colormap that goes from transparent to
the colour. Set `vmin` and `vmax` with it, because a band with one constant value would
otherwise get the transparent end:

```python
from matplotlib.colors import LinearSegmentedColormap

fade = LinearSegmentedColormap.from_list("fade", [(1, 0, 0, 0), (1, 0, 0, 1)])
RasterStyle(cmap=fade, vmin=0, vmax=100)
```

## Missing data

`NaN` and infinite cells are drawn fully transparent, and they do not affect the limits
taken from the data. A band without any valid cell is skipped.

Files often mark missing cells with a special number, such as `-9999`. Replace it with
`NaN` first, or it counts as a normal value and stretches the colours:

```python
import numpy as np

elevation = layer.get_band("elevation")
layer.set_band("elevation", np.where(elevation == -9999, np.nan, elevation))
```

## Choosing styles with a function

Instead of a list, `raster_portrayal` can be a function. Use it when the bands or their
styles are only known at runtime. It is called with `(layer_name, band_name)` for every
band of every {class}`~mesa_geo.raster_layers.RasterLayer`, and returns a `RasterStyle`, or
`None` to skip the band:

```python
def raster_portrayal(layer_name, band_name):
    if band_name == "elevation":
        return RasterStyle(cmap="terrain", vmin=0, vmax=3000)
    if layer_name == "city":
        return RasterStyle(cmap="Reds")
    return None


component = make_geospace_component(
    agent_portrayal,
    raster_portrayal=raster_portrayal,
)
```

A function only styles bands; it does not choose the order. Layers and bands are drawn in
the order they were added, and every `ImageLayer` is drawn. Use a list to hide an image
layer or to change the order.

A layer added without a name gets an automatic one, such as `"layer_0"`. Give your layers
names when you want to refer to them.

(legacy-per-cell-path)=
## The legacy per-cell path

Omitting `raster_portrayal` keeps the original behaviour: `agent_portrayal` is called for
each {class}`~mesa_geo.raster_layers.Cell` and should return an `(r, g, b, a)` tuple.

```python
import mesa_geo as mg
from mesa_geo.visualization import make_geospace_component


def agent_portrayal(agent):
    if isinstance(agent, mg.Cell):
        return (255, 0, 0, 1)
    return {"radius": 4, "color": "tab:blue"}


component = make_geospace_component(agent_portrayal)
```

This path still works and is still tested. It calls your function once per cell, so it gets
slower as layers grow and as the function does more work. Prefer `raster_portrayal` for new
models.

If a model has a `RasterLayer` and `make_geospace_component()` is called with neither
`agent_portrayal` nor `raster_portrayal`, rendering the map raises `ValueError` rather than
silently drawing nothing.

Every `ImageLayer` is drawn on this path, in the order the layers were added.

## Agent colours

Colours in the `agent_portrayal` dictionary are resolved through matplotlib, so any
matplotlib colour specification works where Leaflet expects a CSS colour. That includes
named colours, the `tab:` and `xkcd:` families, the cycle colours `C0` through `C9`, and
hex strings:

```python
def agent_portrayal(agent):
    return {"color": "tab:blue", "fillColor": "xkcd:sky blue"}
```

The `color`, `fillColor` and `fill_color` keys are converted; `fill_color` is normalized to
`fillColor` for Leaflet. For lines and polygons the value becomes a hex string, keeping
8-digit hex when the colour carries alpha. For point markers the colour is split into an
opaque hex value plus a matching `opacity` or `fill_opacity`, because ipyleaflet's `Color`
trait rejects 8-digit hex on older ipywidgets.

For lines and polygons, values matplotlib cannot parse are passed through untouched, so
CSS-only keywords still reach Leaflet. `"none"` and `"transparent"` are also kept as they
are, since Leaflet hit-tests `fill: none` differently from a fully transparent fill. For
point markers, a `fillColor` that matplotlib cannot parse is ignored.

## Current limitations

- No colour legend is drawn. It is an open request in
  [mesa-geo#97](https://github.com/mesa/mesa-geo/issues/97).
- Bands are still read cell by cell in Python. On large layers this is often the slowest
  step.
- Reprojection and PNG encoding work the same way on both paths.
