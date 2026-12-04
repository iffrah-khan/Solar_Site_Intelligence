"""PyDeck maps. Basemap tiles come from Carto and need a network connection."""

from __future__ import annotations

import pandas as pd
import pydeck as pdk

from solar_site.dashboard_data import boundary_geojson, squares_for

SQUARE_LIMIT = 2_500

VIEW = pdk.ViewState(latitude=30.2, longitude=69.3, zoom=4.7, min_zoom=4, max_zoom=11, pitch=0, bearing=0)
TOOLTIP = {
    "html": "<b>{title}</b><br/>{subtitle}<br/>{line1}<br/>{line2}<br/>{line3}",
    "style": {"backgroundColor": "#06283A", "color": "#F5F0E6", "fontSize": "13px"},
}


def _boundary_layer():
    geojson = boundary_geojson()
    if geojson is None:
        return None
    return pdk.Layer(
        "GeoJsonLayer",
        geojson,
        id="pakistan-boundary",
        stroked=True,
        filled=False,
        get_line_color=[245, 240, 230, 210],
        get_line_width=1500,
        line_width_min_pixels=1,
        pickable=False,
    )


def _candidate_layer(frame: pd.DataFrame, color_column: str):
    if frame.empty:
        return None
    columns = [
        "candidate_id",
        "center_longitude",
        "center_latitude",
        color_column,
        "title",
        "subtitle",
        "line1",
        "line2",
        "line3",
    ]
    data = frame.loc[:, columns].copy()
    data["fill_color"] = data[color_column]
    if len(data) <= SQUARE_LIMIT:
        data["polygon"] = squares_for(frame)
        return pdk.Layer(
            "PolygonLayer",
            data,
            id="candidates",
            pickable=True,
            auto_highlight=True,
            stroked=True,
            filled=True,
            extruded=False,
            get_polygon="polygon",
            get_fill_color="fill_color",
            get_line_color=[6, 40, 58, 90],
            line_width_min_pixels=0,
        )
    return pdk.Layer(
        "ScatterplotLayer",
        data,
        id="candidates",
        pickable=True,
        auto_highlight=True,
        get_position=["center_longitude", "center_latitude"],
        get_fill_color="fill_color",
        get_radius=2200,
        radius_min_pixels=2,
        radius_max_pixels=7,
    )


def _polygon_layer(frame: pd.DataFrame, layer_id: str, color_column: str, filled: bool = True):
    if frame.empty:
        return None
    data = frame.copy()
    data["fill_color"] = data[color_column]
    line_color = [245, 168, 35, 230] if not filled else [6, 40, 58, 80]
    return pdk.Layer(
        "PolygonLayer",
        data,
        id=layer_id,
        pickable=True,
        auto_highlight=True,
        stroked=True,
        filled=filled,
        extruded=False,
        get_polygon="polygon",
        get_fill_color="fill_color",
        get_line_color=line_color,
        get_line_width=80 if not filled else 20,
        line_width_min_pixels=1 if not filled else 0,
    )


def pakistan_deck(
    candidates: pd.DataFrame | None,
    color_column: str,
    power: pd.DataFrame | None,
    show_power: bool,
) -> pdk.Deck:
    layers = []
    boundary = _boundary_layer()
    if boundary is not None:
        layers.append(boundary)
    if candidates is not None and not candidates.empty:
        layer = _candidate_layer(candidates, color_column)
        if layer is not None:
            layers.append(layer)
    if show_power and power is not None and not power.empty:
        overlay = candidates is not None and not candidates.empty
        power_layer = _polygon_layer(power, "power-cells", "fill_color", filled=not overlay)
        if power_layer is not None:
            layers.append(power_layer)
    return pdk.Deck(
        layers=layers,
        initial_view_state=VIEW,
        map_provider="carto",
        map_style="dark",
        tooltip=TOOLTIP,
    )


def selected_property(event, layer_id: str, field: str) -> str | None:
    if event is None:
        return None
    selection = getattr(event, "selection", None)
    if selection is None:
        return None
    objects = selection["objects"] if "objects" in selection else {}
    rows = objects.get(layer_id) or []
    if not rows:
        return None
    value = rows[0].get(field)
    return None if value is None else str(value)
