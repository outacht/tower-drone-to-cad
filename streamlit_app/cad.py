from collections import Counter, defaultdict
from dataclasses import dataclass
from html import escape
from io import BytesIO, StringIO
from itertools import islice
from math import isfinite

import ezdxf
from ezdxf import recover
from ezdxf.disassemble import recursive_decompose
from ezdxf.path import make_path
from ezdxf.render import MeshBuilder
import plotly.graph_objects as go

from detection import PhotoResult


PREVIEW_COLORS = ("#63E4D5", "#8FBFFF", "#FFCB83", "#8DADCA", "#E9A8F2", "#B4D989")
LAYER_COLORS = {  # equipment colours match the boxes on the photos
    "ANTENNA": "#5CE0B5", "MW": "#7DAEFF", "RRU": "#F9BA75",
    "TOWER": "#9DB2C8", "GROUND": "#A98B63", "DIM": "#C9A6EE", "TEXT": "#DCE9FA",
}
FLAG_COLOR = "#FF8A8A"
CAD_TYPES = {"LINE", "LWPOLYLINE", "POLYLINE", "CIRCLE", "ARC", "ELLIPSE", "SPLINE"}
MAX_VERTICES = 150_000
MAX_ENTITIES = 50_000
Point = tuple[float, float, float]


@dataclass
class Plan:
    paths: dict[str, list[list[Point]]]
    surfaces: dict[str, list[tuple[Point, Point, Point]]]
    labels: list[tuple[Point, str]]
    unsupported: Counter
    is_3d: bool


def detection_dxf(result: PhotoResult) -> bytes:
    doc = ezdxf.new("R2010")
    doc.units = 0
    frame = doc.layers.new("IMAGE_FRAME", dxfattribs={"color": 8})
    layout = doc.modelspace()
    width, height = result.width, result.height
    layout.add_lwpolyline(
        [(0, 0), (width, 0), (width, height), (0, height)], close=True,
        dxfattribs={"layer": frame.dxf.name},
    )
    text_height = max(1.0, min(width, height) / 55)
    for box in result.boxes:
        layer = f"DETECTION_{box.class_id}"
        if layer not in doc.layers:
            doc.layers.new(layer, dxfattribs={"color": 1 + box.class_id % 6})
        x1, y1, x2, y2 = box.xyxy
        lower, upper = height - y2, height - y1
        layout.add_lwpolyline(
            [(x1, lower), (x2, lower), (x2, upper), (x1, upper)],
            close=True, dxfattribs={"layer": layer},
        )
        layout.add_text(
            f"{box.label} {box.confidence:.0%}",
            dxfattribs={"layer": layer, "height": text_height, "insert": (x1, upper, 0)},
        )
    layout.add_text(
        "IMAGE SPACE | 1 unit = 1 pixel",
        dxfattribs={"layer": "IMAGE_FRAME", "height": text_height, "insert": (0, -2 * text_height, 0)},
    )
    with StringIO() as buffer:
        doc.write(buffer)
        return buffer.getvalue().encode("utf-8")


def entity_path(entity) -> list[Point]:
    path = make_path(entity)
    control = list(path.control_vertices())
    if not control:
        return []
    extent = max(max(axis) - min(axis) for axis in zip(*control))
    return list(islice(path.flattening(max(extent / 600, 1e-8), segments=8), MAX_VERTICES + 1))


def model_entities(layout):
    """Entities with block content expanded. Block content on layer 0 takes the layer of the inserted block, as in AutoCAD."""
    for parent in layout:
        for entity in recursive_decompose([parent]):
            layer = entity.dxf.get("layer", "0")
            yield entity, parent.dxf.get("layer", "0") if layer == "0" else layer


def read_plan(data: bytes) -> Plan:
    if data.startswith(b"AutoCAD Binary DXF"):
        raise ValueError("Export the drawing as an ASCII DXF and try again.")
    doc, _ = recover.read(BytesIO(data))
    paths = defaultdict(list)
    surfaces = defaultdict(list)
    labels = []
    unsupported = Counter()
    low_z, high_z = float("inf"), float("-inf")
    vertex_count = 0

    def add(layer, coordinates, *, face=False):
        nonlocal vertex_count, low_z, high_z
        points = [tuple(point) for point in coordinates]
        if len(points) < 2 or not all(isfinite(value) for point in points for value in point):
            return
        vertex_count += len(points)
        if vertex_count > MAX_VERTICES:
            raise ValueError("This preview exceeds 150,000 vertices. Export a lighter DXF.")
        low_z = min(low_z, *(point[2] for point in points))
        high_z = max(high_z, *(point[2] for point in points))
        if face:
            if len(points) >= 3 and len(set(points[:3])) == 3:
                surfaces[layer].append(tuple(points[:3]))
        else:
            paths[layer].append(points)

    for index, (entity, layer) in enumerate(model_entities(doc.modelspace())):
        if index >= MAX_ENTITIES:
            raise ValueError("This preview exceeds 50,000 entities. Export a lighter DXF.")
        kind = entity.dxftype()
        if kind == "3DFACE":
            vertices = entity.wcs_vertices()
            add(layer, vertices[:3], face=True)
            if len(vertices) > 3 and vertices[2] != vertices[3]:
                add(layer, (vertices[0], vertices[2], vertices[3]), face=True)
        elif kind == "MESH" or (kind == "POLYLINE" and (entity.is_poly_face_mesh or entity.is_polygon_mesh)):
            mesh = MeshBuilder.from_mesh(entity) if kind == "MESH" else MeshBuilder.from_polyface(entity)
            if len(mesh.vertices) > MAX_VERTICES or len(mesh.faces) > MAX_ENTITIES:
                raise ValueError("This mesh is too large for the browser preview. Export a lighter DXF.")
            for triangle in mesh.mesh_tessellation(max_vertex_count=3).faces_as_vertices():
                add(layer, triangle, face=True)
        elif kind in CAD_TYPES:
            add(layer, entity_path(entity))
        elif kind in {"TEXT", "MTEXT"}:
            if kind == "TEXT":
                insert = entity.ocs().to_wcs(entity.dxf.insert)
                text = entity.plain_text()
            else:
                insert = entity.dxf.insert
                text = entity.plain_text()
            if all(isfinite(value) for value in insert):
                labels.append((tuple(insert), " ".join(text.split())[:120]))
        else:
            unsupported[kind] += 1

    if not paths and not surfaces:
        message = "No supported geometry found in model space."
        if unsupported:
            message += " Found " + ", ".join(sorted(unsupported)) + ". Export curves or tessellated faces."
        raise ValueError(message)
    return Plan(dict(paths), dict(surfaces), labels, unsupported, high_z - low_z > 1e-8)


def line_coordinates(paths: list[list[Point]]) -> tuple[list, list, list]:
    x, y, z = [], [], []
    for path in paths:
        px, py, pz = zip(*path)
        x.extend((*px, None))
        y.extend((*py, None))
        z.extend((*pz, None))
    return x, y, z


def spread_labels(labels, area):
    """Labels inside the window, moved up where they would cover each other. Sizes follow the 590 px high preview."""
    (x_low, x_high), (y_low, y_high) = area
    line = (y_high - y_low) / 36
    placed = []
    for (x, y, z), text in sorted(labels, key=lambda item: (item[0][1], item[0][0])):
        if not (x_low <= x <= x_high and y_low <= y <= y_high):
            continue
        width = 0.62 * line * len(text)
        while any(abs(y - other[1]) < line and x < other[0] + other_width and other[0] < x + width
                  for other, _, other_width in placed):
            y += line / 4
        placed.append(((x, y, z), text, width))
    return [(point, text) for point, text, _ in placed]


def plan_figure(plan: Plan, view: str, *, area=None, heights=None, flagged=frozenset()) -> go.Figure:
    """Draw the plan. `area` is an (x range, y range) window of a 2D sheet, `heights` a z range of a 3D model,
    `flagged` the labels to show in the warning colour."""
    figure = go.Figure()
    layers = sorted(plan.paths.keys() | plan.surfaces.keys())
    is_3d = view == "Orbit (3D)"
    for index, layer in enumerate(layers):
        color = LAYER_COLORS.get(layer, PREVIEW_COLORS[index % len(PREVIEW_COLORS)])
        label = escape(layer)
        paths = plan.paths.get(layer, [])
        triangles = plan.surfaces.get(layer, [])
        if not is_3d:
            paths = paths + [[*face, face[0]] for face in triangles]
            horizontal, vertical = {"Top (XY)": (0, 1), "Front (XZ)": (0, 2), "Side (YZ)": (1, 2)}[view]
            axes = line_coordinates(paths)
            figure.add_trace(go.Scattergl(
                x=axes[horizontal], y=axes[vertical], mode="lines", name=label,
                line={"color": color, "width": 1.5}, hoverinfo="skip",
            ))
        else:
            if paths:
                x, y, z = line_coordinates(paths)
                figure.add_trace(go.Scatter3d(
                    x=x, y=y, z=z, mode="lines", name=label, legendgroup=label,
                    line={"color": color, "width": 3}, hoverinfo="skip",
                ))
            if triangles:
                x, y, z = zip(*(point for face in triangles for point in face))
                starts = range(0, len(x), 3)
                figure.add_trace(go.Mesh3d(
                    x=x, y=y, z=z, i=list(starts), j=[i + 1 for i in starts], k=[i + 2 for i in starts],
                    color=color, name=label, legendgroup=label, showlegend=not paths,
                    flatshading=True, hoverinfo="skip",
                ))
    labels = plan.labels
    if is_3d and heights:
        labels = [item for item in labels if heights[0] <= item[0][2] <= heights[1]]
    if area:
        labels = spread_labels(labels, area)
    colors = [FLAG_COLOR if text in flagged else "#DCE9FA" for _, text in labels]
    if is_3d and plan.is_3d and labels:
        positions, texts = zip(*labels)
        x, y, z = zip(*positions)
        figure.add_trace(go.Scatter3d(
            x=x, y=y, z=z, text=[escape(text) for text in texts], mode="text",
            textfont={"size": 12, "color": colors}, showlegend=False, hoverinfo="skip",
        ))
    if view == "Top (XY)" and labels:
        positions, texts = zip(*labels)
        figure.add_trace(go.Scatter(
            x=[point[0] for point in positions], y=[point[1] for point in positions],
            text=[escape(text) for text in texts], mode="text", textposition="middle right",
            textfont={"size": 12, "color": colors}, showlegend=False,
            hoverinfo="skip", cliponaxis=area is not None,
        ))

    figure.update_layout(
        height=590, margin={"l": 30, "r": 22, "t": 14, "b": 30},
        plot_bgcolor="#0C1726", paper_bgcolor="#0C1726", font={"color": "#B6CCE2"},
        legend={"orientation": "h"}, uirevision=f"{view}{area}{heights}", showlegend=len(layers) > 1,
    )
    if is_3d:
        points = [point for group in plan.paths.values() for path in group for point in path]
        points += [point for group in plan.surfaces.values() for face in group for point in face]
        spans = [max(axis) - min(axis) for axis in zip(*points)]
        if heights:
            spans[2] = heights[1] - heights[0]
        largest = max(spans)
        ratio = {name: max(1.95 * span / largest, 0.01) for name, span in zip("xyz", spans)}  # fits tall towers
        eye = {"x": 1.0, "y": -2.2, "z": 0.75} if flagged else {"x": 1.8, "y": 1.8, "z": 1.15}
        figure.update_scenes(
            aspectmode="manual", aspectratio=ratio, dragmode="orbit",
            xaxis={"backgroundcolor": "#112035", "gridcolor": "#2C435D"},
            yaxis={"backgroundcolor": "#112035", "gridcolor": "#2C435D"},
            zaxis={"backgroundcolor": "#112035", "gridcolor": "#2C435D"},
            camera={"eye": eye, "projection": {"type": "orthographic"}},
        )
        if heights:
            figure.update_scenes(zaxis_range=list(heights))
    else:
        plane = view[-3:-1]
        figure.update_xaxes(title=plane[0], showgrid=True, gridcolor="#2A415B")
        figure.update_yaxes(title=plane[1], scaleanchor="x", scaleratio=1, gridcolor="#2A415B")
        if area:
            figure.update_xaxes(range=list(area[0]), constrain="domain")  # hides the other views of the sheet
            figure.update_yaxes(range=list(area[1]), constrain="domain")
        elif heights and plane[1] == "Z":
            figure.update_yaxes(range=list(heights))
    return figure
