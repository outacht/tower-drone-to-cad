"""2D front plan drawn from the detections of a single photo."""
from dataclasses import dataclass
from io import BytesIO, StringIO
from math import hypot
from typing import NamedTuple

import ezdxf
from ezdxf import units
from PIL import Image

from detection import PhotoResult, display_label, piece_ids


BLOCKS = {"antenna": "ANTENNA", "mw": "MW", "rru": "RRU"}
FULL_FRAME_DIAGONAL = 43.27  # mm, reference of the 35 mm equivalent focal length


@dataclass(frozen=True)
class PhotoPlan:
    dxf: bytes
    rows: tuple[dict, ...]
    area: tuple[tuple[float, float], tuple[float, float]]
    list_x: float  # the equipment list starts here; it is shown as a table in the app


def focal_35mm(data: bytes) -> float | None:
    """35 mm equivalent focal length stored in the photo, if any."""
    try:
        with Image.open(BytesIO(data)) as image:
            value = float(image.getexif().get_ifd(0x8769).get(41989) or 0)
    except (OSError, TypeError, ValueError, ZeroDivisionError):
        return None
    return value if 5 <= value <= 2000 else None


def scale_from_size(box, height_m: float) -> float:
    return height_m / (box.xyxy[3] - box.xyxy[1])


def scale_from_distance(width: int, height: int, focal: float, distance_m: float) -> float:
    """Metres per pixel at the tower: sensor size x distance / (focal length x image size)."""
    return FULL_FRAME_DIAGONAL * distance_m / (focal * hypot(width, height))


def new_drawing(metres: bool):
    doc = ezdxf.new("R2010", setup=True)
    doc.units = units.M if metres else 0
    for name, color in (("TOWER", 8), ("ANTENNA", 1), ("MW", 4), ("RRU", 3), ("OTHER", 7), ("TEXT", 7), ("DIM", 6)):
        doc.layers.add(name, color=color)
    square = [(-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)]
    for name in ("ANTENNA", "RRU", "OTHER"):
        doc.blocks.new(name).add_lwpolyline(square, close=True)
    doc.blocks.get("RRU").add_line((-.5, -.5), (.5, .5))
    doc.blocks.new("MW").add_circle((0, 0), .5)
    return doc


def drawing_bytes(doc) -> bytes:
    with StringIO() as buffer:
        doc.write(buffer)
        return buffer.getvalue().encode("utf-8")


def view_size(result: PhotoResult, scale: float | None) -> tuple[float, float]:
    """Width and height of the equipment."""
    boxes = [box.xyxy for box in result.boxes]
    width = max(box[2] for box in boxes) - min(box[0] for box in boxes)
    return width * (scale or 1.0), (max(box[3] for box in boxes) - min(box[1] for box in boxes)) * (scale or 1.0)


def write_text(space, value, x, y, height) -> None:
    space.add_text(value, height=height, dxfattribs={"layer": "TEXT"}).set_placement((x, y))


def draw_view(space, result: PhotoResult, scale: float | None, text: float, centre: float = 0.0, prefix: str = ""):
    """Structure, equipment, IDs and dimensions of one photo. Returns the table rows and the lowest and highest points."""
    factor = scale or 1.0
    unit, digits = ("m", 2) if scale else ("px", 0)
    middle = (min(box.xyxy[0] for box in result.boxes) + max(box.xyxy[2] for box in result.boxes)) / 2
    low = max(box.xyxy[3] for box in result.boxes)
    width, height = view_size(result, scale)
    bottom, top = 0.0, height

    for x1, y1, x2, y2 in result.structure:
        ends = [(centre + (x - middle) * factor, (low - y) * factor) for x, y in ((x1, y1), (x2, y2))]
        space.add_line(*ends, dxfattribs={"layer": "TOWER"})
        bottom, top = min(bottom, *(y for _, y in ends)), max(top, *(y for _, y in ends))

    rows = []
    for name_id, box in zip(piece_ids(result.boxes), result.boxes):
        x1, y1, x2, y2 = box.xyxy
        name = BLOCKS.get(box.label.casefold(), "OTHER")
        w, h = (x2 - x1) * factor, (y2 - y1) * factor
        x, y = ((x1 + x2) / 2 - middle) * factor, (low - (y1 + y2) / 2) * factor
        space.add_blockref(name, (centre + x, y), dxfattribs={"layer": name, "xscale": w, "yscale": h})
        write_text(space, prefix + name_id, centre + x - text * .6, y + h / 2 + text * .25, text)
        rows.append({
            "ID": name_id, "Type": display_label(box.label), "Confidence": box.confidence,
            f"Level ({unit})": y, f"Height ({unit})": h, f"Width ({unit})": w,
        })
    rows.sort(key=lambda row: (row["ID"][0], int(row["ID"][1:])))

    style = {"dimtxt": text, "dimasz": text * .7, "dimdec": digits, "dimlfac": 1, "dimscale": 1,
             "dimexo": text * .3, "dimexe": text * .5, "dimgap": text * .4, "dimclrd": 6, "dimclrt": 6}
    left, right = centre - width / 2, centre + width / 2
    if height > 0:
        space.add_linear_dim(base=(left - 3 * text, 0), p1=(left, 0), p2=(left, height), angle=90,
                             override=style, dxfattribs={"layer": "DIM"}).render()
    if width > 0:
        space.add_linear_dim(base=(centre, bottom - 3 * text), p1=(left, bottom), p2=(right, bottom),
                             override=style, dxfattribs={"layer": "DIM"}).render()
    return rows, bottom, top


def write_list(space, rows, x, y, text, unit, digits, prefix: str = "") -> None:
    keys = ("Level", "Height", "Width")
    for values in (("ID", "TYPE", f"LEVEL ({unit})", f"H ({unit})", f"W ({unit})"), *(
        (prefix + row["ID"], row["Type"].upper(), *(f"{row[f'{key} ({unit})']:.{digits}f}" for key in keys)) for row in rows
    )):
        for offset, value in zip((0, 4, 17, 23, 29), values):
            write_text(space, value, x + offset * text, y - text, text * .8)
        y -= 1.7 * text


def build_plan(result: PhotoResult, scale: float | None) -> PhotoPlan:
    """Front plan in metres, or in pixels without a scale. Zero is the bottom of the lowest detected piece."""
    unit, digits = ("m", 2) if scale else ("px", 0)
    width, height = view_size(result, scale)
    text = max(width, height) / 45
    doc = new_drawing(bool(scale))
    space = doc.modelspace()
    rows, bottom, top = draw_view(space, result, scale, text)
    list_x = width / 2 + 6 * text
    write_list(space, rows, list_x, height, text, unit, digits)
    note = "SIZES ESTIMATED FROM ONE PHOTO, NOT MEASURED ON SITE" if scale else "NO SCALE: 1 UNIT = 1 PIXEL"
    write_text(space, f"FRONT PLAN FROM ONE PHOTO. {note}", -width / 2, bottom - 7 * text, text)
    area = ((-width / 2 - 6 * text, width / 2 + 3 * text), (bottom - 5 * text, top + 3 * text))
    return PhotoPlan(drawing_bytes(doc), tuple(rows), area, list_x)


SIDES = ("north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west")


def side_name(yaw: float) -> str:
    """Side of the tower seen by a camera that looks towards `yaw` degrees from north."""
    return SIDES[round(((yaw + 180) % 360) / 45) % 8]


class TowerView(NamedTuple):
    name: str  # of the photo
    result: PhotoResult
    scale: float | None
    yaw: float | None  # camera direction

    @property
    def title(self) -> str:
        return f"{self.name}, {side_name(self.yaw)} side" if self.yaw is not None else self.name


@dataclass(frozen=True)
class TowerSheet:
    dxf: bytes
    areas: dict[str, tuple[tuple[float, float], tuple[float, float]]]  # window of each view
    metres: bool
    left_out: tuple[str, ...]  # photos without a scale


def build_sheet(views) -> TowerSheet | None:
    """One drawing with every photographed side of the uploaded tower, next to each other."""
    views = [view for view in views if view.result.boxes]
    if not views:
        return None
    metres = any(view.scale for view in views)
    used = [view for view in views if view.scale] if metres else views
    unit, digits = ("m", 2) if metres else ("px", 0)
    text = max(max(view_size(view.result, view.scale)) for view in used) / 45
    doc = new_drawing(metres)
    space = doc.modelspace()
    areas, right, floor, roof = {}, 0.0, 0.0, 0.0
    for number, view in enumerate(used, 1):
        width, height = view_size(view.result, view.scale)
        start = right
        centre = start + 7 * text + width / 2
        prefix = f"{number}-" if len(used) > 1 else ""
        rows, bottom, top = draw_view(space, view.result, view.scale, text, centre, prefix)
        write_text(space, f"VIEW {number}: {view.title.upper()}", centre - width / 2, top + 3 * text, text * 1.4)
        write_list(space, rows, start + 4 * text, bottom - 8 * text, text, unit, digits, prefix)
        right = start + max(width + 14 * text, 42 * text, (len(view.title) + 16) * 1.5 * text)
        areas[f"{number}. {view.title}"] = ((start, start + width + 12 * text), (bottom - 6 * text, top + 6 * text))
        floor, roof = min(floor, bottom), max(roof, top)
    note = "SIZES ESTIMATED FROM PHOTOS, NOT MEASURED ON SITE" if metres else "NO SCALE: 1 UNIT = 1 PIXEL"
    write_text(space, f"UPLOADED TOWER, ONE VIEW PER PHOTO. A PIECE CAN APPEAR IN SEVERAL VIEWS. {note}", 0, roof + 8 * text, text * 1.4)
    if len(used) > 1:
        areas = {"All sides": ((0, right), (floor - 6 * text, roof + 11 * text)), **areas}
    return TowerSheet(drawing_bytes(doc), areas, metres, tuple(view.name for view in views if view not in used))
