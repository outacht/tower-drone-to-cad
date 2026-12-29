"""Distance from the drone to the tower, from the GPS position and camera direction stored in several photos."""
from dataclasses import dataclass
from io import BytesIO
from itertools import combinations
from math import cos, hypot, isfinite, radians, sin
import re
from statistics import median

from PIL import Image

from photo_plan import FULL_FRAME_DIAGONAL


METRES_PER_DEGREE = 111_320
MIN_ANGLE = 30  # degrees between two viewing directions
MAX_MISS = 0.25  # largest accepted gap between a line of sight and the tower, relative to the distance
MAX_DISTANCE = 150
NUMBER = r'[^-+\d]{1,4}([-+]?\d+(?:\.\d+)?)'


@dataclass(frozen=True)
class Pose:
    latitude: float
    longitude: float
    yaw: float  # degrees, clockwise from north
    pitch: float  # degrees, positive upwards


def read_pose(data: bytes) -> Pose | None:
    """GPS position and camera direction, as written by DJI and Skydio drones."""
    try:
        with Image.open(BytesIO(data)) as image:
            gps = image.getexif().get_ifd(0x8825)
        position = []
        for reference, value, negative in ((1, 2, "S"), (3, 4, "W")):
            degrees, minutes, seconds = (float(part) for part in gps[value])
            angle = degrees + minutes / 60 + seconds / 3600
            position.append(-angle if str(gps[reference]).upper().startswith(negative) else angle)
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    head = data[:600_000].decode("latin-1")
    block = re.search(r"CameraOrientationNED.*?</[\w-]+:CameraOrientationNED>", head, re.S)
    if block:
        yaw, pitch = (re.search(rf":{name}{NUMBER}", block[0]) for name in ("Yaw", "Pitch"))
    else:
        yaw, pitch = (re.search(rf"Gimbal{name}Degree{NUMBER}", head) for name in ("Yaw", "Pitch"))
    if not yaw or not pitch or not all(isfinite(value) for value in position) or position == [0, 0]:
        return None
    return Pose(*position, float(yaw[1]), float(pitch[1]))


def line_of_sight(pose: Pose, result, focal: float) -> tuple[float, float] | None:
    """Direction of the equipment (east, north) for one metre along the camera axis."""
    pixels = focal * hypot(result.width, result.height) / FULL_FRAME_DIAGONAL
    right = (median((box.xyxy[0] + box.xyxy[2]) / 2 for box in result.boxes) - result.width / 2) / pixels
    up = (result.height / 2 - median((box.xyxy[1] + box.xyxy[3]) / 2 for box in result.boxes)) / pixels
    yaw, pitch = radians(pose.yaw), radians(pose.pitch)
    ahead = cos(pitch) - up * sin(pitch)
    if ahead <= 0:
        return None
    return ahead * sin(yaw) + right * cos(yaw), ahead * cos(yaw) - right * sin(yaw)


def tower_distances(photos: dict) -> dict:
    """photos: key -> (pose, result, focal). Returns key -> distance in metres along the camera axis.

    The tower is the point closest to all the lines of sight. Nothing is returned when the photos are taken
    from too similar directions or when the lines do not meet, for example with two different towers."""
    lines = {}
    usable = {key: item for key, item in photos.items() if item[0] and item[2] and item[1].boxes}
    if len(usable) < 2:
        return {}
    origin = next(iter(usable.values()))[0]
    for key, (pose, result, focal) in usable.items():
        direction = line_of_sight(pose, result, focal)
        if direction:
            east = (pose.longitude - origin.longitude) * METRES_PER_DEGREE * cos(radians(origin.latitude))
            lines[key] = (east, (pose.latitude - origin.latitude) * METRES_PER_DEGREE), direction
    units = [(dx / hypot(dx, dy), dy / hypot(dx, dy)) for _, (dx, dy) in lines.values()]
    if not any(abs(a[0] * b[1] - a[1] * b[0]) >= sin(radians(MIN_ANGLE)) for a, b in combinations(units, 2)):
        return {}
    xx = xy = yy = bx = by = 0.0
    for ((x, y), _), (dx, dy) in zip(lines.values(), units):
        nx, ny = -dy, dx
        offset = nx * x + ny * y
        xx, xy, yy, bx, by = xx + nx * nx, xy + nx * ny, yy + ny * ny, bx + nx * offset, by + ny * offset
    determinant = xx * yy - xy * xy
    tower = (yy * bx - xy * by) / determinant, (xx * by - xy * bx) / determinant
    distances = {}
    for (key, ((x, y), direction)), (dx, dy) in zip(lines.items(), units):
        along = (tower[0] - x) * dx + (tower[1] - y) * dy
        miss = abs((tower[0] - x) * -dy + (tower[1] - y) * dx)
        if not 0.5 <= along <= MAX_DISTANCE or miss > max(1.0, MAX_MISS * along):
            return {}
        distances[key] = along / hypot(*direction)
    return distances
