"""Reconstructed tower shown as an example: the two drawings, the equipment table and the visual check."""
import csv
from dataclasses import dataclass
import json
from pathlib import Path


PLAN_2D, MODEL_3D = "tower_2d.dxf", "tower_3d.dxf"
TITLES = {PLAN_2D: "Demonstration tower, 2D plan", MODEL_3D: "Demonstration tower, 3D model"}
STATUS = {"wrong_type": "Wrong type", "repeat": "Counted twice"}
NOTE = (
    "Automatic result for one tower. Sizes and positions are estimates and were not measured on site. "
    "A technician must check the plan."
)
LIST_X, LIST_Y = 14.0, 25.5  # the equipment list of the 2D sheet starts right of LIST_X and below LIST_Y


@dataclass(frozen=True)
class Project:
    equipment: tuple[dict, ...]
    flagged: dict[str, tuple[str, str]]
    report: dict
    csv_data: bytes


def load_project(library: Path) -> Project | None:
    names = (PLAN_2D, MODEL_3D, "equipment.csv", "review.csv", "report_3d.json")
    if not all((library / name).is_file() for name in names):
        return None
    data = (library / "equipment.csv").read_bytes()
    equipment = []
    for row in csv.DictReader(data.decode("utf-8").splitlines()):
        equipment.append({
            "id": row["id"], "cls": row["cls"], "photos": int(row["photos"]),
            **{key: float(row[key]) for key in ("above_ground", "height", "width")},
        })
    with (library / "review.csv").open(encoding="utf-8", newline="") as file:
        flagged = {row["id"]: (STATUS.get(row["status"], row["status"]), row["note"]) for row in csv.DictReader(file)}
    report = json.loads((library / "report_3d.json").read_text(encoding="utf-8"))
    return Project(tuple(equipment), flagged, report, data)


def equipment_range(project: Project) -> tuple[float, float]:
    """Heights in metres that contain all the equipment, with a margin."""
    low = min(item["above_ground"] - item["height"] / 2 for item in project.equipment)
    high = max(item["above_ground"] + item["height"] / 2 for item in project.equipment)
    return low - 1, high + 1


def sheet_areas(project: Project) -> dict[str, tuple[tuple[float, float], tuple[float, float]] | None]:
    """Parts of the 2D sheet: name -> (x range, y range) in drawing metres. None shows the whole sheet."""
    heights = equipment_range(project)
    return {
        "Front view": ((-3, 3), heights),
        "Side view": ((6, 12), heights),
        "Top view": ((14.5, 21.5), (26, 33)),
        "Full sheet": None,
    }


def is_list_text(point) -> bool:
    return point[0] >= LIST_X and point[1] <= LIST_Y
