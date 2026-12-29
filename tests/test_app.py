"""Quick checks of the app. No model, photo or network is needed: python -m unittest discover tests"""
from io import BytesIO, StringIO
from math import cos, radians, sin
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import ezdxf
from PIL import Image, ImageDraw
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "streamlit_app"
sys.path.insert(0, str(APP))

from detection import Detection, PhotoResult, annotated, piece_ids, read_photo
from distance import Pose, tower_distances
from photo_plan import TowerView, build_plan, build_sheet, side_name, scale_from_distance, scale_from_size
from project import load_project
from structure import trace_structure

BOXES = (
    Detection(0, "antenna", 0.9, (600, 100, 700, 600)),
    Detection(2, "rru", 0.4, (400, 500, 500, 600)),
    Detection(0, "antenna", 0.5, (200, 100, 300, 500)),
    Detection(1, "mw", 0.7, (450, 200, 550, 300)),
)


def result(boxes=BOXES, size=(1000, 800)):
    return PhotoResult(*size, boxes, b"", b"")


class PlanTest(unittest.TestCase):
    def test_ids_go_from_left_to_right(self):
        self.assertEqual(piece_ids(BOXES), ["A2", "R1", "A1", "M1"])

    def test_plan_is_valid_and_in_metres(self):
        plan = build_plan(result(), scale_from_size(BOXES[0], 2.5))
        heights = {row["ID"]: row["Height (m)"] for row in plan.rows}
        self.assertAlmostEqual(heights["A2"], 2.5)
        self.assertAlmostEqual(heights["A1"], 2.0)
        doc = ezdxf.read(StringIO(plan.dxf.decode()))
        self.assertFalse(doc.audit().errors)
        self.assertEqual(len(doc.modelspace().query("INSERT")), len(BOXES))

    def test_plan_without_scale_is_in_pixels(self):
        self.assertIn("Height (px)", build_plan(result(), None).rows[0])

    def test_photo_with_boxes(self):
        photo = Image.new("RGB", (1000, 800))
        for close in (False, True):
            self.assertEqual(Image.open(BytesIO(annotated(photo, BOXES, close))).format, "PNG")


class TowerSheetTest(unittest.TestCase):
    def test_sheet_follows_the_uploaded_photos(self):
        few = result(BOXES[:2])
        sheet = build_sheet([TowerView("a", result(), .01, 180.0), TowerView("b", few, .01, 90.0)])
        self.assertEqual(len(ezdxf.read(StringIO(sheet.dxf.decode())).modelspace().query("INSERT")), len(BOXES) + 2)
        self.assertEqual(list(sheet.areas), ["All sides", "1. a, north side", "2. b, west side"])
        self.assertNotEqual(sheet.dxf, build_sheet([TowerView("b", few, .01, 90.0)]).dxf)
        self.assertIsNone(build_sheet([]))

    def test_photo_without_scale_is_reported(self):
        sheet = build_sheet([TowerView("a", result(), .01, None), TowerView("b", result(), None, None)])
        self.assertEqual(sheet.left_out, ("b",))

    def test_side_seen_by_the_camera(self):
        self.assertEqual([side_name(yaw) for yaw in (0, 90, 180, -90, 142)], ["south", "west", "north", "east", "north-west"])

    def test_structure_is_traced_from_the_photo(self):
        photo = Image.new("RGB", (1000, 800), "white")
        ImageDraw.Draw(photo).rectangle((350, 50, 380, 790), fill="black")  # a mast between the pieces
        ImageDraw.Draw(photo).rectangle((0, 700, 1000, 720), fill="black")  # a road
        lines = trace_structure(photo, BOXES)
        self.assertTrue(lines)
        self.assertTrue(all(345 < x < 385 for x1, _, x2, _ in lines for x in (x1, x2)))
        self.assertEqual(trace_structure(photo, ()), ())


class PhotoTest(unittest.TestCase):
    def test_jpeg_with_a_preview_inside_is_accepted(self):
        file = BytesIO()
        Image.new("RGB", (400, 300), "red").save(file, "MPO", save_all=True, append_images=[Image.new("RGB", (40, 30))])
        self.assertEqual(Image.open(file).format, "MPO")
        self.assertEqual(read_photo(file.getvalue()).size, (400, 300))


class PasswordTest(unittest.TestCase):
    def test_app_is_closed_until_the_right_password(self):
        with patch.dict(os.environ, {"TOWER_APP_PASSWORD": "right"}):
            app = AppTest.from_file(str(APP / "app.py"), default_timeout=30).run()
            self.assertFalse(app.tabs)
            app.text_input[0].set_value("wrong")
            app.button[0].click().run()
            self.assertEqual(len(app.error), 1)
            self.assertFalse(app.tabs)
            app.text_input[0].set_value("right")
            app.button[0].click().run()
            self.assertTrue(app.tabs)
            self.assertFalse(app.exception)

    def test_app_is_open_without_a_password(self):
        with patch.dict(os.environ, {"TOWER_APP_PASSWORD": ""}):
            self.assertTrue(AppTest.from_file(str(APP / "app.py"), default_timeout=30).run().tabs)


class DistanceTest(unittest.TestCase):
    def photos(self, bearings, distance=8.0):
        """Cameras around a tower, all aimed at it."""
        middle = result((Detection(0, "antenna", 0.9, (450, 300, 550, 500)),))
        found = {}
        for bearing in bearings:
            east, north = distance * sin(radians(bearing)), distance * cos(radians(bearing))
            pose = Pose(45 + north / 111_320, 5 + east / (111_320 * cos(radians(45))), bearing + 180, 0)
            found[bearing] = pose, middle, 24.0
        return found

    def test_distance_from_several_sides(self):
        for value in tower_distances(self.photos((0, 90, 200))).values():
            self.assertAlmostEqual(value, 8.0, places=2)

    def test_no_distance_from_one_side(self):
        self.assertEqual(tower_distances(self.photos((0, 5))), {})
        self.assertEqual(tower_distances(self.photos((0,))), {})

    def test_scale_from_distance(self):
        # full-frame camera, 36 x 24 mm, 24 mm lens, 6 m away: the photo is 9 m wide
        self.assertAlmostEqual(scale_from_distance(3600, 2400, 24, 6) * 3600, 9.0, places=2)


class PagesTest(unittest.TestCase):
    def test_pages_open(self):
        from streamlit.testing.v1 import AppTest

        for view in ("", "cad", "overview"):
            page = AppTest.from_file(str(APP / "app.py"), default_timeout=60)
            if view:
                page.query_params["view"] = view
            page.run()
            self.assertFalse(page.exception, view)

    def test_tower_drawings_are_complete(self):
        project = load_project(APP / "cad_files")
        self.assertEqual(len(project.equipment), 26)
        self.assertEqual(set(project.flagged), {"A3", "A4", "R1", "R2", "R3", "R6"})


if __name__ == "__main__":
    unittest.main()
