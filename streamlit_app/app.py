from base64 import b64encode
import csv
from dataclasses import replace
import hashlib
import hmac
from html import escape
from io import BytesIO, StringIO
import logging
import os
from pathlib import Path
import time
from typing import NamedTuple
from zipfile import ZIP_DEFLATED, ZipFile

import ezdxf
from PIL import Image, UnidentifiedImageError
import streamlit as st

from cad import detection_dxf, plan_figure, read_plan
from detection import TILED_WIDTH, Detector, display_label, image_bytes, piece_ids, read_photo
from distance import read_pose, tower_distances
from photo_plan import TowerView, build_plan, build_sheet, focal_35mm, scale_from_distance, scale_from_size
from project import MODEL_3D, NOTE, PLAN_2D, TITLES, equipment_range, is_list_text, load_project, sheet_areas


ROOT = Path(__file__).resolve().parent
SAMPLE_PHOTO = ROOT / "assets" / "tower-overview.webp"
TEST_PHOTOS = Path(os.environ.get("TOWER_TEST_PHOTOS", ROOT.parent / "test_photos"))  # private photos, not part of the app
DEFAULT_WEIGHTS = ROOT / "models" / "best.pt"
MAX_FILES = 20
MAX_BATCH_BYTES = 100 * 1024 * 1024
MAX_DXF_BYTES = 25 * 1024 * 1024
IMAGE_ERRORS = (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError)
DETECTION_MODES = ("Automatic", "Tiled", "Whole photo")
SCALE_METHODS = ("Distance to the tower", "Height of one piece", "No scale")
LOGGER = logging.getLogger(__name__)
PHOTO_TYPES = ("jpg", "jpeg", "png", "webp")
EXAMPLE_DRAWINGS = {
    "sample-tower-elevation.dxf": "2D tower elevation",
    "sample-tower-model.dxf": "3D tower model",
}
EXAMPLE_LINKS = {"2d": "sample-tower-elevation.dxf", "3d": "sample-tower-model.dxf"}


@st.cache_resource(show_spinner=False)
def load_detector(path: str, stamp: int, size: int, device: str, code_stamp: int) -> Detector:
    return Detector(Path(path), device)


def model_settings() -> tuple[str, int, int, str, int] | None:
    path = Path(os.environ.get("TOWER_YOLO_WEIGHTS", DEFAULT_WEIGHTS)).expanduser()
    if path.suffix.lower() != ".pt" or not path.is_file():
        return None
    stat = path.stat()
    return str(path.resolve()), stat.st_mtime_ns, stat.st_size, os.environ.get("TOWER_DEVICE", "cpu"), \
        (ROOT / "detection.py").stat().st_mtime_ns  # a changed detector is loaded again


class Photo(NamedTuple):
    name: str
    data: bytes
    code: str  # hash of the content


@st.cache_data(show_spinner=False, max_entries=60)
def photo_facts(code: str, _data: bytes):
    """Camera position and focal length stored in the photo."""
    return read_pose(_data), focal_35mm(_data)


def detection_csv(boxes) -> bytes:
    with StringIO() as output:
        writer = csv.writer(output)
        writer.writerow(("id", "class", "confidence", "xmin_px", "ymin_px", "xmax_px", "ymax_px"))
        for name, box in zip(piece_ids(boxes), boxes):
            writer.writerow((name, box.label, box.confidence, *box.xyxy))
        return output.getvalue().encode("utf-8")


def cad_library() -> Path:
    return Path(os.environ.get("TOWER_CAD_DIR", ROOT / "cad_files")).expanduser()


def analyze(photos, settings, confidence, mode, frame) -> tuple[dict, dict]:
    """Detect the equipment in every photo that is new or whose settings changed."""
    keys = {photo.code: (photo.code, confidence, mode, settings) for photo in photos}
    done = st.session_state.get("analysis", {})
    done = {key: value for key, value in done.items() if key in keys.values()}
    waiting = [photo for photo in {photo.code: photo for photo in photos}.values() if keys[photo.code] not in done]
    if waiting:
        try:
            with st.spinner("Loading the model"):
                detector = load_detector(*settings)
        except Exception:
            LOGGER.exception("Unable to load the configured detector")
            st.error("The detection model could not be loaded. See the server log.")
            return {}, {}
        progress = st.progress(0.0, text="Looking for equipment")
        for number, photo in enumerate(waiting, 1):
            progress.progress((number - 1) / len(waiting), text=f"Looking for equipment, photo {number} of {len(waiting)}")
            try:
                with read_photo(photo.data) as image:
                    scan_view(frame, image_bytes(image), photo.name, "processing")
                    tiled = mode == "Tiled" or (mode == "Automatic" and image.width >= TILED_WIDTH)
                    done[keys[photo.code]] = detector.detect(image, confidence, tiled)
            except IMAGE_ERRORS:
                done[keys[photo.code]] = "This file could not be opened as a photo."
            except Exception:
                LOGGER.exception("Detection failed on a photo")
                done[keys[photo.code]] = "Detection failed for this photo. See the server log."
        progress.empty()
        frame.empty()
    st.session_state["analysis"] = done
    found = {code: done[key] for code, key in keys.items()}
    return ({code: item for code, item in found.items() if not isinstance(item, str)},
            {code: item for code, item in found.items() if isinstance(item, str)})


def heading(title: str, description: str = "") -> None:
    description_html = f"<p>{escape(description)}</p>" if description else ""
    st.html(f'<div class="workspace-heading"><h2>{escape(title)}</h2>{description_html}</div>')


def open_section(section: str, example: str | None = None) -> None:
    st.session_state["workspace_section"] = section
    st.session_state["show_examples"] = example is not None
    if example is not None:
        st.session_state["cad_drawing"] = f"example:{EXAMPLE_LINKS[example]}"


def open_project(filename: str) -> None:
    st.session_state["workspace_section"] = "Your tower"
    st.session_state["show_examples"] = True
    st.session_state["cad_drawing"] = f"project:{filename}"


def close_examples() -> None:
    st.session_state["show_examples"] = False


def choose_latest_drawing() -> None:
    files = st.session_state.get("cad_uploads") or []
    if files:
        st.session_state["cad_drawing"] = f"upload:{len(files) - 1}:{files[-1].name}"


def project_summary(project) -> None:
    report = project.report
    values = (
        ("Equipment placed", str(len(project.equipment))),
        ("Errors found by eye", str(len(project.flagged))),
        ("Photos used", f"{report['photos_in_model']} / {report['photos']}"),
        ("Typical gap to GPS", f"{report['gps_difference_m']['median']:.2f} m"),
    )
    for column, (label, value) in zip(st.columns(4), values):
        column.metric(label, value)


def project_panel(project) -> None:
    with st.container(border=True, key="cad_equipment"):
        st.subheader("Equipment on the tower")
        project_summary(project)
        rows = []
        for item in project.equipment:
            status, note = project.flagged.get(item["id"], ("", ""))
            rows.append({
                "ID": item["id"], "Type": display_label(item["cls"]), "Level (m)": item["above_ground"],
                "Height (m)": item["height"], "Width (m)": item["width"], "Photos": item["photos"],
                "Check": f"⚠ {status}. {note}." if status else "",
            })
        metres = st.column_config.NumberColumn(format="%.2f", width=75)
        st.dataframe(
            rows, hide_index=True, width="stretch", height=35 * (len(rows) + 1) + 3,
            column_config={
                "ID": st.column_config.TextColumn(width=45), "Type": st.column_config.TextColumn(width=130),
                "Level (m)": metres, "Height (m)": metres, "Width (m)": metres,
                "Photos": st.column_config.NumberColumn(width=60), "Check": st.column_config.TextColumn(width=400),
            },
        )
        st.caption("Level is the height of the centre of the piece above the ground. ⚠ marks errors found by a visual check on the photos.")
        st.download_button(
            "Download equipment CSV", project.csv_data, "equipment.csv", "text/csv", icon=":material/download:",
        )


def overview_tab() -> None:
    st.html("""
    <header class="screen-title">
      <h1>Help</h1>
      <p>How to get a good plan, and what the result can and cannot tell you.</p>
    </header>
    """)
    use, limits = st.columns(2, gap="medium")
    with use, st.container(border=True, key="study_protocol"):
        st.subheader("How to use it")
        st.markdown(
            "1. Open **Photos to plan** and add your drone photos.\n"
            "2. Check the boxes. If a piece is missing, lower the minimum confidence in **Settings**.\n"
            "3. Check the distance to the tower. With two or more photos of the same tower from different sides, "
            "it is found from their GPS data. Otherwise, type it.\n"
            "4. Download the plan and open it in AutoCAD."
        )
        st.button(
            "Start", icon=":material/add_photo_alternate:", type="primary",
            on_click=open_section, args=("Photos to plan",), key="hero_inspection",
        )
    with limits, st.container(border=True, key="study_figure"):
        st.subheader("Good to know")
        st.markdown(
            "- Stay level with the equipment, a few metres away, with the whole piece in the photo.\n"
            "- Use the original photos. Edited or shared copies often lose the GPS position and the lens.\n"
            "- Each photo gives one side of your tower in 2D. The 3D model needs a full flight around the tower, processed outside this app.\n"
            "- The grey lines of the structure are traced from the photo. Level bars are left out, and lines of the background can slip in.\n"
            "- On a new tower, the model misses pieces, mostly radio units. A technician must check every plan."
        )

    project = load_project(cad_library())
    if project is not None:
        heading("Demonstration tower", "Not your tower: 2D and 3D drawings of the tower of our study, made from 344 drone photos.")
        with st.container(border=True, key="demo_project"):
            project_summary(project)
            st.caption(NOTE)
            for column, filename in zip(st.columns(2, gap="medium"), (PLAN_2D, MODEL_3D)):
                column.button(
                    f"Open the {'2D plan' if filename == PLAN_2D else '3D model'}", icon=":material/arrow_outward:",
                    key=f"open_{filename}", on_click=open_project, args=(filename,), width="stretch",
                )

    heading("Example drawings", "Invented towers, to try the viewer.")
    for column, (example, title) in zip(st.columns(2, gap="medium"), (("2d", "2D elevation"), ("3d", "3D model"))):
        with column, st.container(border=True, key=f"demo_{example}"):
            st.image(str(ROOT / "assets" / f"cad-{example}.webp"), width="stretch")
            st.button(
                f"Open the {title}", icon=":material/arrow_outward:", key=f"open_example_{example}",
                on_click=open_section, args=("Your tower", example), width="stretch",
            )


def scan_view(slot, data: bytes, filename: str, mode: str, replay: int = 0) -> None:
    encoded = b64encode(data).decode("ascii")
    slot.html(f"""
    <figure class="scan-view" data-mode="{mode}" data-replay="{replay}">
      <div class="scan-photo">
        <img src="data:image/png;base64,{encoded}" alt="{escape(filename, quote=True)}">
        <span class="scan-beam" aria-hidden="true"></span>
      </div>
    </figure>
    """)


def model_details(settings) -> None:
    with st.expander("Model details"):
        if settings is None:
            st.caption("Connect a trained checkpoint to see its model details.")
            return
        try:
            details = load_detector(*settings).details()
        except ImportError:
            st.caption("Install the inference dependencies to read the checkpoint.")
            return
        except Exception:
            LOGGER.exception("Unable to read model details from the configured checkpoint")
            st.caption("Model details could not be loaded. Check the server log.")
            return
        details["Model"].insert(1, ("Checkpoint", Path(settings[0]).name))
        sections = []
        for title, fields in details.items():
            if not fields:
                continue
            rows = "".join(
                f"<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>"
                for label, value in fields
            )
            sections.append(f'<section><h4>{escape(title)}</h4><dl>{rows}</dl></section>')
        st.html(f'<div class="model-details">{"".join(sections)}</div>')


def count_text(boxes) -> str:
    """For example: 12 pieces found: 6 antennas, 1 microwave dish, 5 remote radio units."""
    counts = {}
    for box in boxes:
        counts[box.label] = counts.get(box.label, 0) + 1
    parts = [f"{number} {display_label(label).lower()}{'' if number == 1 else 'es' if label == 'mw' else 's'}"
             for label, number in sorted(counts.items())]
    return f"**{len(boxes)} {'piece' if len(boxes) == 1 else 'pieces'} found:** {', '.join(parts)}"


def remember(store: str, code: str, key: str) -> None:
    """Keep what the user typed for one photo while another photo is shown."""
    st.session_state.setdefault(store, {})[code] = st.session_state[key]


def photo_distance(code: str, automatic: dict) -> float | None:
    typed = st.session_state.get("typed_distance", {})
    return typed[code] if code in typed else automatic.get(code)


def photo_focal(photo: Photo) -> float | None:
    return photo_facts(photo.code, photo.data)[1] or st.session_state.get("typed_focal", {}).get(photo.code)


def distance_scale(photo: Photo, result, automatic: dict) -> float | None:
    distance, focal = photo_distance(photo.code, automatic), photo_focal(photo)
    return scale_from_distance(result.width, result.height, focal, distance) if distance and focal else None


def scale_controls(photo: Photo, result, automatic: dict) -> float | None:
    """Metres per pixel for this photo, or None to draw in pixels."""
    method = st.segmented_control(
        "How should the plan be sized?", SCALE_METHODS, default=SCALE_METHODS[0], key="plan_scale", required=True,
    )
    code = photo.code
    if method == SCALE_METHODS[2]:
        return None
    if method == SCALE_METHODS[1]:
        first, second = st.columns(2)
        names = piece_ids(result.boxes)
        heights = [box.xyxy[3] - box.xyxy[1] for box in result.boxes]
        index = first.selectbox(
            "Piece", range(len(names)), index=heights.index(max(heights)), key=f"piece_{code}_{len(names)}",
            format_func=lambda item: f"{names[item]} · {display_label(result.boxes[item].label)}",
        )
        known = second.number_input(
            "Its real height (m)", 0.05, 20.0, value=None, step=0.05, placeholder="For example 2.50", key=f"height_{code}",
        )
        if not known:
            st.info("Enter the real height to get the plan in metres.")
            return None
        return scale_from_size(result.boxes[index], known)

    stored = photo_facts(code, photo.data)[1]
    columns = st.columns(1 if stored else 2)
    estimate = automatic.get(code)
    value = photo_distance(code, automatic)
    key = f"distance_{code}_{estimate or 0:.1f}"
    columns[0].number_input(
        "Distance from the drone to the tower (m)", 0.5, 500.0, value=round(value, 1) if value else None, step=0.5, format="%.1f",
        placeholder="For example 6.0", key=key, on_change=remember, args=("typed_distance", code, key),
    )
    if not stored:
        focal_key = f"focal_{code}"
        columns[1].number_input(
            "Lens, 35 mm equivalent (mm)", 5.0, 2000.0, value=st.session_state.get("typed_focal", {}).get(code), step=1.0,
            placeholder="For example 24", key=focal_key, on_change=remember, args=("typed_focal", code, focal_key),
            help="This photo does not store the focal length. It is in the camera data sheet.",
        )
    if estimate and code not in st.session_state.get("typed_distance", {}):
        st.caption(":material/check_circle: Distance found automatically from the GPS of your photos. Correct it if you measured it.")
    elif not value:
        st.info("Enter the distance to get the plan in metres, or add photos of the same tower from other sides to find it automatically.")
    return distance_scale(photo, result, automatic)


def all_results(photos, results, automatic) -> bytes:
    """ZIP with the plan, the photo with boxes and the list of every photo."""
    with BytesIO() as buffer:
        with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
            for number, photo in enumerate(photos, 1):
                result = results.get(photo.code)
                if result is None or not result.boxes:
                    continue
                scale = distance_scale(photo, result, automatic)
                folder = f"{number:02d}-{Path(photo.name).stem or 'photo'}"
                archive.writestr(f"{folder}/plan-{'metres' if scale else 'pixels'}.dxf", build_plan(result, scale).dxf)
                archive.writestr(f"{folder}/photo-with-boxes.png", result.preview)
                archive.writestr(f"{folder}/equipment.csv", detection_csv(result.boxes))
            sheet = build_sheet(tower_views(photos, results, automatic))
            if sheet:
                archive.writestr("tower-all-sides.dxf", sheet.dxf)
        return buffer.getvalue()


def result_panel(photo: Photo, result, photos, results, automatic) -> None:
    name = Path(photo.name).stem or "photo"
    st.markdown(count_text(result.boxes))
    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True, key="result_photo"):
        st.subheader("Equipment found")
        whole = st.toggle("Show the whole photo", key="whole_photo")
        st.image(result.preview if whole else result.closeup, width="stretch")
        st.caption(":green[**A**] antenna · :blue[**M**] microwave dish · :orange[**R**] remote radio unit. The percentage is the confidence of the model.")
    table = left.container(border=True, key="result_table")
    with right, st.container(border=True, key="photo_plan"):
        st.subheader("AutoCAD plan")
        chart = st.container()
        scale = scale_controls(photo, result, automatic)
        plan = build_plan(result, scale)
        drawing = read_plan(plan.dxf)
        drawing = replace(drawing, labels=[label for label in drawing.labels if label[0][0] < plan.list_x])
        figure = plan_figure(drawing, "Top (XY)", area=plan.area)
        figure.update_layout(height=520, showlegend=False)
        figure.update_xaxes(title="metres" if scale else "pixels")
        figure.update_yaxes(title=None)
        chart.plotly_chart(figure, width="stretch", config={"displaylogo": False}, key="photo_plan_chart")
        st.download_button(
            "Download AutoCAD plan (DXF)", plan.dxf, f"{name}-plan-{'metres' if scale else 'pixels'}.dxf",
            "application/dxf", icon=":material/download:", type="primary", width="stretch", key="download_plan",
        )
        more, everything = st.columns(2)
        with more.popover("Other files", width="stretch"):
            st.download_button("Photo with boxes (PNG)", result.preview, f"{name}-boxes.png", "image/png", width="stretch")
            st.download_button("Equipment list (CSV)", detection_csv(result.boxes), f"{name}-equipment.csv", "text/csv", width="stretch")
            st.download_button("Boxes in pixels (DXF)", detection_dxf(result), f"{name}-pixels.dxf", "application/dxf", width="stretch")
        if len(photos) > 1:
            everything.download_button(
                f"All {len(photos)} photos (ZIP)", lambda: all_results(photos, results, automatic), "tower-plans.zip",
                "application/zip", width="stretch", key="download_all",
            )
        st.caption("Sizes are estimates from one photo. A technician must check the plan.")

    with table:
        st.subheader("Equipment list")
        digits = "%.2f" if scale else "%.0f"
        st.dataframe(
            [{**row, "Confidence": 100 * row["Confidence"]} for row in plan.rows], hide_index=True, width="stretch", height=35 * (len(plan.rows) + 1) + 3,
            column_config={
                "ID": st.column_config.TextColumn(width=45), "Type": st.column_config.TextColumn(width=122),
                "Confidence": st.column_config.NumberColumn(format="%.0f%%", width=80, help="How sure the model is, from 0 to 100 %"),
                **{key: st.column_config.NumberColumn(key.split(" ")[0], format=digits, width=62) for key in plan.rows[0] if key.endswith(("(m)", "(px)"))},
            },
        )
        st.caption(f"Sizes in {'metres' if scale else 'pixels'}. Level is the height of the centre of the piece above the lowest piece found.")


def sample_photos() -> list[Path]:
    real = sorted(path for path in TEST_PHOTOS.glob("*") if path.suffix[1:].lower() in PHOTO_TYPES) if TEST_PHOTOS.is_dir() else []
    return real[:MAX_FILES] or ([SAMPLE_PHOTO] if SAMPLE_PHOTO.is_file() else [])


def set_sample(active: bool) -> None:
    st.session_state["use_sample"] = active


def tower_views(photos, results, automatic) -> list[TowerView]:
    views = []
    for photo in photos:
        result = results.get(photo.code)
        if result is not None and result.boxes:
            pose = photo_facts(photo.code, photo.data)[0]
            views.append(TowerView(Path(photo.name).stem or "photo", result, distance_scale(photo, result, automatic), pose.yaw if pose else None))
    return views


def inspection_tab(settings) -> None:
    st.session_state["tower_views"] = []
    st.html("""
    <header class="screen-title">
      <h1>From drone photos to an AutoCAD plan</h1>
      <p>Add photos of a cell tower. The equipment is found and drawn automatically.</p>
    </header>
    """)
    files = st.file_uploader(
        "Add your photos", type=list(PHOTO_TYPES), accept_multiple_files=True, key="photo_files",
        help="JPEG, PNG or WebP, up to 20 photos and 100 MB. Use the original files: they contain the GPS position and the lens.",
    )
    samples = sample_photos()
    if files:
        set_sample(False)
    use_sample = st.session_state.get("use_sample", False)
    if not files and not use_sample:
        if samples:
            label = f"Try with {len(samples)} example photos" if len(samples) > 1 else "Try with an example photo"
            st.button(label, icon=":material/play_circle:", key="try_sample", type="primary", on_click=set_sample, args=(True,),
                      disabled=settings is None)
        steps = (
            ("1", "Add photos", "Take them level with the equipment, close to the tower, from several sides."),
            ("2", "Check the result", "Each antenna, microwave dish and radio unit gets a box and an ID."),
            ("3", "Download the plan", "A DXF file with sizes in metres, ready to open in AutoCAD."),
        )
        for column, (number, title, text) in zip(st.columns(3, gap="medium"), steps):
            column.html(f'<div class="step"><b>{number}</b><div><h3>{title}</h3><p>{text}</p></div></div>')
        if settings is None:
            st.warning("The detection model is missing. Place it in models/best.pt and reload the page.")
        return
    if settings is None:
        st.warning("The detection model is missing. Place it in models/best.pt and reload the page.")
        return
    if len(files) > MAX_FILES or sum(file.size for file in files) > MAX_BATCH_BYTES:
        st.error("Too many photos at once. Keep at most 20 photos and 100 MB.")
        return
    if use_sample:
        st.button("Close the example", icon=":material/close:", key="close_sample", on_click=set_sample, args=(False,))
    sources = [(file.name, file.getvalue()) for file in files] or [(path.name, path.read_bytes()) for path in samples]
    photos = [Photo(name, data, hashlib.sha256(data).hexdigest()[:16]) for name, data in sources]

    body = st.container()
    with st.expander("Settings", icon=":material/tune:"):
        first, second = st.columns(2, gap="medium")
        confidence = first.slider(
            "Minimum confidence", 0.05, 0.95, 0.25, step=0.05, format="%.2f", key="confidence",
            help="Lower: more pieces are found, with more mistakes. Higher: fewer pieces, more certain.",
        )
        mode = second.selectbox(
            "Detection mode", DETECTION_MODES, key="mode",
            help=f"Automatic is the best choice. Tiled looks at nine parts of the photo, which finds small pieces in photos at least "
                 f"{TILED_WIDTH} px wide. Whole photo looks once.",
        )
        demonstrated = st.button("Play the scan animation", key="preview_scan", icon=":material/center_focus_weak:")
        model_details(settings)

    with body:
        frame = st.empty()
        results, errors = analyze(photos, settings, confidence, mode, frame)
        if not results and not errors:
            return
        index = 0
        if len(photos) > 1:
            def option(item):
                result = results.get(photos[item].code)
                return f"{Path(photos[item].name).stem} · {len(result.boxes) if result else '!'}"
            index = st.segmented_control(
                "Choose a photo (the number is how many pieces were found)", range(len(photos)), default=0, format_func=option,
                key=f"photo_{hashlib.sha256(''.join(photo.code for photo in photos).encode()).hexdigest()[:12]}", required=True,
            ) or 0
        automatic = tower_distances({
            item.code: (photo_facts(item.code, item.data)[0], results[item.code], photo_focal(item))
            for item in photos if item.code in results
        })
        st.session_state["tower_views"] = tower_views(photos, results, automatic)
        photo = photos[index]
        if demonstrated:
            st.session_state["scan_replays"] = st.session_state.get("scan_replays", 0) + 1
            with read_photo(photo.data) as image:
                scan_view(frame, image_bytes(image), photo.name, "demo", st.session_state["scan_replays"])
        if photo.code in errors:
            st.error(errors[photo.code])
            return
        result = results[photo.code]
        if not result.boxes:
            st.info("No equipment was found in this photo. Try a closer photo, or lower the minimum confidence in Settings.")
            st.image(result.preview, width="stretch")
            return
        result_panel(photo, result, photos, results, automatic)


def tower_tab() -> None:
    """Drawing of the uploaded tower. The demonstration tower appears only when it was opened from Help."""
    if st.session_state.get("show_examples", st.query_params.get("example") is not None):
        viewer_tab()
        return
    st.html("""
    <header class="screen-title">
      <h1>Your tower</h1>
      <p>One AutoCAD drawing with every side you photographed, made only from your photos.</p>
    </header>
    """)
    sheet = build_sheet(st.session_state.get("tower_views", []))
    if sheet is None:
        with st.container(border=True, key="no_tower"):
            st.subheader("No drawing yet")
            st.markdown("Add photos of your tower. Its drawing appears here.")
            st.button("Add photos", icon=":material/add_photo_alternate:", type="primary", on_click=open_section,
                      args=("Photos to plan",), key="add_tower_photos")
        return
    chooser, download = st.columns([3.7, .9], gap="medium", vertical_alignment="bottom")
    side = next(iter(sheet.areas))
    if len(sheet.areas) > 1:
        side = chooser.selectbox("Show", tuple(sheet.areas), key=f"tower_side_{hashlib.sha256(''.join(sheet.areas).encode()).hexdigest()[:12]}")
    download.download_button(
        "Download DXF", sheet.dxf, "tower-all-sides.dxf", "application/dxf",
        icon=":material/download:", width="stretch", type="primary", key="download_tower",
    )
    with st.container(border=True, key="tower_canvas"):
        area = sheet.areas[side]
        drawing = read_plan(sheet.dxf)
        if side == "All sides":  # the IDs would cover each other at this size
            drawing = replace(drawing, labels=[label for label in drawing.labels if label[1].startswith("VIEW ")])
        figure = plan_figure(drawing, "Top (XY)", area=area)
        figure.update_xaxes(title="metres" if sheet.metres else "pixels", showticklabels=False)
        figure.update_yaxes(title=None)
        st.plotly_chart(figure, width="stretch", config={"displaylogo": False}, key="tower_chart")
    if sheet.left_out:
        st.warning(f"Not in this drawing, because the distance to the tower is missing: {', '.join(sheet.left_out)}. Type it in Photos to plan.")
    st.caption(
        "Grey: structure traced from the photos. A piece seen from two sides appears in both views. "
        "Sizes are estimates. A technician must check the drawing."
    )


def viewer_tab() -> None:
    st.html("""
    <header class="screen-title">
      <h1>Example drawings</h1>
      <p>These are not your tower. You can also open your own DXF file.</p>
    </header>
    """)
    st.button("Back to your tower", icon=":material/arrow_back:", key="close_examples", on_click=close_examples)
    chooser, options_area, download = st.columns([1.3, 2.4, .9], gap="medium", vertical_alignment="bottom")
    canvas = st.container()
    with st.expander("Open your own DXF file", icon=":material/upload_file:"):
        drawing_files = st.file_uploader(
            "DXF files", type=["dxf"], accept_multiple_files=True, key="cad_uploads", on_change=choose_latest_drawing,
            help="For a DWG file, save it as ASCII DXF in AutoCAD first.",
        )
    with chooser:
        library = cad_library()
        project = load_project(library)
        plans = sorted(path for path in library.iterdir() if path.is_file() and path.suffix.lower() == ".dxf") if library.is_dir() else []
        choices = [(f"upload:{index}:{item.name}", "Your file", item.name, item) for index, item in enumerate(drawing_files)]
        choices.extend(
            (f"project:{item.name}", "Tower", TITLES.get(item.name, item.name) if project else item.name, item) for item in plans
        )
        for filename, title in EXAMPLE_DRAWINGS.items():
            path = ROOT / "examples" / filename
            if path.is_file():
                choices.append((f"example:{filename}", "Example", title, path))

        if not choices:
            canvas.info("Open a DXF file below to see it here.")
            return
        example = st.query_params.get("example")
        preferred = f"example:{EXAMPLE_LINKS.get(example)}"
        items = {item[0]: item[1:] for item in choices}
        default = next((index for index, key in enumerate(items) if key == preferred), 0)
        if st.session_state.get("cad_drawing") not in items:
            st.session_state.pop("cad_drawing", None)
        selected = st.selectbox(
            "Drawing", tuple(items), index=default, key="cad_drawing",
            format_func=lambda key: items[key][1] if items[key][0] == "Tower" else f"{items[key][0]}: {items[key][1]}",
        )
        origin, title, item = items[selected]

    drawing_display = canvas.container(border=True, key="cad_canvas")
    with drawing_display:
        try:
            size = item.stat().st_size if origin != "Your file" else item.size
            if size > MAX_DXF_BYTES:
                raise ValueError("The DXF exceeds 25 MB. Export a lighter drawing.")
            data = item.read_bytes() if origin != "Your file" else item.getvalue()
            drawing = read_plan(data)
        except ValueError as error:
            st.error(str(error))
            return
        except (ezdxf.DXFError, OSError, TypeError, IndexError, RecursionError):
            st.error("The DXF could not be opened. Export a valid ASCII DXF and try again.")
            return

    with options_area:
        reviewed = project is not None and origin == "Tower" and item.name in TITLES
        options = {}
        if reviewed and item.name == PLAN_2D:
            areas = sheet_areas(project)
            view = "Top (XY)"
            options["area"] = areas[st.segmented_control("Show", tuple(areas), default=next(iter(areas)), key="project_area", required=True)]
            drawing = replace(drawing, labels=[label for label in drawing.labels if not is_list_text(label[0])])
        else:
            names = {"Orbit (3D)": "3D, turn with the mouse", "Front (XZ)": "Front", "Side (YZ)": "Side", "Top (XY)": "Top"}
            view = st.segmented_control(
                "Show", tuple(names), default="Orbit (3D)" if drawing.is_3d else "Top (XY)", format_func=names.get,
                key=f"view-{hashlib.sha256(data).hexdigest()[:20]}", required=True,
            )
            if reviewed and view != "Top (XY)" and drawing_display.toggle("Zoom to the equipment", value=True, key="project_zoom"):
                options["heights"] = equipment_range(project)
        if reviewed:
            options["flagged"] = frozenset(project.flagged)
    download.download_button(
        "Download DXF", data, item.name, "application/dxf",
        icon=":material/download:", width="stretch", type="primary",
    )
    with drawing_display:
        st.plotly_chart(
            plan_figure(drawing, view, **options), width="stretch", config={"displaylogo": False},
        )
        if origin == "Example":
            st.caption("Example drawing, not a real tower. Sizes are in metres.")
        hidden = {name: count for name, count in drawing.unsupported.items() if name != "POINT"}
        if hidden:
            entities = ", ".join(f"{name} ({count})" for name, count in sorted(hidden.items()))
            st.caption(f"Not shown in this preview: {entities}.")
        if reviewed:
            st.caption(f"{NOTE} Red IDs are errors found by a visual check.")
            project_panel(project)


def signed_in() -> bool:
    """On a public server, TOWER_APP_PASSWORD holds the password. Without it, the app is open, as on a private computer."""
    password = os.environ.get("TOWER_APP_PASSWORD", "")
    if not password or st.session_state.get("signed_in"):
        return True
    with st.form("sign_in"):
        st.subheader("Tower Inspection")
        given = st.text_input("Password", type="password")
        sent = st.form_submit_button("Open the app", type="primary")
    if sent:
        if hmac.compare_digest(given.encode(), password.encode()):
            st.session_state["signed_in"] = True
            st.rerun()
        time.sleep(1)  # slows down guessing
        st.error("Wrong password.")
    return False


def main() -> None:
    st.set_page_config(
        page_title="Tower Inspection", page_icon="📡", layout="wide", initial_sidebar_state="auto",
    )
    if not signed_in():
        return
    st.html(ROOT / "workspace.css")
    settings = model_settings()
    default_tab = {
        "cad": "Your tower", "overview": "Help",
    }.get(st.query_params.get("view"), "Photos to plan")
    active = st.session_state.get("workspace_section", default_tab)
    with st.sidebar:
        st.html("""
        <div class="lab-brand">
          <span class="lab-mark" aria-hidden="true"><i></i></span>
          <div><strong>Tower Inspection</strong><small>Photos to AutoCAD</small></div>
        </div>
        """)
        with st.container(key="lab_navigation"):
            for tab, icon in (
                ("Photos to plan", ":material/add_photo_alternate:"),
                ("Your tower", ":material/view_in_ar:"),
                ("Help", ":material/help:"),
            ):
                st.button(
                    tab, key=f"nav_{tab}", icon=icon, width="stretch",
                    type="primary" if tab == active else "secondary",
                    on_click=open_section, args=(tab,),
                )
        state = "Model ready" if settings else "Model missing"
        model_name = "YOLO26s" if settings and Path(settings[0]) == DEFAULT_WEIGHTS.resolve() else "YOLO detector"
        mood = " ready" if settings else ""
        st.html(f"""
        <div class="lab-model{mood}">
          <span class="lab-indicator"></span>
          <div><strong>{model_name}</strong><small>{state}</small></div>
        </div>
        """)

    with st.container(key="lab_content"):
        images, cad, overview = st.tabs(
            ("Photos to plan", "Your tower", "Help"), default=default_tab,
            key="workspace_section", on_change="rerun",
        )
        with images:
            inspection_tab(settings)
        with cad:
            tower_tab()
        with overview:
            overview_tab()


if __name__ == "__main__":
    main()
