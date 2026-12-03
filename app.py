import csv
import io
import hashlib
from decimal import Decimal

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, ImageDraw, UnidentifiedImageError
from streamlit_image_coordinates import streamlit_image_coordinates


# ── Page setup ────────────────────────────────────────────────────────────────
def configure_page() -> None:
    st.set_page_config(
        page_title="Plot Digitizer",
        page_icon="📈",
        layout="wide",
    )


# ── Image loading ────────────────────────────────────────────────────────────
def load_first_frame(uploaded_file) -> Image.Image:
    """Open an uploaded image, correct EXIF orientation, and return RGB."""
    with Image.open(uploaded_file) as image:
        image.seek(0)
        transposed = ImageOps.exif_transpose(image)
        return transposed.convert("RGB")


# ── Session state ─────────────────────────────────────────────────────────────
DATASET_PALETTE = (
    (220, 50, 50),
    (30, 120, 220),
    (40, 170, 80),
    (230, 150, 20),
    (150, 70, 200),
    (20, 170, 170),
)


def make_dataset(name: str, index: int, dataset_id: int | None = None) -> dict:
    return {
        "id": dataset_id if dataset_id is not None else index,
        "name": name,
        "color": DATASET_PALETTE[index % len(DATASET_PALETTE)],
        "points": [],
    }


def ensure_dataset_ids() -> None:
    datasets = st.session_state.data_points
    used_ids = set()
    for index, dataset in enumerate(datasets):
        dataset_id = dataset.get("id")
        if not isinstance(dataset_id, int) or dataset_id in used_ids:
            dataset_id = max(used_ids, default=-1) + 1
            if dataset_id in used_ids:
                dataset_id = index
            while dataset_id in used_ids:
                dataset_id += 1
        dataset["id"] = dataset_id
        used_ids.add(dataset_id)


def active_dataset() -> dict:
    ensure_dataset_ids()
    datasets = st.session_state.data_points
    dataset_ids = [dataset["id"] for dataset in datasets]
    active_id = st.session_state.get("active_dataset")
    if active_id not in dataset_ids:
        active_id = dataset_ids[0]
        st.session_state.active_dataset = active_id

    return next(dataset for dataset in datasets if dataset["id"] == active_id)


def initialize_click_state() -> None:
    if "data_points" not in st.session_state:
        st.session_state.data_points = [make_dataset("Dataset 1", 0, 0)]
    ensure_dataset_ids()
    if "active_dataset" not in st.session_state:
        st.session_state.active_dataset = st.session_state.data_points[0]["id"]
    if "next_dataset_id" not in st.session_state:
        st.session_state.next_dataset_id = max(
            (dataset["id"] for dataset in st.session_state.data_points),
            default=-1,
        ) + 1


def get_image_id(uploaded_file) -> str:
    """Create a stable identifier for the currently uploaded image."""
    contents = uploaded_file.getvalue()
    return hashlib.sha256(contents).hexdigest()


def reset_for_new_image(image_id: str) -> None:
    """Central reset for all state belonging to the currently uploaded image."""
    if st.session_state.get("image_id") == image_id:
        return

    st.session_state.image_id = image_id
    st.session_state.data_points = [make_dataset("Dataset 1", 0, 0)]
    st.session_state.active_dataset = 0
    st.session_state.next_dataset_id = 1
    st.session_state.previous_data_click = None
    st.session_state.last_processed_click = None
    st.session_state.click_epoch += 1

    st.session_state.calibration_points = []
    st.session_state.calibration_values = {}
    st.session_state.previous_calibration_click = None
    st.session_state.calibration_step = 0
    st.session_state.cached_transform = None
    st.session_state.image_shape = None

    st.session_state.x_axis_mode = "Linear"
    st.session_state.y_axis_mode = "Linear"
    st.session_state.x_axis_name = "X"
    st.session_state.y_axis_name = "Y"

    for widget_key in (
        "x_axis_mode_control",
        "y_axis_mode_control",
        "x_axis_name_control",
        "y_axis_name_control",
        "cal_x0",
        "cal_y0",
        "cal_x1",
        "cal_y1",
    ):
        st.session_state.pop(widget_key, None)


def undo_last_point() -> None:
    dataset = active_dataset()
    if dataset["points"]:
        removed = dataset["points"].pop()
        st.session_state.previous_data_click = removed
        st.session_state.last_processed_click = removed


def redo_calibration() -> None:
    st.session_state.calibration_points = []
    st.session_state.calibration_values = {}
    st.session_state.previous_calibration_click = None
    st.session_state.calibration_step = 0
    st.session_state.cached_transform = None
    st.session_state.last_processed_click = None
    st.session_state.click_epoch += 1

    for widget_key in ("cal_x0", "cal_y0", "cal_y1", "cal_x1"):
        st.session_state.pop(widget_key, None)


def add_dataset() -> None:
    datasets = st.session_state.data_points
    ensure_dataset_ids()
    next_id = st.session_state.get("next_dataset_id", 0)
    while any(dataset["id"] == next_id for dataset in datasets):
        next_id += 1

    index = len(datasets)
    datasets.append(make_dataset(f"Dataset {index + 1}", index, next_id))
    st.session_state.next_dataset_id = next_id + 1
    st.session_state.active_dataset = next_id


def delete_active_dataset() -> None:
    datasets = st.session_state.data_points
    if not datasets:
        return

    active_id = st.session_state.get("active_dataset")
    dataset_ids = [dataset["id"] for dataset in datasets]
    if active_id not in dataset_ids:
        active_id = dataset_ids[0]

    deleted_index = dataset_ids.index(active_id)
    datasets.pop(deleted_index)

    if not datasets:
        replacement = make_dataset("Dataset 1", 0)
        datasets.append(replacement)
        st.session_state.next_dataset_id = 1
        st.session_state.active_dataset = replacement["id"]
    else:
        new_index = min(deleted_index, len(datasets) - 1)
        st.session_state.active_dataset = datasets[new_index]["id"]

    st.session_state.last_processed_click = None
    st.session_state.click_epoch += 1


# ── Coordinate handling ──────────────────────────────────────────────────────
def get_display_size(original_width: int, original_height: int) -> tuple[int, int]:
    """Scale to fit within 800 × 700 pixels without changing aspect ratio."""
    scale = min(800 / original_width, 700 / original_height, 1.0)
    return (
        max(1, round(original_width * scale)),
        max(1, round(original_height * scale)),
    )


def convert_click_to_original(
    click: dict,
    original_width: int,
    original_height: int,
) -> tuple[int, int] | None:
    """Convert component display pixels to original-image pixel coordinates."""
    if not isinstance(click, dict):
        return None

    try:
        displayed_x = float(click["x"])
        displayed_y = float(click["y"])
        displayed_width = float(click["width"])
        displayed_height = float(click["height"])
    except (KeyError, TypeError, ValueError):
        return None

    if displayed_width <= 0 or displayed_height <= 0:
        return None

    original_x = round(displayed_x * original_width / displayed_width)
    original_y = round(displayed_y * original_height / displayed_height)
    return (int(original_x), int(original_y))


def record_click(original_click: tuple[int, int] | None) -> bool:
    """Append an actual click to the active dataset, with duplicate protection."""
    if original_click is None:
        return False

    if st.session_state.last_processed_click == original_click:
        return False

    dataset = active_dataset()
    dataset["points"].append(original_click)
    st.session_state.previous_data_click = original_click
    st.session_state.last_processed_click = original_click
    return True


# ── Dataset drawing ───────────────────────────────────────────────────────────
def draw_datasets(
    base_image: Image.Image,
    datasets: list[dict],
) -> Image.Image:
    """Draw each dataset's original-pixel points on a copy of the image."""
    marked = base_image.copy()
    draw = ImageDraw.Draw(marked)
    radius = max(3, round(min(marked.size) * 0.005))

    for dataset in datasets:
        color = dataset["color"]
        for x, y in dataset["points"]:
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=color,
                outline=(255, 255, 255),
                width=max(1, round(radius * 0.25)),
            )

    return marked


# ── Axis calibration ────────────────────────────────────────────────────────
def parse_calibration_number(text: str) -> float:
    """Parse a finite calibration number, or raise for invalid input."""
    try:
        value = float(text)
    except (TypeError, ValueError) as exc:
        raise ValueError("Enter a valid number.") from exc
    if not np.isfinite(value):
        raise ValueError("Enter a finite number.")
    return value


def transform_pixel_to_graph(
    pixel: tuple[int, int],
    origin: tuple[int, int],
    x_point: tuple[int, int],
    y_point: tuple[int, int],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    x_mode: str,
    y_mode: str,
) -> tuple[float, float] | None:
    """Pure transform: solve pixel position as fractions along u = X-O and v = Y-O."""
    o = np.array(origin, dtype=float)
    u = np.array(x_point, dtype=float) - o
    v = np.array(y_point, dtype=float) - o
    matrix = np.column_stack((u, v))

    if np.linalg.matrix_rank(matrix) < 2:
        return None

    try:
        fractions = np.linalg.solve(matrix, np.array(pixel, dtype=float) - o)
    except np.linalg.LinAlgError:
        return None

    a, b = fractions

    if x_mode == "Log":
        if x0 <= 0 or x1 <= 0:
            return None
        graph_x = 10 ** (np.log10(x0) + a * (np.log10(x1) - np.log10(x0)))
    else:
        graph_x = x0 + a * (x1 - x0)

    if y_mode == "Log":
        if y0 <= 0 or y1 <= 0:
            return None
        graph_y = 10 ** (np.log10(y0) + b * (np.log10(y1) - np.log10(y0)))
    else:
        graph_y = y0 + b * (y1 - y0)

    return (float(graph_x), float(graph_y))


def validate_calibration_values(
    x_mode: str,
    y_mode: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> str | None:
    if x_mode == "Log" and (x0 <= 0 or x1 <= 0):
        return "For a log x-axis, both calibration x values must be positive."
    if y_mode == "Log" and (y0 <= 0 or y1 <= 0):
        return "For a log y-axis, both calibration y values must be positive."
    return None


def calibration_is_valid(points: list[tuple[int, int]]) -> str | None:
    if len(points) != 3:
        return None
    o, x_point, y_point = points
    if o == x_point or o == y_point or x_point == y_point:
        return "Two calibration points are identical. Please redo calibration."

    u = np.array(x_point, dtype=float) - np.array(o, dtype=float)
    v = np.array(y_point, dtype=float) - np.array(o, dtype=float)
    matrix = np.column_stack((u, v))
    if np.linalg.matrix_rank(matrix) < 2:
        return "The calibration points are collinear or degenerate. Please redo calibration."
    return None


def draw_calibration_markers(
    base_image: Image.Image,
    points: list[tuple[int, int]],
) -> Image.Image:
    """Draw markers on a copy; never modify the base image."""
    marked = base_image.copy()
    draw = ImageDraw.Draw(marked)
    labels = ("Origin", "X", "Y")
    colors = ((220, 50, 50), (30, 120, 220), (40, 170, 80))

    width, height = marked.size
    radius = max(5, round(min(width, height) * 0.008))

    for (x, y), label, color in zip(points, labels, colors):
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        label_x = min(max(x + radius + 3, 0), max(width - 55, 0))
        label_y = min(max(y - radius - 4, 0), max(height - 18, 0))
        draw.text(
            (label_x, label_y),
            label,
            fill=(255, 255, 255),
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )

    return marked


def get_calibration_parameters() -> tuple[float, float, float, float] | str:
    values = st.session_state.calibration_values
    try:
        x0 = parse_calibration_number(values.get("x0", ""))
        y0 = parse_calibration_number(values.get("y0", ""))
        x1 = parse_calibration_number(values.get("x1", ""))
        y1 = parse_calibration_number(values.get("y1", ""))
    except ValueError as exc:
        return str(exc)

    error = validate_calibration_values(
        st.session_state.x_axis_mode,
        st.session_state.y_axis_mode,
        x0,
        y0,
        x1,
        y1,
    )
    if error:
        return error

    return (x0, y0, x1, y1)


# ── Application layout ───────────────────────────────────────────────────────
def main() -> None:
    st.session_state.setdefault("image_id", None)
    st.session_state.setdefault("click_epoch", 0)
    configure_page()

    st.title("Plot Digitizer")
    st.write("Upload a plot image to begin. The image will be displayed below.")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg", "gif", "tiff", "tif"],
        help="Supported formats: PNG, JPG, JPEG, GIF, TIFF, and TIF.",
    )

    if uploaded_file is None:
        st.info("Select an image file to display it here.")
        return

    try:
        image = load_first_frame(uploaded_file)
    except (UnidentifiedImageError, OSError, ValueError):
        st.error("We couldn't read that image. Please try a different supported image file.")
        return

    initialize_click_state()
    image_id = get_image_id(uploaded_file)
    reset_for_new_image(image_id)

    st.subheader("Axis names")
    name_col1, name_col2 = st.columns(2)
    with name_col1:
        x_axis_name = st.text_input(
            "X-axis name",
            value=st.session_state.x_axis_name,
            key="x_axis_name_control",
        )
    with name_col2:
        y_axis_name = st.text_input(
            "Y-axis name",
            value=st.session_state.y_axis_name,
            key="y_axis_name_control",
        )
    st.session_state.x_axis_name = x_axis_name
    st.session_state.y_axis_name = y_axis_name

    st.subheader("Datasets")
    dataset_col1, dataset_col2 = st.columns([3, 1])

    datasets = st.session_state.data_points
    ensure_dataset_ids()
    dataset_by_id = {dataset["id"]: dataset for dataset in datasets}
    dataset_ids = [dataset["id"] for dataset in datasets]
    if st.session_state.get("active_dataset") not in dataset_ids:
        st.session_state.active_dataset = dataset_ids[0]

    st.radio(
        "Active dataset",
        dataset_ids,
        key="active_dataset",
        format_func=lambda dataset_id: dataset_by_id[dataset_id]["name"],
        horizontal=True,
    )

    active = active_dataset()

    with dataset_col1:
        st.button("Add dataset", on_click=add_dataset)
    with dataset_col2:
        st.button("Delete active dataset", on_click=delete_active_dataset, help="Deletes the selected dataset immediately")

    active["name"] = st.text_input(
        "Dataset name",
        value=active["name"],
        key=f"dataset_name_{st.session_state.image_id}_{active['id']}",
    )

    st.subheader("Axis calibration")
    st.caption("Calibration must be completed before graph-coordinate clicks.")

    point_count = len(st.session_state.calibration_points)
    st.session_state.calibration_step = point_count

    instructions = (
        "Step 1 of 3: click the origin",
        "Step 2 of 3: click a point on the x-axis",
        "Step 3 of 3: click a point on the y-axis",
    )

    if point_count < 3:
        st.info(instructions[point_count])
    else:
        degenerate_error = calibration_is_valid(st.session_state.calibration_points)
        if degenerate_error:
            st.error(degenerate_error)
        else:
            st.success("Calibration points placed. Enter the graph values below.")

    x_axis_mode = st.radio(
        "X-axis scale",
        ["Linear", "Log"],
        horizontal=True,
        key="x_axis_mode_control",
    )
    y_axis_mode = st.radio(
        "Y-axis scale",
        ["Linear", "Log"],
        horizontal=True,
        key="y_axis_mode_control",
    )
    st.session_state.x_axis_mode = x_axis_mode
    st.session_state.y_axis_mode = y_axis_mode

    values = st.session_state.calibration_values
    if point_count >= 1:
        col1, col2 = st.columns(2)
        with col1:
            x0_text = st.text_input("Origin x value", value=values.get("x0", ""), key="cal_x0")
        with col2:
            y0_text = st.text_input("Origin y value", value=values.get("y0", ""), key="cal_y0")
        values["x0"] = x0_text
        values["y0"] = y0_text

    if point_count >= 2:
        x1_text = st.text_input("X-axis point x value", value=values.get("x1", ""), key="cal_x1")
        values["x1"] = x1_text

    if point_count >= 3:
        y1_text = st.text_input("Y-axis point y value", value=values.get("y1", ""), key="cal_y1")
        values["y1"] = y1_text

    st.button("Redo calibration", on_click=redo_calibration)

    st.subheader("Plot preview")

    original_width, original_height = image.size
    displayed_width, displayed_height = get_display_size(original_width, original_height)

    points = st.session_state.calibration_points
    marked_image = draw_datasets(image, st.session_state.data_points)
    if points:
        marked_image = draw_calibration_markers(marked_image, points)

    click = streamlit_image_coordinates(
        marked_image,
        width=displayed_width,
        height=displayed_height,
        key=f"img_click_{image_id}_{st.session_state.click_epoch}",
        cursor="crosshair",
    )

    original_click = convert_click_to_original(click, original_width, original_height)
    calibration_error = calibration_is_valid(points)

    if len(points) < 3 and original_click is not None:
        if st.session_state.last_processed_click == original_click:
            pass
        elif st.session_state.previous_calibration_click != original_click:
            points.append(original_click)
            st.session_state.previous_calibration_click = original_click
            st.session_state.last_processed_click = original_click
            st.session_state.calibration_step = len(points)
            st.rerun()
    elif len(points) == 3:
        if calibration_error:
            st.error(calibration_error)
        elif original_click is not None:
            parameters = get_calibration_parameters()
            if isinstance(parameters, str):
                st.error(parameters)
                st.session_state.cached_transform = None
            elif st.session_state.last_processed_click != original_click:
                st.session_state.cached_transform = {
                    "points": tuple(points),
                    "parameters": parameters,
                    "x_mode": st.session_state.x_axis_mode,
                    "y_mode": st.session_state.y_axis_mode,
                }

                if record_click(original_click):
                    st.rerun()

    active = active_dataset()
    st.write(f"Active dataset: {active['name']}")
    st.write(f"Active dataset point count: {len(active['points'])}")

    if active["points"]:
        most_recent_x, most_recent_y = active["points"][-1]
        parameters = get_calibration_parameters() if len(points) == 3 else None

        if calibration_error:
            st.warning("Graph coordinates are unavailable until calibration is fixed.")
        elif isinstance(parameters, tuple):
            graph_click = transform_pixel_to_graph(
                (most_recent_x, most_recent_y),
                points[0],
                points[1],
                points[2],
                *parameters,
                st.session_state.x_axis_mode,
                st.session_state.y_axis_mode,
            )
            if graph_click is None:
                st.warning("Could not convert the most recent pixel click to graph coordinates.")
            else:
                graph_x, graph_y = graph_click
                st.write(
                    f"Most recent graph coordinates: ({graph_x:.6g}, {graph_y:.6g}) "
                    f"{st.session_state.x_axis_name}, {st.session_state.y_axis_name}"
                )
        else:
            st.write("Most recent graph coordinates: calibration values are incomplete")
    else:
        st.write("Most recent graph coordinates: none")

    st.button("Undo last point", on_click=undo_last_point)

    # ── Stage 5: CSV download ───────────────────────────────────────────────
    st.subheader("Download")

    datasets_exist = any(dataset.get("points") for dataset in st.session_state.data_points)
    points = st.session_state.calibration_points
    calibration_error = calibration_is_valid(points)
    parameters = get_calibration_parameters() if len(points) == 3 else None

    if len(points) != 3:
        download_reason = "Calibration is incomplete; complete all three calibration points and enter their graph values."
    elif calibration_error:
        download_reason = calibration_error
    elif not isinstance(parameters, tuple):
        download_reason = "Calibration values are incomplete or invalid."
    elif not datasets_exist:
        download_reason = "There are no digitized points to download."
    else:
        download_reason = None

    if download_reason:
        st.download_button(
            "Download CSV",
            data=b"",
            file_name="digitized_data.csv",
            mime="text/csv",
            disabled=True,
        )
        st.caption(download_reason)
    else:
        def current_transform(pixel: tuple[int, int]):
            return transform_pixel_to_graph(
                pixel,
                points[0],
                points[1],
                points[2],
                *parameters,
                st.session_state.x_axis_mode,
                st.session_state.y_axis_mode,
            )

        csv_text = build_digitized_csv(
            st.session_state.data_points,
            (st.session_state.x_axis_name, st.session_state.y_axis_name),
            current_transform,
        )
        st.download_button(
            "Download CSV",
            data=csv_text.encode("utf-8"),
            file_name="digitized_data.csv",
            mime="text/csv",
        )


def format_graph_number(value: float) -> str:
    """Format graph coordinates with up to six significant digits."""
    result = format(float(value), ".6g")
    if "e" not in result.lower():
        return result

    decimal_value = Decimal(result)
    if -6 <= decimal_value.adjusted() <= 6:
        fixed = format(decimal_value, "f")
        if "." in fixed:
            fixed = fixed.rstrip("0").rstrip(".")
        return fixed
    return result


def build_digitized_csv(
    datasets: list[dict],
    labels: tuple[str, str] | dict,
    transform,
) -> str:
    """Build CSV text from datasets containing original-image pixel points."""
    if isinstance(labels, dict):
        x_label = labels.get("x", "")
        y_label = labels.get("y", "")
    else:
        x_label, y_label = labels

    x_label = str(x_label).strip() or "x"
    y_label = str(y_label).strip() or "y"

    name_row = []
    label_row = []
    graph_columns = []

    for dataset in datasets:
        name_row.extend([dataset.get("name", ""), ""])
        label_row.extend([x_label, y_label])

        graph_column = []
        for pixel in dataset.get("points", []):
            graph_point = transform(pixel)
            if graph_point is None:
                graph_column.append(("", ""))
            else:
                graph_x, graph_y = graph_point
                graph_column.append(
                    (format_graph_number(graph_x), format_graph_number(graph_y))
                )
        graph_columns.append(graph_column)

    row_count = max((len(column) for column in graph_columns), default=0)
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(name_row)
    writer.writerow(label_row)

    for row_index in range(row_count):
        row = []
        for graph_column in graph_columns:
            if row_index < len(graph_column):
                row.extend(graph_column[row_index])
            else:
                row.extend(["", ""])
        writer.writerow(row)

    return output.getvalue()


# If needed, add test-facing aliases here without affecting the app.


if __name__ == "__main__":
    main()
