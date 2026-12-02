import hashlib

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
def initialize_click_state() -> None:
    if "clicks" not in st.session_state:
        st.session_state.clicks = []
    if "previous_click" not in st.session_state:
        st.session_state.previous_click = None
    if "image_id" not in st.session_state:
        st.session_state.image_id = None
    if "ignore_next_click" not in st.session_state:
        st.session_state.ignore_next_click = False
    if "calibration_points" not in st.session_state:
        st.session_state.calibration_points = []
    if "calibration_values" not in st.session_state:
        st.session_state.calibration_values = {}
    if "previous_calibration_click" not in st.session_state:
        st.session_state.previous_calibration_click = None
    if "x_axis_mode" not in st.session_state:
        st.session_state.x_axis_mode = "Linear"
    if "y_axis_mode" not in st.session_state:
        st.session_state.y_axis_mode = "Linear"
    if "image_shape" not in st.session_state:
        st.session_state.image_shape = None
    if "calibration_step" not in st.session_state:
        st.session_state.calibration_step = 0
    if "cached_transform" not in st.session_state:
        st.session_state.cached_transform = None
    if "calibration_component_nonce" not in st.session_state:
        st.session_state.calibration_component_nonce = 0
    if "last_processed_click" not in st.session_state:
        st.session_state.last_processed_click = None


def get_image_id(uploaded_file) -> str:
    """Create a stable identifier for the currently uploaded image."""
    contents = uploaded_file.getvalue()
    return hashlib.sha256(contents).hexdigest()


def reset_for_new_image(image_id: str) -> None:
    """Central reset for all state belonging to the currently uploaded image."""
    if st.session_state.image_id == image_id:
        return

    previous_image_id = st.session_state.image_id
    st.session_state.image_id = image_id
    st.session_state.clicks = []
    st.session_state.previous_click = None
    st.session_state.last_processed_click = None
    st.session_state.ignore_next_click = False
    st.session_state.calibration_component_nonce += 1

    st.session_state.calibration_points = []
    st.session_state.calibration_values = {}
    st.session_state.previous_calibration_click = None
    st.session_state.calibration_step = 0
    st.session_state.cached_transform = None
    st.session_state.image_shape = None

    st.session_state.x_axis_mode = "Linear"
    st.session_state.y_axis_mode = "Linear"

    for widget_key in (
        "x_axis_mode_control",
        "y_axis_mode_control",
        "cal_x0",
        "cal_y0",
        "cal_x1",
        "cal_y1",
    ):
        st.session_state.pop(widget_key, None)


def clear_clicks() -> None:
    st.session_state.clicks = []
    st.session_state.previous_click = None
    st.session_state.last_processed_click = None
    st.session_state.ignore_next_click = False


def redo_calibration() -> None:
    st.session_state.calibration_points = []
    st.session_state.calibration_values = {}
    st.session_state.previous_calibration_click = None
    st.session_state.previous_click = None
    st.session_state.last_processed_click = None
    st.session_state.calibration_step = 0
    st.session_state.cached_transform = None
    st.session_state.calibration_component_nonce += 1

    for widget_key in ("cal_x0", "cal_y0", "cal_x1", "cal_y1"):
        st.session_state.pop(widget_key, None)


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


def record_click(original_click: tuple[int, int] | None) -> None:
    """Record only a newly different original-image click."""
    if original_click is None:
        return

    if st.session_state.ignore_next_click:
        st.session_state.ignore_next_click = False
        st.session_state.previous_click = original_click
        st.session_state.last_processed_click = original_click
        return

    if st.session_state.last_processed_click != original_click:
        st.session_state.clicks.append(original_click)
        st.session_state.previous_click = original_click
        st.session_state.last_processed_click = original_click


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
    """Draw calibration markers on a copy; never modify the base image."""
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
        draw.text((label_x, label_y), label, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))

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
        st.error(
            "We couldn't read that image. Please try a different PNG, JPG, JPEG, GIF, or TIFF file."
        )
        return

    initialize_click_state()
    image_id = get_image_id(uploaded_file)
    reset_for_new_image(image_id)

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
    displayed_width, displayed_height = get_display_size(
        original_width,
        original_height,
    )

    points = st.session_state.calibration_points
    marked_image = draw_calibration_markers(image, points) if points else image

    click = streamlit_image_coordinates(
        marked_image,
        width=displayed_width,
        height=displayed_height,
        key=f"img_click_{image_id}_{st.session_state.calibration_component_nonce}",
        cursor="crosshair",
    )

    original_click = convert_click_to_original(
        click,
        original_width,
        original_height,
    )

    calibration_error = calibration_is_valid(points)

    if len(points) < 3 and original_click is not None:
        if st.session_state.previous_calibration_click != original_click:
            points.append(original_click)
            st.session_state.previous_calibration_click = original_click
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
            else:
                st.session_state.cached_transform = {
                    "points": tuple(points),
                    "parameters": parameters,
                    "x_mode": st.session_state.x_axis_mode,
                    "y_mode": st.session_state.y_axis_mode,
                }
                record_click(original_click)

    if st.session_state.clicks:
        most_recent_x, most_recent_y = st.session_state.clicks[-1]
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
                st.write(f"Most recent click: ({graph_x:.6g}, {graph_y:.6g}) graph units")
        else:
            st.write("Most recent click: calibration values are incomplete")
    else:
        st.write("Most recent click: none")

    st.write(f"Total clicks: {len(st.session_state.clicks)}")

    if st.button("Clear clicks", on_click=clear_clicks):
        pass

    st.caption(f"First frame · {original_width} × {original_height} pixels")


if __name__ == "__main__":
    main()
