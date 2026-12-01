import hashlib

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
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


def get_image_id(uploaded_file) -> str:
    """Create a stable identifier for the currently uploaded image."""
    contents = uploaded_file.getvalue()
    return hashlib.sha256(contents).hexdigest()


def reset_for_new_image(image_id: str) -> None:
    if st.session_state.image_id != image_id:
        previous_image_id = st.session_state.image_id
        st.session_state.clicks = []
        st.session_state.previous_click = None
        st.session_state.ignore_next_click = previous_image_id is not None
        st.session_state.image_id = image_id


def clear_clicks() -> None:
    st.session_state.clicks = []
    st.session_state.previous_click = None
    st.session_state.ignore_next_click = True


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
        return

    if st.session_state.previous_click != original_click:
        st.session_state.clicks.append(original_click)
        st.session_state.previous_click = original_click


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

    st.subheader("Plot preview")

    original_width, original_height = image.size
    displayed_width, displayed_height = get_display_size(
        original_width,
        original_height,
    )

    click = streamlit_image_coordinates(
        image,
        width=displayed_width,
        height=displayed_height,
        key="plot-coordinate-picker",
        cursor="crosshair",
    )

    original_click = convert_click_to_original(
        click,
        original_width,
        original_height,
    )
    record_click(original_click)

    if st.session_state.clicks:
        most_recent_x, most_recent_y = st.session_state.clicks[-1]
        st.write(f"Most recent click: ({most_recent_x}, {most_recent_y}) pixels")
    else:
        st.write("Most recent click: none")

    st.write(f"Total clicks: {len(st.session_state.clicks)}")

    if st.button("Clear clicks", on_click=clear_clicks):
        pass

    st.caption(f"First frame · {original_width} × {original_height} pixels")


if __name__ == "__main__":
    main()
