import os
from PIL import Image, ImageDraw


# ===================== Only modify this part if needed =====================
save_dir = "./Method_Comparison/"      # Root directory for all images

# Format: [filename_without_ext, x1, y1, x2, y2, scale, zoom_corner]
roi_list = [
    ["01102N", 5, 317, 131, 362, 3, "right_bottom"],     # MSRS
    ["020", 243, 149, 275, 180, 5, "right_bottom"],      # TNO
    ["25015", 156, 107, 192, 130, 3, "right_bottom"],    # PET-MRI
    ["25095", 79, 125, 110, 164, 3, "right_top"],        # PET-MRI
    ["230019", 826, 670, 1000, 790, 3, "right_top"],     # LLVIP
]
# ==========================================================================

IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".bmp", ".tiff"]
VALID_CORNERS = {"right_bottom", "right_top", "left_bottom", "left_top"}


def find_image_path(root_dir, filename):
    for ext in IMAGE_EXTENSIONS:
        image_path = os.path.join(root_dir, filename + ext)
        if os.path.exists(image_path):
            return image_path
    return None


def is_valid_roi(x1, y1, x2, y2, width, height):
    return 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height


def get_paste_position(corner, image_width, image_height, zoom_width, zoom_height):
    if corner not in VALID_CORNERS:
        print(f" Invalid zoom_corner '{corner}', use left_top instead.")
        corner = "left_top"

    if corner == "right_bottom":
        return image_width - zoom_width, image_height - zoom_height
    if corner == "right_top":
        return image_width - zoom_width, 0
    if corner == "left_bottom":
        return 0, image_height - zoom_height
    return 0, 0


def add_zoom_roi(image, roi, scale, zoom_corner):
    x1, y1, x2, y2 = roi
    crop = image.crop((x1, y1, x2, y2))
    zoom = crop.resize(((x2 - x1) * scale, (y2 - y1) * scale), Image.BICUBIC)
    zoom_width, zoom_height = zoom.size

    ImageDraw.Draw(zoom).rectangle(
        [0, 0, zoom_width - 1, zoom_height - 1],
        outline="yellow",
        width=3,
    )

    paste_x, paste_y = get_paste_position(
        zoom_corner,
        image.width,
        image.height,
        zoom_width,
        zoom_height,
    )

    image.paste(zoom, (paste_x, paste_y))
    ImageDraw.Draw(image).rectangle([x1, y1, x2, y2], outline="yellow", width=3)
    return image


def process_image(root_dir, roi_config):
    if len(roi_config) != 7:
        print(f" Skip invalid roi config: {roi_config}")
        return False

    filename, x1, y1, x2, y2, scale, zoom_corner = roi_config
    image_path = find_image_path(root_dir, filename)
    if image_path is None:
        print(f" Skip {filename}: image not found in {root_dir}")
        return False

    if not isinstance(scale, int) or scale <= 0:
        print(f" Skip {filename}: invalid scale {scale}")
        return False

    image = Image.open(image_path).convert("RGB")
    if not is_valid_roi(x1, y1, x2, y2, image.width, image.height):
        print(
            f" Skip {filename}: invalid ROI ({x1}, {y1}, {x2}, {y2}) "
            f"for image size ({image.width}, {image.height})"
        )
        return False

    result = add_zoom_roi(image, (x1, y1, x2, y2), scale, zoom_corner)
    save_path = os.path.join(root_dir, f"{filename}_zoom.png")
    result.save(save_path, dpi=(300, 300))
    print("Saved to:", save_path)
    return True


def main():
    os.makedirs(save_dir, exist_ok=True)

    success_count = 0
    for roi_config in roi_list:
        if process_image(save_dir, roi_config):
            success_count += 1

    if success_count == 0:
        print("No valid images!")


if __name__ == "__main__":
    main()
