import io
import cv2
import numpy as np
from PIL import Image, ImageOps

# OpenCV preprocessing thresholds
MAX_IMG_SIDE = 1280
MAX_IMAGE_PIXELS = 40_000_000  # 40 MP guard against decompression bombs
MIN_CONTOUR_AREA_RATIO = 0.20
MAX_SKEW_DEG = 25.0
MIN_SKEW_DEG = 0.8
GLARE_PIXEL_THRESH = 248


def decode_image_bytes(raw_bytes: bytes, max_pixels: int = MAX_IMAGE_PIXELS) -> np.ndarray:
    """
    Decode raw image bytes to BGR ndarray while honoring EXIF orientation
    (for mobile camera photos) and rejecting decompression bombs.
    """
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            if pil_img.width <= 0 or pil_img.height <= 0:
                raise ValueError("Image has invalid dimensions.")
            if pil_img.width * pil_img.height > max_pixels:
                raise ValueError(
                    f"Image resolution ({pil_img.width}x{pil_img.height}) exceeds {max_pixels:,} pixel limit."
                )
            pil_img = ImageOps.exif_transpose(pil_img)
            rgb = pil_img.convert("RGB")
            return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Could not decode image bytes.") from exc


def resize_max_side(img, max_side=MAX_IMG_SIDE):
    """Resize oversized phone photos so the longest side is at most max_side."""
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img

    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def compute_blur_score(img):
    """Laplacian variance: lower score means stronger blur."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_glare_ratio(img):
    """Ratio of near-white overexposed pixels caused by flash/glare."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float((gray >= GLARE_PIXEL_THRESH).mean())


def order_quad_points(pts):
    """Order 4 corner points as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)

    point_sum = pts.sum(axis=1)
    point_diff = np.diff(pts, axis=1).reshape(-1)

    ordered[0] = pts[np.argmin(point_sum)]   # top-left
    ordered[2] = pts[np.argmax(point_sum)]   # bottom-right
    ordered[1] = pts[np.argmin(point_diff)]  # top-right
    ordered[3] = pts[np.argmax(point_diff)]  # bottom-left
    return ordered


def perspective_correct(img):
    """Find the largest 4-corner receipt contour and warp it flat."""
    h, w = img.shape[:2]
    img_area = float(h * w)

    # 1. Edge detection + morphological closing to connect paper borders
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 140)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    # 2. Look for a 4-point contour covering a reasonable fraction of the image
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    quad = None
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_CONTOUR_AREA_RATIO * img_area or area > 0.94 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            quad = order_quad_points(approx)
            break

    if quad is None:
        return img, False

    # 3. Compute target rectangle width/height and warp
    tl, tr, br, bl = quad
    max_w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    max_h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if max_w < 64 or max_h < 64:
        return img, False

    dst = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(
        img, matrix, (max_w, max_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped, True


def estimate_skew_angle(img):
    """Estimate receipt tilt angle in degrees using Hough lines (fallback: minAreaRect)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 50, 150)

    min_line_len = max(30, int(gray.shape[1] * 0.15))
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180.0,
        threshold=50,
        minLineLength=min_line_len,
        maxLineGap=15,
    )

    angles = []
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            dx = int(x2) - int(x1)
            dy = int(y2) - int(y1)
            if abs(dx) < 10:
                continue
            # Canonicalize left-to-right so right-to-left segments are not dropped near ±180 deg
            if dx < 0:
                dx, dy = -dx, -dy
            angle = np.degrees(np.arctan2(dy, dx))
            if -MAX_SKEW_DEG <= angle <= MAX_SKEW_DEG:
                angles.append(angle)

    if len(angles) >= 3:
        return float(np.median(angles))

    # Fallback: estimate angle from dark text pixel cluster
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 50:
        return 0.0

    # np.where returns (y, x); reverse to (x, y) for OpenCV
    angle = cv2.minAreaRect(coords[:, ::-1].astype(np.float32))[-1]
    if angle < -45:
        angle = 90 + angle
    elif angle > 45:
        angle = angle - 90

    if abs(angle) > MAX_SKEW_DEG:
        return 0.0
    return float(angle)


def deskew_image(img):
    """Rotate image to fix small tilt angles without clipping text at the corners."""
    angle = estimate_skew_angle(img)
    if abs(angle) < MIN_SKEW_DEG:
        return img, angle

    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)

    # Expand canvas size so rotated corners stay inside the frame
    cos_a = abs(rot_mat[0, 0])
    sin_a = abs(rot_mat[0, 1])
    new_w = int(h * sin_a + w * cos_a)
    new_h = int(h * cos_a + w * sin_a)
    rot_mat[0, 2] += (new_w / 2.0) - center[0]
    rot_mat[1, 2] += (new_h / 2.0) - center[1]

    rotated = cv2.warpAffine(
        img, rot_mat, (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, angle


def enhance_contrast_clahe(img, clip_limit=2.0, tile_size=(8, 8)):
    """Balance uneven lighting and glare using CLAHE on the LAB lightness channel."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    if img.ndim == 2:
        return clahe.apply(img)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge([l_eq, a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def preprocess_image(img, use_perspective=True, use_deskew=True, use_clahe=True):
    """
    Full OpenCV preprocessing flow:
      1. Resize oversized phone photo
      2. Measure blur & glare quality
      3. Perspective correction (optional)
      4. Deskew tilt angle (optional)
      5. CLAHE contrast normalization (optional)
    """
    if img is None or img.size == 0:
        raise ValueError("Input image is empty")

    # 1. Resize & measure raw quality
    out = resize_max_side(img.copy())
    blur_score = compute_blur_score(out)
    glare_ratio = compute_glare_ratio(out)

    # 2. Perspective correction
    perspective_ok = False
    if use_perspective:
        out, perspective_ok = perspective_correct(out)

    # 3. Deskew
    skew_angle = 0.0
    if use_deskew:
        out, skew_angle = deskew_image(out)

    # 4. Contrast & glare normalization
    if use_clahe:
        out = enhance_contrast_clahe(out)

    quality_info = {
        'blur_score': round(blur_score, 2),
        'glare_ratio': round(glare_ratio, 4),
        'skew_angle_deg': round(skew_angle, 2),
        'perspective_corrected': perspective_ok,
    }
    return out, quality_info
