# ar_krok_1: wykrywanie kwadratow wraz z hierarchia zagniezdzen
# ar_krok_2: prostowanie perspektywy wykrytych kwadratow
# ar_krok_3: 2D -> 3D (kalibracja z pliku lub przyblizona + solvePnP + projectPoints) - szescian i osie XYZ
# ar_krok_4: rozpoznawanie orientacji (czarna kropka w rogu z progiem kontrastu) + Optical Flow na czesciowe zasloniecie

from pathlib import Path
import sys

import cv2 as cv
import numpy as np

from vision_utils import readImage, showImageResult


def preprocessForContours(
    image: np.ndarray,
    blur_kernel_size: int = 5,
    threshold_block_size: int = 11,
    threshold_constant: int = 4,
) -> np.ndarray:
    gray_image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    valid_blur_size = max(3, blur_kernel_size | 1)
    blurred_image = cv.GaussianBlur(gray_image, (valid_blur_size, valid_blur_size), 0)
    valid_block_size = max(3, threshold_block_size | 1)

    binary_image = cv.adaptiveThreshold(
        blurred_image,
        255,
        cv.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv.THRESH_BINARY_INV,
        valid_block_size,
        threshold_constant,
    )
    return binary_image


def computeMaxAbsCosine(quad_points: np.ndarray) -> float:
    points = quad_points.reshape(4, 2).astype(np.float32)
    max_abs_cos = 0.0

    for corner_index in range(4):
        prev_point = points[(corner_index - 1) % 4]
        curr_point = points[corner_index]
        next_point = points[(corner_index + 1) % 4]

        vector_1 = prev_point - curr_point
        vector_2 = next_point - curr_point

        norm_1 = float(np.linalg.norm(vector_1))
        norm_2 = float(np.linalg.norm(vector_2))
        if norm_1 < 1e-6 or norm_2 < 1e-6:
            return 1.0

        cos_angle = float(np.dot(vector_1, vector_2) / (norm_1 * norm_2))
        max_abs_cos = max(max_abs_cos, abs(cos_angle))

    return max_abs_cos


def isValidSquareCandidate(
    contour: np.ndarray,
    frame_area: float,
    min_area: float = 400.0,
    max_area_ratio: float = 0.85,
    approx_epsilon_ratio: float = 0.03,
    min_side_length: float = 15.0,
    min_side_ratio: float = 0.45,
    max_abs_cosine: float = 0.70,
) -> tuple[bool, np.ndarray | None, float]:
    area = float(cv.contourArea(contour))
    if area < min_area or area > frame_area * max_area_ratio:
        return False, None, area

    perimeter = float(cv.arcLength(contour, True))
    if perimeter < 1e-6:
        return False, None, area

    approximated_polygon = cv.approxPolyDP(contour, approx_epsilon_ratio * perimeter, True)
    if len(approximated_polygon) != 4:
        return False, None, area

    if not cv.isContourConvex(approximated_polygon):
        return False, None, area

    corners = approximated_polygon.reshape(4, 2).astype(np.float32)
    side_lengths = [
        float(np.linalg.norm(corners[(index + 1) % 4] - corners[index]))
        for index in range(4)
    ]

    shortest_side = min(side_lengths)
    longest_side = max(side_lengths)

    if shortest_side < min_side_length or (shortest_side / longest_side) < min_side_ratio:
        return False, None, area

    if computeMaxAbsCosine(approximated_polygon) > max_abs_cosine:
        return False, None, area

    return True, approximated_polygon, area


def findNearestKeptAncestor(
    contour_index: int,
    hierarchy_array: np.ndarray,
    contour_to_square_index: dict[int, int],
) -> int | None:
    parent_contour_index = int(hierarchy_array[contour_index][3])

    while parent_contour_index != -1:
        if parent_contour_index in contour_to_square_index:
            return contour_to_square_index[parent_contour_index]
        parent_contour_index = int(hierarchy_array[parent_contour_index][3])

    return None


def detectSquareCandidatesStep1(
    image: np.ndarray,
    min_area: float = 400.0,
    approx_epsilon_ratio: float = 0.03,
) -> list[dict]:
    frame_height, frame_width = image.shape[:2]
    frame_area = float(frame_height * frame_width)

    binary_image = preprocessForContours(image)
    contours, hierarchy = cv.findContours(binary_image, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)

    if hierarchy is None or len(contours) == 0:
        return []

    hierarchy_array = hierarchy[0]
    raw_candidates: list[dict] = []

    for contour_index, contour in enumerate(contours):
        is_valid, approx_quad, area = isValidSquareCandidate(
            contour,
            frame_area=frame_area,
            min_area=min_area,
            approx_epsilon_ratio=approx_epsilon_ratio,
        )
        if not is_valid or approx_quad is None:
            continue

        points = approx_quad.reshape(4, 2).astype(np.float32)
        center_x = float(np.mean(points[:, 0]))
        center_y = float(np.mean(points[:, 1]))
        diagonal = float(np.linalg.norm(points[2] - points[0]))

        raw_candidates.append(
            {
                "contour_index": contour_index,
                "corners": approx_quad,
                "area": area,
                "center": (center_x, center_y),
                "diagonal": diagonal,
            }
        )

    raw_candidates.sort(key=lambda item: item["area"], reverse=True)

    detected_squares: list[dict] = []
    contour_to_square_index: dict[int, int] = {}

    for candidate in raw_candidates:
        contour_index = candidate["contour_index"]
        ancestor_square_index = findNearestKeptAncestor(contour_index, hierarchy_array, contour_to_square_index)

        if ancestor_square_index is not None:
            ancestor_square = detected_squares[ancestor_square_index]
            area_ratio = candidate["area"] / max(1.0, ancestor_square["area"])
            center_distance = float(
                np.hypot(
                    candidate["center"][0] - ancestor_square["center"][0],
                    candidate["center"][1] - ancestor_square["center"][1],
                )
            )
            if area_ratio >= 0.72 and center_distance <= 0.06 * ancestor_square["diagonal"]:
                continue

            parent_square_id = ancestor_square["square_id"]
            nesting_depth = ancestor_square["nesting_depth"] + 1
        else:
            parent_square_id = None
            nesting_depth = 0

        square_id = len(detected_squares) + 1
        contour_to_square_index[contour_index] = len(detected_squares)

        detected_squares.append(
            {
                "square_id": square_id,
                "contour_index": contour_index,
                "corners": candidate["corners"],
                "area": candidate["area"],
                "center": candidate["center"],
                "diagonal": candidate["diagonal"],
                "parent_square_id": parent_square_id,
                "nesting_depth": nesting_depth,
            }
        )

    return detected_squares


def drawDetectedSquares(image: np.ndarray, detected_squares: list[dict]) -> np.ndarray:
    for square in detected_squares:
        corners = square["corners"]
        square_id = square["square_id"]
        parent_id = square["parent_square_id"]
        center_x = int(round(square["center"][0]))
        center_y = int(round(square["center"][1]))

        if parent_id is None:
            outline_color = (0, 255, 0)
            label_text = f"#{square_id}"
        else:
            outline_color = (255, 0, 255)
            label_text = f"#{square_id} [IN #{parent_id}]"
            marker_radius = max(6, int(round(square["diagonal"] * 0.12)))
            cv.circle(image, (center_x, center_y), marker_radius, (0, 165, 255), 2, cv.LINE_AA)
            cv.line(image, (center_x - marker_radius, center_y), (center_x + marker_radius, center_y), (0, 165, 255), 2)
            cv.line(image, (center_x, center_y - marker_radius), (center_x, center_y + marker_radius), (0, 165, 255), 2)

        cv.polylines(image, [corners], True, outline_color, 3, cv.LINE_AA)

        flat_points = corners.reshape(4, 2)
        text_x = max(10, int(np.min(flat_points[:, 0])))
        text_y = max(30, int(np.min(flat_points[:, 1])) - 8)

        cv.putText(image, label_text, (text_x, text_y), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(image, label_text, (text_x, text_y), cv.FONT_HERSHEY_SIMPLEX, 0.65, outline_color, 2, cv.LINE_AA)

    return image


def detectArSquaresStep1(source: str | Path | np.ndarray) -> np.ndarray | None:
    image = readImage(source)
    if image is None:
        return None
    detected_squares = detectSquareCandidatesStep1(image)
    drawDetectedSquares(image, detected_squares)
    return image


def orderQuadCorners(raw_corners: np.ndarray) -> np.ndarray:
    points = raw_corners.reshape(4, 2).astype(np.float32)
    centroid = np.mean(points, axis=0)
    angles = np.arctan2(points[:, 1] - centroid[1], points[:, 0] - centroid[0])
    clockwise_points = points[np.argsort(angles)]
    top_left_index = int(np.argmin(clockwise_points[:, 0] + clockwise_points[:, 1]))
    ordered_points = np.roll(clockwise_points, -top_left_index, axis=0)
    return ordered_points.astype(np.float32)


def warpSquareToTag(
    image: np.ndarray,
    raw_corners: np.ndarray,
    tag_size: int = 200,
    use_lanczos_and_fill: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    src_corners = orderQuadCorners(raw_corners)
    max_coord = float(tag_size - 1)
    dst_corners = np.array(
        [
            [0.0, 0.0],
            [max_coord, 0.0],
            [max_coord, max_coord],
            [0.0, max_coord],
        ],
        dtype=np.float32,
    )

    perspective_matrix = cv.getPerspectiveTransform(src_corners, dst_corners)
    warp_flags = (cv.INTER_LANCZOS4 | cv.WARP_FILL_OUTLIERS) if use_lanczos_and_fill else cv.INTER_LINEAR

    warped_tag = cv.warpPerspective(image, perspective_matrix, (tag_size, tag_size), flags=warp_flags)
    return warped_tag, src_corners, perspective_matrix


def warpAllDetectedTags(
    source: str | Path | np.ndarray,
    tag_size: int = 200,
    use_lanczos_and_fill: bool = True,
) -> tuple[np.ndarray | None, list[dict]]:
    image = readImage(source)
    if image is None:
        return None, []

    detected_squares = detectSquareCandidatesStep1(image)
    warped_results: list[dict] = []

    for square in detected_squares:
        warped_tag, ordered_corners, homography_matrix = warpSquareToTag(
            image,
            square["corners"],
            tag_size=tag_size,
            use_lanczos_and_fill=use_lanczos_and_fill,
        )
        warped_results.append(
            {
                **square,
                "ordered_corners": ordered_corners,
                "homography_matrix": homography_matrix,
                "warped_tag": warped_tag,
            }
        )

    return image, warped_results


def drawOrderedCornerMarkers(image: np.ndarray, ordered_corners: np.ndarray) -> None:
    corner_colors = [
        (0, 0, 255),
        (0, 255, 0),
        (255, 0, 0),
        (0, 255, 255),
    ]

    for corner_index, (coord_x, coord_y) in enumerate(ordered_corners):
        point_int = (int(round(float(coord_x))), int(round(float(coord_y))))
        color = corner_colors[corner_index]
        cv.circle(image, point_int, 5, color, -1, cv.LINE_AA)
        cv.putText(image, str(corner_index), (point_int[0] + 6, point_int[1] - 4), cv.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv.LINE_AA)
        cv.putText(image, str(corner_index), (point_int[0] + 6, point_int[1] - 4), cv.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv.LINE_AA)


def drawWarpedPreviewStrip(
    canvas: np.ndarray,
    warped_results: list[dict],
    use_lanczos_and_fill: bool,
    preview_size: int = 150,
    max_previews: int = 3,
) -> np.ndarray:
    frame_height, frame_width = canvas.shape[:2]
    margin = 12
    header_height = 24
    effective_preview_size = min(preview_size, max(60, frame_width // 4))
    panel_x = frame_width - effective_preview_size - margin
    if panel_x < 10:
        return canvas

    prioritized_results = sorted(
        warped_results,
        key=lambda item: (item["nesting_depth"] > 0, item["area"]),
        reverse=True,
    )[:max_previews]

    mode_badge = "LANCZOS4+FILL" if use_lanczos_and_fill else "INTER_LINEAR"

    for slot_index, item in enumerate(prioritized_results):
        top_y = margin + slot_index * (effective_preview_size + header_height + margin)
        bottom_y = top_y + header_height + effective_preview_size
        if bottom_y + margin > frame_height:
            break

        border_color = (255, 0, 255) if item["parent_square_id"] is not None else (0, 255, 0)
        cv.rectangle(canvas, (panel_x - 2, top_y), (panel_x + effective_preview_size + 2, top_y + header_height), (25, 25, 25), -1)

        parent_suffix = f" (in #{item['parent_square_id']})" if item["parent_square_id"] is not None else ""
        header_text = f"Tag #{item['square_id']}{parent_suffix}"
        cv.putText(canvas, header_text, (panel_x + 4, top_y + 17), cv.FONT_HERSHEY_SIMPLEX, 0.46, border_color, 1, cv.LINE_AA)

        thumbnail = cv.resize(item["warped_tag"], (effective_preview_size, effective_preview_size), interpolation=cv.INTER_AREA)
        img_top_y = top_y + header_height
        canvas[img_top_y : img_top_y + effective_preview_size, panel_x : panel_x + effective_preview_size] = thumbnail

        cv.rectangle(canvas, (panel_x - 2, top_y), (panel_x + effective_preview_size + 2, img_top_y + effective_preview_size + 1), border_color, 2)

        if slot_index == 0:
            cv.putText(canvas, mode_badge, (panel_x + 4, img_top_y + effective_preview_size - 6), cv.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv.LINE_AA)

    return canvas


def extractArTagsStep2(
    source: str | Path | np.ndarray,
    tag_size: int = 200,
    use_lanczos_and_fill: bool = True,
) -> np.ndarray | None:
    clean_image, warped_results = warpAllDetectedTags(source, tag_size=tag_size, use_lanczos_and_fill=use_lanczos_and_fill)
    if clean_image is None:
        return None

    visual_frame = clean_image.copy()
    drawDetectedSquares(visual_frame, warped_results)
    for item in warped_results:
        drawOrderedCornerMarkers(visual_frame, item["ordered_corners"])
    drawWarpedPreviewStrip(visual_frame, warped_results, use_lanczos_and_fill=use_lanczos_and_fill)
    return visual_frame


def loadCameraCalibration(calib_path: str | Path = "camera_calib.npz") -> tuple[np.ndarray, np.ndarray] | None:
    path = Path(calib_path)
    if not path.is_file():
        return None

    data = np.load(str(path))
    if "camera_matrix" not in data or "dist_coeffs" not in data:
        return None

    camera_matrix = data["camera_matrix"].astype(np.float32)
    dist_coeffs = data["dist_coeffs"].astype(np.float32)
    return camera_matrix, dist_coeffs


def getApproximateCameraMatrix(frame_width: int, frame_height: int) -> tuple[np.ndarray, np.ndarray]:
    focal_length = float(frame_width)
    center_x = frame_width / 2.0
    center_y = frame_height / 2.0

    camera_matrix = np.array(
        [
            [focal_length, 0.0, center_x],
            [0.0, focal_length, center_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float32)
    return camera_matrix, dist_coeffs


def _getCameraParams(frame_width: int, frame_height: int, camera_matrix: np.ndarray | None, dist_coeffs: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, bool]:
    if camera_matrix is not None and dist_coeffs is not None:
        return camera_matrix, dist_coeffs, True
    loaded = loadCameraCalibration("camera_calib.npz")
    if loaded is not None:
        return loaded[0], loaded[1], True
    approx_matrix, approx_dist = getApproximateCameraMatrix(frame_width, frame_height)
    return approx_matrix, approx_dist, False


def _toSafePoint2D(point_2d: np.ndarray, max_coord: int = 10000) -> tuple[int, int] | None:
    if not np.all(np.isfinite(point_2d)):
        return None
    px = int(round(float(point_2d[0])))
    py = int(round(float(point_2d[1])))
    if abs(px) > max_coord or abs(py) > max_coord:
        return None
    return (px, py)


def estimatePoseAndDrawCube(
    image: np.ndarray,
    ordered_corners_2d: np.ndarray,
    label_text: str | None = None,
    camera_matrix: np.ndarray | None = None,
    dist_coeffs: np.ndarray | None = None,
) -> tuple[bool, np.ndarray | None, np.ndarray | None]:
    frame_height, frame_width = image.shape[:2]
    cam_mat, dist, _ = _getCameraParams(frame_width, frame_height, camera_matrix, dist_coeffs)

    object_points_3d = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )

    image_points_2d = ordered_corners_2d.reshape(4, 1, 2).astype(np.float32)

    success, rvec, tvec = cv.solvePnP(
        object_points_3d,
        image_points_2d,
        cam_mat,
        dist,
    )
    if not success or float(tvec[2, 0]) <= 0.0:
        return False, None, None

    cube_points_3d = np.array(
        [
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 1.0, -1.0], [0.0, 1.0, -1.0],
        ],
        dtype=np.float32,
    )
    projected_cube, _ = cv.projectPoints(cube_points_3d, rvec, tvec, cam_mat, dist)
    cube_pts = [_toSafePoint2D(pt) for pt in projected_cube.reshape(8, 2)]
    if any(pt is None for pt in cube_pts):
        return False, None, None

    base_array = np.array(cube_pts[:4], dtype=np.int32)
    roof_array = np.array(cube_pts[4:], dtype=np.int32)
    cv.drawContours(image, [base_array], -1, (0, 255, 0), 2)
    for i in range(4):
        cv.line(image, cube_pts[i], cube_pts[i + 4], (255, 0, 0), 2)
    cv.drawContours(image, [roof_array], -1, (0, 0, 255), 3)

    axis_3d = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.7, 0.0, 0.0],
            [0.0, 0.7, 0.0],
            [0.0, 0.0, -0.7],
        ],
        dtype=np.float32,
    )
    projected_axis, _ = cv.projectPoints(axis_3d, rvec, tvec, cam_mat, dist)
    ax_pts = [_toSafePoint2D(pt) for pt in projected_axis.reshape(4, 2)]
    if all(pt is not None for pt in ax_pts):
        origin = ax_pts[0]
        cv.line(image, origin, ax_pts[1], (0, 0, 255), 3)
        cv.line(image, origin, ax_pts[2], (0, 255, 0), 3)
        cv.line(image, origin, ax_pts[3], (255, 0, 0), 3)

    if label_text:
        text_pos = (max(10, cube_pts[4][0]), max(25, cube_pts[4][1] - 10))
        cv.putText(image, label_text, text_pos, cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(image, label_text, text_pos, cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv.LINE_AA)

    return True, rvec, tvec


def renderArCubeStep3(source: str | Path | np.ndarray, tag_size: int = 200) -> np.ndarray | None:
    clean_image, warped_results = warpAllDetectedTags(source, tag_size=tag_size, use_lanczos_and_fill=False)
    if clean_image is None:
        return None

    visual_frame = clean_image.copy()
    h, w = visual_frame.shape[:2]
    cam_mat, dist, is_calibrated = _getCameraParams(h, w, None, None)
    for item in warped_results:
        estimatePoseAndDrawCube(visual_frame, item["ordered_corners"], label_text=f"Tag #{item['square_id']}", camera_matrix=cam_mat, dist_coeffs=dist)
        drawOrderedCornerMarkers(visual_frame, item["ordered_corners"])

    #calib_text = "Kalibracja: camera_calib.npz" if is_calibrated else "Kalibracja przyblizona (brak .npz)"
    #cv.putText(visual_frame, calib_text, (12, h - 14), cv.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 3, cv.LINE_AA)
    #cv.putText(visual_frame, calib_text, (12, h - 14), cv.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 0) if is_calibrated else (0, 200, 255), 1, cv.LINE_AA)
    return visual_frame


def detectOrientationCornerIndex(warped_tag: np.ndarray, min_contrast: float = 20.0) -> tuple[int, bool]:
    gray_tag = cv.cvtColor(warped_tag, cv.COLOR_BGR2GRAY) if len(warped_tag.shape) == 3 else warped_tag
    size = gray_tag.shape[0]
    margin = int(size * 0.18)
    half = size // 2

    quadrants = [
        gray_tag[margin:half, margin:half],
        gray_tag[margin:half, half : size - margin],
        gray_tag[half : size - margin, half : size - margin],
        gray_tag[half : size - margin, margin:half],
    ]

    mean_brightness = [float(np.mean(q)) if q.size > 0 else 255.0 for q in quadrants]
    darkest_index = int(np.argmin(mean_brightness))
    other_means = [val for idx, val in enumerate(mean_brightness) if idx != darkest_index]
    contrast = float(np.mean(other_means)) - mean_brightness[darkest_index]

    has_dot = contrast >= min_contrast
    return (darkest_index if has_dot else 0), has_dot


class ArStep4Tracker:
    def __init__(self, max_flow_frames: int = 25, max_lk_error: float = 45.0):
        self.prev_gray: np.ndarray | None = None
        self.prev_corners: np.ndarray | None = None
        self.frames_since_detection: int = 0
        self.max_flow_frames: int = max_flow_frames
        self.max_lk_error: float = max_lk_error
        self.last_has_dot: bool = False

        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 15, 0.03),
        )

    def reset(self) -> None:
        self.prev_corners = None
        self.frames_since_detection = 0
        self.last_has_dot = False

    def _isQuadValid(self, corners_4x2: np.ndarray, frame_w: int, frame_h: int) -> bool:
        if not np.all(np.isfinite(corners_4x2)):
            return False
        if np.any(corners_4x2[:, 0] < -frame_w * 0.5) or np.any(corners_4x2[:, 0] > frame_w * 1.5):
            return False
        if np.any(corners_4x2[:, 1] < -frame_h * 0.5) or np.any(corners_4x2[:, 1] > frame_h * 1.5):
            return False
        if not cv.isContourConvex(corners_4x2.reshape(4, 1, 2).astype(np.float32)):
            return False
        sides = [float(np.linalg.norm(corners_4x2[(i + 1) % 4] - corners_4x2[i])) for i in range(4)]
        return min(sides) >= 12.0

    def processFrame(self, source: str | Path | np.ndarray) -> np.ndarray | None:
        image = readImage(source)
        if image is None:
            return None

        visual_frame = image.copy()
        frame_h, frame_w = image.shape[:2]
        curr_gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        cam_mat, dist, _ = _getCameraParams(frame_w, frame_h, None, None)

        _, warped_results = warpAllDetectedTags(image, tag_size=200, use_lanczos_and_fill=False)

        active_corners: np.ndarray | None = None
        tracking_mode = "BRAK TAGA"

        best_tag: dict | None = None
        if warped_results:
            parent_ids = {item["parent_square_id"] for item in warped_results if item["parent_square_id"] is not None}
            for item in warped_results:
                dot_idx, has_dot = detectOrientationCornerIndex(item["warped_tag"])
                item["dot_idx"] = dot_idx
                item["has_dot"] = has_dot and (item["square_id"] not in parent_ids)

            dot_tags = [item for item in warped_results if item["has_dot"]]
            if dot_tags:
                best_tag = max(dot_tags, key=lambda item: (item["nesting_depth"] > 0, item["area"]))
            elif not (self.last_has_dot and self.prev_corners is not None and self.frames_since_detection < self.max_flow_frames):
                best_tag = max(warped_results, key=lambda item: (item["nesting_depth"] > 0, item["area"]))

        if best_tag is not None:
            dot_corner_idx = best_tag["dot_idx"]
            has_dot = best_tag["has_dot"]

            oriented_corners = np.roll(best_tag["ordered_corners"], -dot_corner_idx, axis=0)

            active_corners = oriented_corners.astype(np.float32)
            self.prev_corners = active_corners.reshape(-1, 1, 2)
            self.frames_since_detection = 0
            self.last_has_dot = has_dot
            tracking_mode = f"DETEKCJA (kropka -> rog #{dot_corner_idx})" if has_dot else "DETEKCJA (brak kropki)"

        elif self.prev_gray is not None and self.prev_corners is not None and self.frames_since_detection < self.max_flow_frames:
            next_corners, status, err = cv.calcOpticalFlowPyrLK(
                self.prev_gray,
                curr_gray,
                self.prev_corners,
                None,
                **self.lk_params,
            )

            if next_corners is not None and status is not None and err is not None:
                status_flat = status.reshape(4)
                err_flat = err.reshape(4)
                next_flat = next_corners.reshape(4, 2)
                prev_flat = self.prev_corners.reshape(4, 2)

                good_mask = np.zeros(4, dtype=bool)
                for i in range(4):
                    px, py = next_flat[i]
                    in_frame = (0 <= px < frame_w) and (0 <= py < frame_h)
                    if status_flat[i] == 1 and err_flat[i] <= self.max_lk_error and in_frame:
                        good_mask[i] = True

                good_count = int(np.sum(good_mask))
                if good_count >= 2:
                    median_shift = np.median(next_flat[good_mask] - prev_flat[good_mask], axis=0)
                    tracked = prev_flat.copy()
                    for i in range(4):
                        tracked[i] = next_flat[i] if good_mask[i] else (prev_flat[i] + median_shift)

                    if self._isQuadValid(tracked, frame_w, frame_h):
                        active_corners = tracked.astype(np.float32)
                        self.prev_corners = active_corners.reshape(-1, 1, 2)
                        self.frames_since_detection += 1
                        tracking_mode = f"OPTICAL FLOW ({self.frames_since_detection}/{self.max_flow_frames}, rogi: {good_count}/4)"
                    else:
                        self.reset()
                else:
                    self.reset()
            else:
                self.reset()

        if active_corners is not None:
            estimatePoseAndDrawCube(visual_frame, active_corners, label_text=tracking_mode, camera_matrix=cam_mat, dist_coeffs=dist)
            drawOrderedCornerMarkers(visual_frame, active_corners)

        self.prev_gray = curr_gray
        return visual_frame


AR_STEP4_TRACKER = ArStep4Tracker(max_flow_frames=25)


def trackArStep4(source: str | Path | np.ndarray) -> np.ndarray | None:
    return AR_STEP4_TRACKER.processFrame(source)


def createSyntheticArTestScene(shift_xy: tuple[float, float] = (0.0, 0.0), occlude_br_corner: bool = False) -> np.ndarray:
    scene = np.full((620, 1020, 3), 245, dtype=np.uint8)

    cv.rectangle(scene, (50, 50), (170, 170), (20, 20, 20), 4)
    cv.rectangle(scene, (240, 60), (350, 170), (20, 20, 20), 4)
    cv.rectangle(scene, (60, 240), (420, 560), (20, 20, 20), 5)
    cv.rectangle(scene, (120, 300), (210, 390), (20, 20, 20), 4)

    flat_tag = np.full((240, 240, 3), 255, dtype=np.uint8)
    cv.rectangle(flat_tag, (0, 0), (239, 239), (15, 15, 15), 24)
    cv.circle(flat_tag, (175, 175), 26, (10, 10, 10), -1)

    dx, dy = shift_xy
    src_pts = np.array([[0, 0], [239, 0], [239, 239], [0, 239]], dtype=np.float32)
    tilted_pts = np.array([[560 + dx, 110 + dy], [835 + dx, 155 + dy], [790 + dx, 445 + dy], [515 + dx, 385 + dy]], dtype=np.float32)
    tilt_matrix = cv.getPerspectiveTransform(src_pts, tilted_pts)
    warped_onto_scene = cv.warpPerspective(flat_tag, tilt_matrix, (scene.shape[1], scene.shape[0]))

    tag_mask = np.zeros((scene.shape[0], scene.shape[1]), dtype=np.uint8)
    cv.fillConvexPoly(tag_mask, tilted_pts.astype(np.int32), 255)
    scene[tag_mask == 255] = warped_onto_scene[tag_mask == 255]

    if occlude_br_corner:
        cv.circle(scene, (int(790 + dx), int(445 + dy)), 60, (120, 160, 210), -1)

    return scene


if __name__ == "__main__":
    if len(sys.argv) > 1:
        test_source: str | np.ndarray = sys.argv[1]
        showImageResult("AR Krok 1 - Kwadraty", detectArSquaresStep1(test_source))
        showImageResult("AR Krok 2 - Prostowanie", extractArTagsStep2(test_source, use_lanczos_and_fill=True))
        showImageResult("AR Krok 3 - Szescian 3D (solvePnP)", renderArCubeStep3(test_source))
        showImageResult("AR Krok 4 - Orientacja + Optical Flow", trackArStep4(test_source))
    else:
        frame_1 = createSyntheticArTestScene(shift_xy=(0.0, 0.0), occlude_br_corner=False)
        frame_2 = createSyntheticArTestScene(shift_xy=(16.0, 8.0), occlude_br_corner=True)
        showImageResult("AR Krok 1 - Kwadraty", detectArSquaresStep1(frame_1))
        showImageResult("AR Krok 2 - Prostowanie", extractArTagsStep2(frame_1, use_lanczos_and_fill=True))
        showImageResult("AR Krok 3 - Szescian 3D (solvePnP)", renderArCubeStep3(frame_1))
        showImageResult("AR Krok 4 - Klatka 1 (Detekcja + kropka)", trackArStep4(frame_1))
        showImageResult("AR Krok 4 - Klatka 2 (Optical Flow + zasloniecie)", trackArStep4(frame_2))
