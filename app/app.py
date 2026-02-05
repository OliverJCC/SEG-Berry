# app/app.py — SEG-Berry (Webcam + ArUco ROI + MobileSAM + ROI fija por homografía)
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import numpy as np
import cv2
import pandas as pd
import streamlit as st
from PIL import Image
from scipy.optimize import linear_sum_assignment

# ---- (Opcional) silenciar warnings "Overwriting ... in registry" de TinyViT ----
import warnings
warnings.filterwarnings(
    "ignore",
    message=r"Overwriting .* in registry .*tiny_vit.*",
    category=UserWarning,
    module=r".*tiny_vit_sam"
)

# ===== MobileSAM =====
import torch
from mobile_sam import sam_model_registry, SamAutomaticMaskGenerator


# ================== Paths (asumiendo estructura SEG-Berry/app/app.py) ==================
PROJECT_ROOT = Path(__file__).resolve().parents[1]   # <- SEG-Berry/
APP_DIR = Path(__file__).resolve().parent

DATA_DIR   = PROJECT_ROOT / "data"
CAPTURES   = DATA_DIR / "captures"
MASKS_ROOT = DATA_DIR / "masks"
RESULTS    = DATA_DIR / "results"

CHECKPOINT = PROJECT_ROOT / "weights" / "mobile_sam.pt"

for p in [CAPTURES, MASKS_ROOT, RESULTS]:
    p.mkdir(parents=True, exist_ok=True)


# ================== Streamlit page ==================
st.set_page_config(page_title="SEG-Berry", layout="wide")
st.title("SEG-Berry")


# ================== ArUco + ROI ==================
def get_aruco_dict_and_params(dictionary_name: str = "4x4_50"):
    name_map = {
        "4x4_50": cv2.aruco.DICT_4X4_50,
        "5x5_50": cv2.aruco.DICT_5X5_50,
        "6x6_50": cv2.aruco.DICT_6X6_50,
        "apriltag_36h11": cv2.aruco.DICT_APRILTAG_36h11,
    }
    if dictionary_name not in name_map:
        raise ValueError(f"Diccionario ArUco no soportado: {dictionary_name}")

    aruco_dict = cv2.aruco.getPredefinedDictionary(name_map[dictionary_name])
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.adaptiveThreshConstant = 7
    return aruco_dict, params


def detect_aruco(image_bgr: np.ndarray, dictionary_name: str = "4x4_50"):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    aruco_dict, params = get_aruco_dict_and_params(dictionary_name)
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        corners, ids, _ = detector.detectMarkers(gray)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)
    if ids is not None:
        ids = ids.flatten().tolist()
    else:
        ids, corners = [], []
    return corners, ids


def marker_center(corners_4x2: np.ndarray) -> np.ndarray:
    pts = np.array(corners_4x2).reshape(-1, 2)
    return pts.mean(axis=0)


def choose_inner_corner(corners_4x2: np.ndarray, global_centroid: np.ndarray) -> np.ndarray:
    pts = np.array(corners_4x2).reshape(-1, 2)
    dists = np.linalg.norm(pts - global_centroid, axis=1)
    idx = int(np.argmin(dists))
    return pts[idx]


def order_quad_points(pts4: np.ndarray) -> np.ndarray:
    pts = np.array(pts4, dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def warp_by_quad(image_bgr: np.ndarray, quad_pts: np.ndarray, out_scale: float = 1.0):
    quad = order_quad_points(quad_pts).astype(np.float32)
    tl, tr, br, bl = quad

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)

    W = int(max(widthA, widthB) * out_scale)
    H = int(max(heightA, heightB) * out_scale)
    W = max(W, 1)
    H = max(H, 1)

    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(image_bgr, M, (W, H), flags=cv2.INTER_LINEAR)
    return warped, M, (W, H), quad


def find_roi_from_aruco(
    image_bgr: np.ndarray,
    dictionary_name: str = "4x4_50",
    required_ids=(0, 1, 2, 3),
    debug_draw: bool = True,
    out_scale: float = 1.0,
):
    corners_list, ids = detect_aruco(image_bgr, dictionary_name=dictionary_name)
    if not ids:
        raise RuntimeError("No se detectaron marcadores ArUco.")

    id2corners = {idv: np.array(c).reshape(-1, 2) for c, idv in zip(corners_list, ids)}
    missing = [i for i in required_ids if i not in id2corners]
    if missing:
        raise RuntimeError(f"Faltan marcadores requeridos: {missing}. Detectados: {sorted(ids)}")

    centers_sel = np.array([marker_center(id2corners[i]) for i in required_ids])
    global_centroid = centers_sel.mean(axis=0)
    inner_points = [choose_inner_corner(id2corners[i], global_centroid) for i in required_ids]

    roi, Hmat, sizeWH, ordered_quad = warp_by_quad(image_bgr, np.array(inner_points), out_scale=out_scale)

    dbg_img = None
    if debug_draw:
        dbg_img = image_bgr.copy()
        for i in ids:
            poly = id2corners[i].astype(int)
            cv2.polylines(dbg_img, [poly.reshape(-1, 1, 2)], True, (0, 255, 0), 2)
            cc = marker_center(poly)
            cv2.putText(
                dbg_img,
                f"ID {i}",
                tuple(cc.astype(int)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )
        # inner points + quad
        for p in inner_points:
            cv2.circle(dbg_img, tuple(np.int32(p)), 6, (255, 0, 0), -1)
        cv2.polylines(dbg_img, [ordered_quad.reshape(-1, 1, 2).astype(int)], True, (255, 0, 0), 2)

    return {
        "roi": roi,
        "H": Hmat,
        "size": sizeWH,   # (W, H)
        "quad": ordered_quad,  # TL,TR,BR,BL del quad de inner corners en crudo
        "debug": dbg_img,
        "corner_ids": list(required_ids),
    }


def compute_mm_per_px_from_markers(
    img_bgr: np.ndarray,
    dictionary_name: str = "4x4_50",
    marker_length_mm: float = 40.0,
) -> float:
    corners_list, ids = detect_aruco(img_bgr, dictionary_name=dictionary_name)
    if not ids:
        return 0.0

    side_px = []
    for c in corners_list:
        c = np.array(c).reshape(-1, 2)
        d1 = np.linalg.norm(c[0] - c[1])
        d2 = np.linalg.norm(c[1] - c[2])
        d3 = np.linalg.norm(c[2] - c[3])
        d4 = np.linalg.norm(c[3] - c[0])
        side_px += [d1, d2, d3, d4]
    med_px = float(np.median(side_px)) if side_px else 0.0
    return (marker_length_mm / med_px) if med_px > 0 else 0.0


# ================== Masks / overlays ==================
def load_masks_from_dir(mdir: Path):
    files = sorted([p for p in mdir.glob("*.png") if p.stem.isdigit()], key=lambda x: int(x.stem))
    masks = []
    for f in files:
        m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if m is not None:
            masks.append((m > 0).astype(np.uint8))
    return masks


def save_binary(path: Path, mask_bool_or_u8):
    m = mask_bool_or_u8.astype(np.uint8)
    if m.max() == 1:
        m = m * 255
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), m)


def filter_out_background_masks(
    masks,
    image_path: Path | None = None,
    area_frac_thresh: float = 0.55,
    edge_touch_min: int = 2,
    edge_area_min_frac: float = 0.15,
    sat_mean_max: int = 40,
):
    if not masks:
        return []
    H, W = masks[0].shape
    img_hsv = None
    if image_path is not None:
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is not None:
            img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    keep = []
    for m in masks:
        if m.sum() == 0:
            continue
        area = int(m.sum())
        area_frac = area / float(H * W)
        touches = int(m[0, :].any()) + int(m[-1, :].any()) + int(m[:, 0].any()) + int(m[:, -1].any())

        looks_desaturated = False
        if img_hsv is not None:
            S = img_hsv[..., 1]
            vals = S[m > 0]
            if vals.size > 0:
                looks_desaturated = (vals.mean() < sat_mean_max)

        is_bg = (
            (area_frac > area_frac_thresh)
            or (touches >= edge_touch_min and area_frac > edge_area_min_frac)
            or looks_desaturated
        )
        if not is_bg:
            keep.append(m.astype(np.uint8))

    # fallback: si filtraste todo, quita sólo la más grande
    if not keep and masks:
        areas = [int(x.sum()) for x in masks]
        idx_big = int(np.argmax(areas))
        keep = [masks[i].astype(np.uint8) for i in range(len(masks)) if i != idx_big]
    return keep


def union_masks(masks: list[np.ndarray]) -> np.ndarray | None:
    if not masks:
        return None
    return np.logical_or.reduce([m.astype(bool) for m in masks])


def label_components(total_bool: np.ndarray):
    if total_bool is None:
        return None, pd.DataFrame()
    total_u8 = (total_bool.astype(np.uint8) * 255)
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(total_u8, connectivity=8)
    rows = []
    for i in range(1, num):
        A = int(stats[i, cv2.CC_STAT_AREA])
        cx, cy = centroids[i]
        rows.append({"id": i, "area_px": A, "cx": float(cx), "cy": float(cy)})
    df = pd.DataFrame(rows)
    return labels.astype(np.int32), df


def colorize_labels(labels: np.ndarray) -> np.ndarray:
    if labels is None or labels.max() == 0:
        return np.zeros((*labels.shape, 3), dtype=np.uint8)
    rng = np.random.default_rng(123)
    num = int(labels.max())
    lut = np.zeros((num + 1, 3), dtype=np.uint8)
    for i in range(1, num + 1):
        lut[i] = rng.integers(0, 255, size=3, dtype=np.uint8)
    return lut[labels.astype(np.int32)]


def overlay_labels(img_bgr: np.ndarray, labels: np.ndarray, alpha: float = 0.5):
    over = img_bgr.copy()
    if labels is None or labels.max() == 0:
        return over
    rng = np.random.default_rng(123)
    num = labels.max()
    lut = np.zeros((num + 1, 3), dtype=np.uint8)
    for i in range(1, num + 1):
        lut[i] = rng.integers(0, 255, size=3, dtype=np.uint8)
    lbl_u = labels.astype(np.int32)
    mask_any = lbl_u > 0
    color_map = lut[lbl_u]
    patch = over[mask_any].astype(np.float32)
    over[mask_any] = np.clip((1.0 - alpha) * patch + alpha * color_map[mask_any], 0, 255).astype(np.uint8)
    return over


def annotate_ids_on_image(img_bgr: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    out = img_bgr.copy()
    for _, r in df.iterrows():
        x, y = int(round(r["cx"])), int(round(r["cy"]))
        cv2.putText(out, str(int(r["id"])), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, str(int(r["id"])), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return out


# ================== Descriptores + matching robusto ==================
def compute_descriptors(labels: np.ndarray):
    descs = []
    if labels is None or labels.max() == 0:
        return pd.DataFrame()
    for lab in range(1, labels.max() + 1):
        seg = (labels == lab).astype(np.uint8)
        if seg.sum() == 0:
            continue
        M = cv2.moments(seg, binaryImage=True)
        if M["m00"] == 0:
            continue
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        hu = cv2.HuMoments(M).ravel()
        hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
        area = int(seg.sum())
        descs.append({"id": lab, "cx": cx, "cy": cy, "area_px": area, **{f"hu{i}": hu[i] for i in range(7)}})
    return pd.DataFrame(descs)


def match_by_shape(
    dfB: pd.DataFrame,
    dfA: pd.DataFrame,
    shapeB,
    shapeA,
    w_centroid=0.5,
    w_area=0.2,
    w_hu=0.3,
    cost_thresh=0.65,
):
    hB, wB = shapeB[:2]
    hA, wA = shapeA[:2]
    if dfB.empty or dfA.empty:
        return [], list(dfB.get("id", [])), list(dfA.get("id", []))

    B = dfB.copy().reset_index(drop=True)
    A = dfA.copy().reset_index(drop=True)

    B["nx"] = B["cx"] / float(wB)
    B["ny"] = B["cy"] / float(hB)
    A["nx"] = A["cx"] / float(wA)
    A["ny"] = A["cy"] / float(hA)

    B["loga"] = np.log(np.clip(B["area_px"], 1, None))
    A["loga"] = np.log(np.clip(A["area_px"], 1, None))

    B_hu = B[[f"hu{i}" for i in range(7)]].to_numpy(dtype=np.float32)
    A_hu = A[[f"hu{i}" for i in range(7)]].to_numpy(dtype=np.float32)

    D = np.zeros((len(B), len(A)), dtype=np.float32)
    for i in range(len(B)):
        for j in range(len(A)):
            d_cent = np.hypot(B.loc[i, "nx"] - A.loc[j, "nx"], B.loc[i, "ny"] - A.loc[j, "ny"])
            d_area = abs(B.loc[i, "loga"] - A.loc[j, "loga"]) / max(1.0, max(B["loga"].max(), A["loga"].max()))
            d_hu = np.mean(np.abs(B_hu[i] - A_hu[j])) / 10.0
            D[i, j] = w_centroid * d_cent + w_area * d_area + w_hu * d_hu

    row, col = linear_sum_assignment(D)
    matches, usedB, usedA = [], set(), set()
    idsB = B["id"].tolist()
    idsA = A["id"].tolist()
    for r, c in zip(row, col):
        cost = float(D[r, c])
        if cost <= cost_thresh:
            score = float(1.0 - cost)
            matches.append((idsB[r], idsA[c], score))
            usedB.add(idsB[r])
            usedA.add(idsA[c])

    unB = [i for i in idsB if i not in usedB]
    unA = [j for j in idsA if j not in usedA]
    return matches, unB, unA


# ================== MobileSAM cache ==================
@st.cache_resource
def get_mask_generator(
    model_type: str,
    device: str,
    checkpoint: Path,
    points_per_side: int,
    pred_iou_thresh: float,
    stability_score_thresh: float,
    min_mask_region_area: int,
):
    if not checkpoint.exists():
        raise FileNotFoundError(f"No encuentro el checkpoint: {checkpoint}")

    sam = sam_model_registry[model_type](checkpoint=str(checkpoint))
    sam.to(device=device)
    sam.eval()

    gen = SamAutomaticMaskGenerator(
        sam,
        points_per_side=int(points_per_side),
        pred_iou_thresh=float(pred_iou_thresh),
        stability_score_thresh=float(stability_score_thresh),
        min_mask_region_area=int(min_mask_region_area),
    )
    return gen


def run_mobilesam_with_generator(input_image: Path, out_root: Path, generator: SamAutomaticMaskGenerator):
    base = input_image.stem
    out_dir = out_root / base
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_bgr = cv2.imread(str(input_image))
    if img_bgr is None:
        raise FileNotFoundError(f"No pude leer la imagen: {input_image}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    masks = generator.generate(img_rgb)
    masks = sorted(masks, key=lambda x: int(x.get("area", 0)), reverse=True)

    for i, m in enumerate(masks):
        seg = m["segmentation"].astype(np.uint8) * 255
        cv2.imwrite(str(out_dir / f"{i}.png"), seg)

    return out_dir


# ================== Calibración ROI fija (Opción B) ==================
def _latest_capture_path() -> Path | None:
    candidates = []
    for tag in ("before", "after"):
        p = CAPTURES / f"{tag}_raw.jpg"
        if p.exists():
            candidates.append(p)
    if not candidates:
        return None
    candidates.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return candidates[0]


def calibrate_roi_from_image(img_bgr: np.ndarray):
    # mm/px en imagen cruda por marcadores (40 mm)
    mmpp_raw = compute_mm_per_px_from_markers(img_bgr, "4x4_50", 40.0)

    # ROI por 4 arucos
    res = find_roi_from_aruco(img_bgr, "4x4_50", required_ids=(0, 1, 2, 3), debug_draw=True, out_scale=1.0)
    Hmat = res["H"]
    W, Hh = res["size"]
    quad = res["quad"]

    # Ajuste de mm/px por escala real del warp
    tl, tr, br, bl = quad
    dw = float(np.linalg.norm(tr - tl)) + 1e-6
    dh = float(np.linalg.norm(bl - tl)) + 1e-6
    s_mean = 0.5 * ((float(W) / dw) + (float(Hh) / dh))
    mmpp_roi = (mmpp_raw / s_mean) if mmpp_raw > 0 else 0.0

    st.session_state["calib_H"] = Hmat
    st.session_state["calib_size"] = (int(W), int(Hh))
    st.session_state["calib_mmpp"] = float(mmpp_roi)
    st.session_state["calib_debug"] = res.get("debug", None)
    st.session_state["calib_time"] = time.time()


def warp_with_calibration(img_bgr: np.ndarray):
    Hmat = st.session_state["calib_H"]
    W, Hh = st.session_state["calib_size"]
    roi = cv2.warpPerspective(img_bgr, Hmat, (W, Hh), flags=cv2.INTER_LINEAR)
    mmpp = float(st.session_state.get("calib_mmpp", 0.0))
    return roi, mmpp


def prepare_roi(tag: str, use_fixed_roi: bool):
    raw_p = CAPTURES / f"{tag}_raw.jpg"
    if not raw_p.exists():
        st.error(f"Falta captura {tag.upper()}.")
        return None, 0.0, None

    img = cv2.imread(str(raw_p))
    if img is None:
        st.error(f"No se pudo leer {raw_p}")
        return None, 0.0, None

    # --- Opción B: ROI fija ---
    if use_fixed_roi and ("calib_H" in st.session_state) and ("calib_size" in st.session_state):
        roi, mm_per_px = warp_with_calibration(img)
        out_img = CAPTURES / f"{tag}.jpg"
        cv2.imwrite(str(out_img), roi)

        dbg_p = CAPTURES / f"{tag}_aruco_debug.jpg"
        dbg_img = st.session_state.get("calib_debug", None)
        if dbg_img is not None:
            cv2.imwrite(str(dbg_p), dbg_img)
        else:
            dbg_p = None
        return out_img, float(mm_per_px), dbg_p

    # --- Modo dinámico ---
    mmpp_raw = compute_mm_per_px_from_markers(img, "4x4_50", 40.0)
    res = find_roi_from_aruco(img, "4x4_50", required_ids=(0, 1, 2, 3), debug_draw=True, out_scale=1.0)
    roi = res["roi"]
    dbg = res["debug"]
    quad = res["quad"]
    W, Hh = res["size"]

    tl, tr, br, bl = quad
    dw = float(np.linalg.norm(tr - tl)) + 1e-6
    dh = float(np.linalg.norm(bl - tl)) + 1e-6
    s_mean = 0.5 * ((float(W) / dw) + (float(Hh) / dh))
    mm_per_px = (mmpp_raw / s_mean) if mmpp_raw > 0 else 0.0

    out_img = CAPTURES / f"{tag}.jpg"
    cv2.imwrite(str(out_img), roi)

    dbg_p = CAPTURES / f"{tag}_aruco_debug.jpg"
    if dbg is not None:
        cv2.imwrite(str(dbg_p), dbg)
    else:
        dbg_p = None
    return out_img, float(mm_per_px), dbg_p


# ================== Sidebar UI (como antes) ==================
with st.sidebar:
    st.header("Configuración general")
    device = st.selectbox("Dispositivo", ["cpu", "cuda"], index=0)
    model_type = st.selectbox("Modelo MobileSAM", ["vit_t"], index=0)
    st.caption("ArUco: 4 marcadores (IDs 0–3) de 40.00 mm.")

    st.markdown("---")
    st.subheader("Captura (webcam)")
    cam_before = st.camera_input("Capturar ANTES", key="cam_before")
    if cam_before is not None:
        Image.open(cam_before).save(CAPTURES / "before_raw.jpg")
        st.success("ANTES capturada.")

    cam_after = st.camera_input("Capturar DESPUÉS", key="cam_after")
    if cam_after is not None:
        Image.open(cam_after).save(CAPTURES / "after_raw.jpg")
        st.success("DESPUÉS capturada.")

    st.markdown("---")
    st.subheader("Calibración ROI (homografía fija)")
    st.caption("Úsalo si cámara + bandeja NO se mueven. Reduce variación entre disparos.")
    use_fixed_roi = st.checkbox("Usar ROI fija (si está calibrada)", value=True)
    calib_btn = st.button("Calibrar ROI con la última captura")
    clear_calib_btn = st.button("Borrar calibración")

    if ("calib_H" in st.session_state) and ("calib_size" in st.session_state):
        st.success(
            f"Calibración activa: ROI={st.session_state['calib_size'][0]}x{st.session_state['calib_size'][1]} px "
            f"| mm/px={st.session_state.get('calib_mmpp', 0.0):.6f}"
        )
    else:
        st.info("Sin calibración: se recalcula ROI por ArUco en cada captura.")

    st.markdown("---")
    with st.expander("Hiperparámetros MobileSAM", expanded=True):
        pps = st.slider("points_per_side", 8, 128, 32, 8)
        pred_iou_thr = st.slider("pred_iou_thresh", 0.0, 1.0, 0.50, 0.05)
        stab_thr = st.slider("stability_score_thresh", 0.0, 1.0, 0.55, 0.05)
        min_area = st.number_input("min_mask_region_area (px)", value=50, min_value=0, step=10)

    with st.expander("Emparejamiento robusto (IDs consistentes)", expanded=True):
        w_cent = st.slider("Peso centroide", 0.0, 1.0, 0.50, 0.05)
        w_area = st.slider("Peso área", 0.0, 1.0, 0.20, 0.05)
        w_hu = st.slider("Peso Hu", 0.0, 1.0, 0.30, 0.05)
        cost_thr = st.slider("Umbral de costo (↓ más estricto)", 0.10, 1.00, 0.65, 0.05)

    st.markdown("---")
    st.subheader("Acciones")
    seg_before = st.button("Segmentar ANTES")
    seg_after = st.button("Segmentar DESPUÉS")
    calc_delta = st.button("Calcular Δ Áreas (IDs consistentes)")
    reset_btn = st.button("Reiniciar")


# ================== Sidebar actions ==================
if clear_calib_btn:
    for k in ["calib_H", "calib_size", "calib_mmpp", "calib_debug", "calib_time"]:
        if k in st.session_state:
            del st.session_state[k]
    st.toast("Calibración borrada.", icon="🧹")

if calib_btn:
    latest = _latest_capture_path()
    if latest is None:
        st.error("No hay capturas (ANTES o DESPUÉS). Primero toma una foto con la webcam.")
    else:
        img0 = cv2.imread(str(latest))
        if img0 is None:
            st.error(f"No pude leer la captura: {latest}")
        else:
            try:
                calibrate_roi_from_image(img0)
                st.success("ROI calibrada. Ahora puedes usar ROI fija.")
            except Exception as e:
                st.error(f"Falló la calibración: {e}")


# ================== Pipeline ==================
def run_stage(tag: str, generator: SamAutomaticMaskGenerator):
    img_path, mmpp, dbg = prepare_roi(tag, use_fixed_roi=use_fixed_roi)
    if img_path is None:
        return

    out_dir = run_mobilesam_with_generator(img_path, MASKS_ROOT, generator)
    raw_masks = load_masks_from_dir(out_dir)
    filt_masks = filter_out_background_masks(raw_masks, image_path=img_path)
    total_bool = union_masks(filt_masks)

    if total_bool is None or not total_bool.any():
        st.warning("No quedaron máscaras tras el filtrado.")
        return

    labels, df_basic = label_components(total_bool)
    df_desc = compute_descriptors(labels)

    save_binary(out_dir / f"total_{tag}.png", total_bool)

    img_bgr = cv2.imread(str(img_path))
    lbl_color = colorize_labels(labels)
    cv2.imwrite(str(out_dir / f"labels_{tag}_color.png"), lbl_color)

    over = overlay_labels(img_bgr, labels, alpha=0.5)
    cv2.imwrite(str(out_dir / f"overlay_{tag}_labeled.png"), over)

    over_ids = annotate_ids_on_image(over, df_basic)
    cv2.imwrite(str(out_dir / f"overlay_{tag}_ids.png"), over_ids)

    st.session_state[f"labels_{tag}"] = labels
    st.session_state[f"df_{tag}"] = df_desc
    st.session_state[f"shape_{tag}"] = img_bgr.shape
    st.session_state[f"mm_per_px_{tag}"] = float(mmpp)


def ensure_desc_and_shape(tag: str):
    lbl_key, df_key, shp_key = f"labels_{tag}", f"df_{tag}", f"shape_{tag}"
    if (lbl_key in st.session_state) and (df_key in st.session_state) and (shp_key in st.session_state):
        return st.session_state[lbl_key], st.session_state[df_key], st.session_state[shp_key]

    p = CAPTURES / f"{tag}.jpg"
    out_dir = MASKS_ROOT / tag
    total_p = out_dir / f"total_{tag}.png"
    if not total_p.exists():
        return None, pd.DataFrame(), None

    total = cv2.imread(str(total_p), cv2.IMREAD_GRAYSCALE)
    total_bool = (total > 0) if total is not None else None
    labels, _ = label_components(total_bool)
    df_desc = compute_descriptors(labels)
    img_bgr = cv2.imread(str(p))

    st.session_state[lbl_key] = labels
    st.session_state[df_key] = df_desc
    st.session_state[shp_key] = img_bgr.shape if img_bgr is not None else (0, 0, 0)
    return labels, df_desc, st.session_state[shp_key]


# Build generator only when needed
generator = None
if seg_before or seg_after:
    generator = get_mask_generator(
        model_type=model_type,
        device=device,
        checkpoint=CHECKPOINT,
        points_per_side=pps,
        pred_iou_thresh=pred_iou_thr,
        stability_score_thresh=stab_thr,
        min_mask_region_area=min_area,
    )

if seg_before:
    try:
        run_stage("before", generator)
        st.success("ANTES procesado.")
    except Exception as e:
        st.error(str(e))

if seg_after:
    try:
        run_stage("after", generator)
        st.success("DESPUÉS procesado.")
    except Exception as e:
        st.error(str(e))

if calc_delta:
    labelsB, dfB, shapeB = ensure_desc_and_shape("before")
    labelsA, dfA, shapeA = ensure_desc_and_shape("after")

    if dfB is None or dfA is None or dfB.empty or dfA.empty:
        st.error("No hay instancias suficientes para emparejar.")
    else:
        matches, unB, unA = match_by_shape(
            dfB, dfA, shapeB, shapeA,
            w_centroid=w_cent, w_area=w_area, w_hu=w_hu, cost_thresh=cost_thr
        )

        rows = []
        for idB, idA, score in matches:
            a_px = int(dfB.loc[dfB["id"] == idB, "area_px"].values[0])
            b_px = int(dfA.loc[dfA["id"] == idA, "area_px"].values[0])
            rows.append({
                "before_id": idB,
                "after_id": idA,
                "match_score": round(score, 3),
                "area_px_before": a_px,
                "area_px_after": b_px,
                "delta_px": b_px - a_px,
            })

        mmpp_B = st.session_state.get("mm_per_px_before", 0.0)
        mmpp_A = st.session_state.get("mm_per_px_after", 0.0)
        vals = [x for x in [mmpp_B, mmpp_A] if x and x > 0]
        mm_per_px = float(np.median(vals)) if vals else 0.0

        if mm_per_px > 0:
            for r in rows:
                a_cm2 = (r["area_px_before"] * (mm_per_px ** 2)) / 100.0
                b_cm2 = (r["area_px_after"] * (mm_per_px ** 2)) / 100.0
                r["area_cm2_before"] = round(a_cm2, 3)
                r["area_cm2_after"] = round(b_cm2, 3)
                r["delta_cm2"] = round(b_cm2 - a_cm2, 3)

        st.session_state["pairs_rows"] = rows

if reset_btn:
    for p in [
        CAPTURES / "before.jpg", CAPTURES / "after.jpg",
        CAPTURES / "before_raw.jpg", CAPTURES / "after_raw.jpg",
        CAPTURES / "before_aruco_debug.jpg", CAPTURES / "after_aruco_debug.jpg",
    ]:
        if p.exists():
            p.unlink()

    for sub in ["before", "after"]:
        d = MASKS_ROOT / sub
        if d.exists():
            shutil.rmtree(d)

    # limpia calibración y estado
    for k in ["calib_H", "calib_size", "calib_mmpp", "calib_debug", "calib_time"]:
        if k in st.session_state:
            del st.session_state[k]
    st.session_state.clear()
    st.info("Reiniciado.")


# ================== Views ==================
col1, col2 = st.columns(2)

with col1:
    st.caption("ANTES")
    p = CAPTURES / "before.jpg"
    if p.exists():
        st.image(str(p), width="stretch")
    dbg = CAPTURES / "before_aruco_debug.jpg"
    if dbg.exists():
        st.image(str(dbg), caption="Detección ArUco (debug)", width="stretch")

    for q, cap in [
        (MASKS_ROOT / "before" / "labels_before_color.png", "Labels ANTES (color)"),
        (MASKS_ROOT / "before" / "overlay_before_labeled.png", "Overlay ANTES (labeled)"),
        (MASKS_ROOT / "before" / "overlay_before_ids.png", "Overlay ANTES (IDs)"),
    ]:
        if q.exists():
            st.image(str(q), caption=cap, width="stretch")

with col2:
    st.caption("DESPUÉS")
    p = CAPTURES / "after.jpg"
    if p.exists():
        st.image(str(p), width="stretch")
    dbg = CAPTURES / "after_aruco_debug.jpg"
    if dbg.exists():
        st.image(str(dbg), caption="Detección ArUco (debug)", width="stretch")

    for q, cap in [
        (MASKS_ROOT / "after" / "labels_after_color.png", "Labels DESPUÉS (color)"),
        (MASKS_ROOT / "after" / "overlay_after_labeled.png", "Overlay DESPUÉS (labeled)"),
        (MASKS_ROOT / "after" / "overlay_after_ids.png", "Overlay DESPUÉS (IDs)"),
    ]:
        if q.exists():
            st.image(str(q), caption=cap, width="stretch")


if "pairs_rows" in st.session_state:
    st.markdown("### Resumen por pares (matching robusto)")
    st.dataframe(pd.DataFrame(st.session_state["pairs_rows"]), width="stretch")
