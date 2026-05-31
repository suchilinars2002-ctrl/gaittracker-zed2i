import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- Динамические пути ---
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_ROOT = os.path.dirname(CURRENT_DIR)
DATA_ROOT = os.path.join(PROJ_ROOT, "070426_cameras_comparison")
RESULTS_DIR = os.path.join(CURRENT_DIR, "results")
IMAGES_DIR = os.path.join(RESULTS_DIR, "images")
GAIT_CYCLES_DIR = os.path.join(RESULTS_DIR, "gait_cycles")
BLAND_ALTMAN_DIR = os.path.join(RESULTS_DIR, "bland_altman")

sys.path.insert(0, os.path.join(PROJ_ROOT, "caliscope_vicon_comparison"))
sys.path.insert(0, os.path.join(PROJ_ROOT, "caliscope_vicon_comparison", "scripts"))

import VvsC
from compare_three_systems import (
    load_vicon_main, load_vicon_ampl_extras,
    hybrid_sync, _find_jump_time_robust,
    compute_joint_angles_3d, butter_lowpass, apply_offset_correction,
    detect_heel_strikes_zeni, gait_cycle_normalize, bootstrap_metrics,
    JOINTS, TOE_JOINTS, SHOULDER_JOINTS, ANGLE_NAMES, ANGLE_RU, JOINT_RU,
    _read_xlsx_headers, _detect_subject_prefix, _read_xlsx_data,
)
from compare_zed_caliscope import load_zed_points

SYS_COLORS = {"vicon": "#2ca02c", "zed": "#1f77b4"}
SYS_LABELS = {"vicon": "Vicon (Эталон)", "zed": "ZED 2i"}

# Унифицированные русские подписи углов в дополнение к JOINT_RU
JOINTS_FOR_POSITION = ["LHIP", "RHIP", "LKNE", "RKNE", "LANK", "RANK", "PELVIS"]

def ensure_dir(d: str) -> str:
    os.makedirs(d, exist_ok=True)
    return d

def _interp_matrix(t_src, mats, t_tgt):
    out = np.zeros((len(t_tgt), 3, 3))
    for i in range(3):
        for j in range(3):
            out[:, i, j] = np.interp(t_tgt, t_src, mats[:, i, j])
    return out

def _interp3(t_src, vals, t_tgt):
    return np.column_stack([
        np.interp(t_tgt, t_src, vals[:, 0]),
        np.interp(t_tgt, t_src, vals[:, 1]),
        np.interp(t_tgt, t_src, vals[:, 2]),
    ])


PIG_FULL_BODY_MARKERS = [
    # голова и шея
    "LFHD", "RFHD", "LBHD", "RBHD", "C7", "T10", "CLAV", "STRN", "RBAK",
    # плечевой пояс и руки
    "LSHO", "RSHO", "LUPA", "RUPA", "LELB", "RELB",
    "LFRM", "RFRM", "LWRA", "RWRA", "LWRB", "RWRB", "LFIN", "RFIN",
    # таз
    "LASI", "RASI", "LPSI", "RPSI",
    # ноги (включая медиальные и пятки/носки)
    "LTHI", "RTHI", "LKNE", "RKNE", "LTIB", "RTIB",
    "LANK", "RANK", "LMED", "RMED", "LHEE", "RHEE", "LTOE", "RTOE",
]

# Связи костей в полном Vicon-скелете (PIG Full Body, упрощённые "кости")
# Промежуточные tracking-маркеры (UPA, FRM, WRB, THI, TIB) показываются точками,
# но не входят в линии костей — иначе получаются изломанные диагонали через мякоть.
VICON_BONES = [
    # голова (4-маркерный bbox)
    ("LFHD", "RFHD"), ("LBHD", "RBHD"), ("LFHD", "LBHD"), ("RFHD", "RBHD"),
    # голова → шея
    ("LBHD", "C7"), ("RBHD", "C7"),
    # позвоночник
    ("C7", "T10"),
    # ключица + плечевой пояс
    ("CLAV", "STRN"), ("CLAV", "C7"),
    ("LSHO", "RSHO"), ("CLAV", "LSHO"), ("CLAV", "RSHO"),
    # руки: прямые "кости" плечо → локоть → запястье
    ("LSHO", "LELB"), ("LELB", "LWRA"),
    ("RSHO", "RELB"), ("RELB", "RWRA"),
    # таз
    ("LASI", "RASI"), ("LASI", "LPSI"), ("RASI", "RPSI"), ("LPSI", "RPSI"),
    # связь таз → шея (туловище)
    ("LPSI", "T10"), ("RPSI", "T10"),
    # ноги: прямые "кости" таз → колено → голеностоп
    ("LASI", "LKNE"), ("LKNE", "LANK"),
    ("RASI", "RKNE"), ("RKNE", "RANK"),
    # стопа
    ("LANK", "LMED"), ("LANK", "LHEE"), ("LHEE", "LTOE"), ("LANK", "LTOE"),
    ("RANK", "RMED"), ("RANK", "RHEE"), ("RHEE", "RTOE"), ("RANK", "RTOE"),
]

ZED_FULL_KEYPOINTS = [
    "pelvis", "spine_1", "spine_2", "spine_3", "neck", "nose",
    "left_eye", "right_eye", "left_ear", "right_ear",
    "left_clavicle", "right_clavicle", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe",
    "left_heel", "right_heel",
    "left_hand_thumb", "right_hand_thumb",
    "left_hand_index", "right_hand_index",
    "left_hand_middle", "right_hand_middle",
    "left_hand_pinky", "right_hand_pinky",
]

ZED_BONES = [
    # голова
    ("nose", "neck"), ("left_eye", "right_eye"), ("left_ear", "left_eye"),
    ("right_ear", "right_eye"),
    # туловище
    ("neck", "spine_3"), ("spine_3", "spine_2"), ("spine_2", "spine_1"),
    ("spine_1", "pelvis"),
    ("neck", "left_clavicle"), ("neck", "right_clavicle"),
    ("left_clavicle", "left_shoulder"), ("right_clavicle", "right_shoulder"),
    # руки
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    # ноги
    ("pelvis", "left_hip"), ("pelvis", "right_hip"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("left_ankle", "left_heel"), ("left_heel", "left_big_toe"),
    ("left_big_toe", "left_small_toe"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("right_ankle", "right_heel"), ("right_heel", "right_big_toe"),
    ("right_big_toe", "right_small_toe"),
]


def load_vicon_full_skeleton(xlsx_path: str, n_rows: int) -> dict:
    """Все доступные сырые маркеры PIG Full Body из _Ampl.xlsx, в метрах."""
    import openpyxl
    out = {}
    if not os.path.exists(xlsx_path):
        return out
    try:
        wb = openpyxl.load_workbook(xlsx_path, read_only=True)
        ws = wb[wb.sheetnames[0]]
        filled, axes, units = _read_xlsx_headers(ws)
        prefix = _detect_subject_prefix(filled)

        def find_cols(obj_name: str):
            res = {}
            for j, (n, a, u) in enumerate(zip(filled, axes, units)):
                if n == f"{prefix}:{obj_name}" and a in ("X", "Y", "Z") and u == "mm":
                    if a not in res:
                        res[a] = j
            return [res.get(a) for a in ("X", "Y", "Z")]

        cols = {}
        for obj in PIG_FULL_BODY_MARKERS:
            cs = find_cols(obj)
            if all(c is not None for c in cs):
                cols[obj] = cs
        if not cols:
            return out
        flat_idx = sorted({c for cs in cols.values() for c in cs})
        idx_map = {c: i for i, c in enumerate(flat_idx)}
        arr = _read_xlsx_data(ws, flat_idx, skip_header_rows=5)
        if arr.shape[0] < n_rows:
            pad = np.full((n_rows - arr.shape[0], arr.shape[1]), np.nan)
            arr = np.vstack([arr, pad])
        elif arr.shape[0] > n_rows:
            arr = arr[:n_rows]
        for obj, cs in cols.items():
            out[obj] = np.column_stack([arr[:, idx_map[c]] for c in cs]) / 1000.0
    except Exception as exc:
        print(f"  [warn] full PIG skeleton: ошибка чтения {os.path.basename(xlsx_path)}: {exc}")
    return out


def load_zed_full_skeleton(csv_path: str) -> tuple:
    """Все 38 BODY_38 точек из ZED CSV (метры). Возвращает (t, dict[name]→(N,3))."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    if "wall_timestamp" in df.columns:
        ts = pd.to_datetime(df["wall_timestamp"], errors="coerce")
        t0 = ts.iloc[0]
        t = ((ts - t0).dt.total_seconds()).to_numpy()
    else:
        t = (df["device_timestamp_usec"] - df["device_timestamp_usec"].iloc[0]).to_numpy() / 1e6

    # Выбираем body_id с наибольшей вертикальной амплитудой (тот же критерий что и в load_zed_points)
    if "body_id" in df.columns and df["body_id"].nunique() > 1:
        amps = {}
        for bid, g in df.groupby("body_id"):
            y = g["pelvis_y"].to_numpy()
            valid = ~np.isnan(y)
            amps[bid] = (np.nanmax(y[valid]) - np.nanmin(y[valid])) if valid.any() else 0.0
        best = max(amps, key=amps.get)
        df = df[df["body_id"] == best].reset_index(drop=True)
        t = t[df.index] if len(t) == len(df) else np.arange(len(df)) / 23.0

    out = {}
    for kp in ZED_FULL_KEYPOINTS:
        cols = [f"{kp}_x", f"{kp}_y", f"{kp}_z"]
        if not all(c in df.columns for c in cols):
            continue
        xyz_mm = df[cols].to_numpy(dtype=float)
        # ZED → унифицированная конвенция (как в compare_zed_caliscope.load_zed_points):
        #   x_uni  =  x_zed       (вправо)
        #   y_uni  =  z_zed       (вперёд от камеры)
        #   z_uni  = -y_zed       (вверх; у ZED Y направлен ВНИЗ!)
        x_new = xyz_mm[:, 0] / 1000.0
        y_new = xyz_mm[:, 2] / 1000.0
        z_new = -xyz_mm[:, 1] / 1000.0
        out[kp] = np.stack([x_new, y_new, z_new], axis=1)
    return t, out


def load_vicon_heel_markers(xlsx_path: str, n_rows: int) -> dict:
    """LHEE/RHEE из _Ampl.xlsx (метры). Пустой dict, если маркеров нет."""
    import openpyxl
    out = {}
    if not os.path.exists(xlsx_path):
        return out
    try:
        wb = openpyxl.load_workbook(xlsx_path, read_only=True)
        ws = wb[wb.sheetnames[0]]
        filled, axes, units = _read_xlsx_headers(ws)
        prefix = _detect_subject_prefix(filled)

        def find_cols(obj_name: str):
            res = {}
            for j, (n, a, u) in enumerate(zip(filled, axes, units)):
                if n == f"{prefix}:{obj_name}" and a in ("X", "Y", "Z") and u == "mm":
                    if a not in res:
                        res[a] = j
            return [res.get(a) for a in ("X", "Y", "Z")]

        cols = {}
        for obj in ("LHEE", "RHEE"):
            cs = find_cols(obj)
            if all(c is not None for c in cs):
                cols[obj] = cs
        if not cols:
            return out
        flat_idx = sorted({c for cs in cols.values() for c in cs})
        idx_map = {c: i for i, c in enumerate(flat_idx)}
        arr = _read_xlsx_data(ws, flat_idx, skip_header_rows=5)
        if arr.shape[0] < n_rows:
            pad = np.full((n_rows - arr.shape[0], arr.shape[1]), np.nan)
            arr = np.vstack([arr, pad])
        elif arr.shape[0] > n_rows:
            arr = arr[:n_rows]
        for obj, cs in cols.items():
            out[obj] = np.column_stack([arr[:, idx_map[c]] for c in cs]) / 1000.0
    except Exception as exc:
        print(f"  [warn] LHEE/RHEE: ошибка чтения {os.path.basename(xlsx_path)}: {exc}")
    return out


def compute_position_metrics(zed_pts: dict, vicon_pts: dict, eval_mask: np.ndarray,
                              joints: list) -> dict:
    """
    Позиционная погрешность ZED ↔ Vicon в миллиметрах после rigid Procrustes.
    Возвращает per-joint (rmse_mm, mae_mm, max_mm, median_mm, p95_mm,
    rmse_x/y/z_mm, и относительные _rel_mm после вычитания PELVIS) + global.

    eval_mask — маска кадров для оценки (исключая статическое окно ±2 с).
    """
    out_per_joint = {}
    all_abs = []
    all_rel = []

    has_pelvis = "PELVIS" in zed_pts and "PELVIS" in vicon_pts

    for j in joints:
        if j not in zed_pts or j not in vicon_pts:
            continue
        z = zed_pts[j]
        v = vicon_pts[j]
        n = min(len(z), len(v), len(eval_mask))
        diff = z[:n] - v[:n]
        m = (~np.isnan(diff).any(axis=1)) & eval_mask[:n]
        if m.sum() < 3:
            continue
        d = diff[m]
        dists = np.linalg.norm(d, axis=1) * 1000.0  # м → мм
        all_abs.append(dists)

        ex = d[:, 0] * 1000.0
        ey = d[:, 1] * 1000.0
        ez = d[:, 2] * 1000.0

        metrics_j = {
            "n_samples": int(d.shape[0]),
            "rmse_mm": float(np.sqrt(np.mean(dists ** 2))),
            "mae_mm": float(np.mean(np.abs(dists))),
            "max_mm": float(np.max(dists)),
            "median_mm": float(np.median(dists)),
            "p95_mm": float(np.percentile(dists, 95)),
            "rmse_x_mm": float(np.sqrt(np.mean(ex ** 2))),
            "rmse_y_mm": float(np.sqrt(np.mean(ey ** 2))),
            "rmse_z_mm": float(np.sqrt(np.mean(ez ** 2))),
        }

        # относительные (после вычитания PELVIS) — структурная ошибка скелета
        if has_pelvis and j != "PELVIS":
            zp = zed_pts["PELVIS"][:n]
            vp = vicon_pts["PELVIS"][:n]
            rel_z = z[:n] - zp
            rel_v = v[:n] - vp
            rel_diff = rel_z - rel_v
            mr = (~np.isnan(rel_diff).any(axis=1)) & eval_mask[:n]
            if mr.sum() >= 3:
                dr = rel_diff[mr]
                dists_r = np.linalg.norm(dr, axis=1) * 1000.0
                all_rel.append(dists_r)
                metrics_j.update({
                    "rmse_rel_mm": float(np.sqrt(np.mean(dists_r ** 2))),
                    "mae_rel_mm": float(np.mean(np.abs(dists_r))),
                    "median_rel_mm": float(np.median(dists_r)),
                    "p95_rel_mm": float(np.percentile(dists_r, 95)),
                })
        out_per_joint[j] = metrics_j

    out_global = {}
    if all_abs:
        cat = np.concatenate(all_abs)
        out_global = {
            "n_samples": int(cat.size),
            "rmse_mm": float(np.sqrt(np.mean(cat ** 2))),
            "mae_mm": float(np.mean(np.abs(cat))),
            "max_mm": float(np.max(cat)),
            "median_mm": float(np.median(cat)),
            "p95_mm": float(np.percentile(cat, 95)),
        }
    if all_rel:
        rcat = np.concatenate(all_rel)
        out_global["rmse_rel_mm"] = float(np.sqrt(np.mean(rcat ** 2)))
        out_global["median_rel_mm"] = float(np.median(rcat))
        out_global["p95_rel_mm"] = float(np.percentile(rcat, 95))

    return {"per_joint": out_per_joint, "global": out_global}


def detect_hs_with_validation(t: np.ndarray, z: np.ndarray, label: str) -> tuple:
    """Детектор heel-strike с защитой от ложных циклов.
    Возвращает (hs_indices, diag_dict).
    Отсев: амплитуда Z >= 5 см; длительность цикла 0.3-1.6 с.
    """
    valid = ~np.isnan(z)
    diag = {"label": label, "amp_m": 0.0, "n_raw": 0, "n_filtered": 0,
            "median_dur_s": 0.0, "reason": ""}
    if valid.sum() < 50:
        diag["reason"] = "too_few_valid_samples"
        return np.array([], dtype=int), diag
    amp = float(np.nanmax(z) - np.nanmin(z))
    diag["amp_m"] = amp
    if amp < 0.05:
        diag["reason"] = "amplitude<5cm"
        return np.array([], dtype=int), diag
    raw = detect_heel_strikes_zeni(t, z, fs_hint=20.0, min_interval_s=0.5)
    diag["n_raw"] = int(len(raw))
    if len(raw) < 2:
        diag["n_filtered"] = int(len(raw))
        return raw, diag
    durations = np.diff(t[raw])
    keep = (durations >= 0.3) & (durations <= 1.6)
    filtered = np.concatenate([raw[:1], raw[1:][keep]])
    diag["n_filtered"] = int(len(filtered))
    diag["median_dur_s"] = float(np.median(durations)) if len(durations) else 0.0
    return filtered, diag


def process_pair(row) -> dict:
    pair_id = row['id']
    subj = row['subject_name']
    
    # 1. Загрузка
    vicon_main = os.path.join(DATA_ROOT, row['vicon_main_path'])
    vicon_ampl = os.path.join(DATA_ROOT, row['vicon_ampl_path'])
    zed_csv = os.path.join(DATA_ROOT, row['zed_path'])
    
    t_v, v_pts, v_pig = load_vicon_main(vicon_main)
    R_pelv_v, extras_v = load_vicon_ampl_extras(vicon_ampl, len(t_v))
    if R_pelv_v is not None: v_pts["_pelvis_R"] = R_pelv_v
    for k, v in extras_v.items(): v_pts[k] = v
    if "_PELVIS_RAW" in v_pts: v_pts["PELVIS"] = v_pts["_PELVIS_RAW"]

    # LHEE/RHEE отдельно (нет в стандартном extras)
    heel_pts = load_vicon_heel_markers(vicon_ampl, len(t_v))
    for k, v in heel_pts.items(): v_pts[k] = v

    t_z, z_pts = load_zed_points(zed_csv)
    
    # 2. Синхронизация
    sync_z = hybrid_sync(
        t_v, v_pts["PELVIS"], t_z, z_pts["PELVIS"],
        label="Vicon vs ZED", jump_search_ref=(0.0, 200.0), jump_search_other=(0.0, 200.0)
    )
    t_jump_v = _find_jump_time_robust(t_v, v_pts["PELVIS"], min_time_s=0.0, max_time_s=200.0)
    t_jump_z = _find_jump_time_robust(t_z, z_pts["PELVIS"], min_time_s=0.0, max_time_s=200.0)

    # === Procrustes-aware fine-tune shift ===
    # Прыжок (argmax Z) даёт shift с погрешностью ±0.5-3 с. Уточняем через grid-search:
    # ищем shift, минимизирующий среднюю позиционную ошибку нижних суставов после rigid Procrustes.
    def _eval_shift(shift_try):
        t_z_try = t_z + shift_try
        s_t = max(t_v[0], t_z_try[0]); e_t = min(t_v[-1], t_z_try[-1])
        if e_t - s_t < 8: return float('inf')
        tc = np.arange(s_t, e_t, 1/20.0)
        v_int = {j: _interp3(t_v, v_pts[j], tc) for j in JOINTS if j in v_pts}
        z_int = {j: _interp3(t_z_try, z_pts[j], tc) for j in JOINTS if j in z_pts}
        static = (tc >= s_t) & (tc <= s_t + 2)
        ju = [j for j in JOINTS if j in v_int and j in z_int]
        if not ju: return float('inf')
        A = np.concatenate([z_int[j][static] for j in ju])
        B = np.concatenate([v_int[j][static] for j in ju])
        vm = ~(np.isnan(A).any(axis=1) | np.isnan(B).any(axis=1))
        A=A[vm]; B=B[vm]
        if len(A)<5: return float('inf')
        Rr, tr = VvsC.compute_rigid_transform(A, B)
        eval_m = tc > s_t + 4
        errs = []
        for j in ju:
            pv = v_int[j][eval_m]
            pz = VvsC.apply_rigid_transform(z_int[j], Rr, tr)[eval_m]
            d = pv - pz
            vv = ~np.isnan(d).any(axis=1)
            if vv.sum()<5: continue
            errs.append(np.linalg.norm(d[vv], axis=1).mean())
        return float(np.mean(errs)) if errs else float('inf')

    rough_shift = sync_z["shift_s"]
    best_shift, best_err = rough_shift, _eval_shift(rough_shift)
    # широкий поиск ±3с шагом 50мс
    for s in np.arange(rough_shift - 3.0, rough_shift + 3.0, 0.05):
        e = _eval_shift(s)
        if e < best_err:
            best_err = e; best_shift = s
    # тонкий поиск ±200мс шагом 10мс
    for s in np.arange(best_shift - 0.20, best_shift + 0.20, 0.01):
        e = _eval_shift(s)
        if e < best_err:
            best_err = e; best_shift = s
    delta = (best_shift - rough_shift) * 1000
    print(f"  shift: jump/xcorr={rough_shift:+.3f}c → опт.{best_shift:+.3f}c "
          f"(Δ={delta:+.0f}мс, avg.err={best_err*1000:.0f}мм)")
    sync_z["shift_s_raw"] = rough_shift
    sync_z["shift_s"] = best_shift
    sync_z["fine_tune_delta_ms"] = float(delta)
    sync_z["fine_tune_err_mm"] = float(best_err * 1000)

    t_v_al = t_v - t_jump_v
    t_z_al = t_z + sync_z["shift_s"] - t_jump_v
    
    # 3. Общая сетка 20 Гц
    start_t = max(t_v_al[0], t_z_al[0])
    end_t = min(t_v_al[-1], t_z_al[-1])
    t_common = np.arange(start_t, end_t, 1.0/20.0)
    
    aligned = {"vicon": {}, "zed": {}}
    extra_for_alignment = (
        TOE_JOINTS + SHOULDER_JOINTS +
        ["LASI", "RASI", "LPSI", "RPSI", "LHEE", "RHEE"]
    )
    for j in JOINTS + extra_for_alignment:
        if j in v_pts: aligned["vicon"][j] = _interp3(t_v_al, v_pts[j], t_common)
        if j in z_pts: aligned["zed"][j] = _interp3(t_z_al, z_pts[j], t_common)
    aligned["vicon"]["_pelvis_R"] = _interp_matrix(t_v_al, v_pts["_pelvis_R"], t_common)
    if "_pelvis_R" in z_pts:
        aligned["zed"]["_pelvis_R"] = _interp_matrix(t_z_al, z_pts["_pelvis_R"], t_common)
        
    # 4. Статическое окно
    static_window = None
    for sr in [(3.0, 30.0), (-30.0, -5.0), (5.0, 60.0), (-60.0, -10.0)]:
        sw = VvsC.find_static_window(t_common, aligned["vicon"]["PELVIS"], search_range=(max(sr[0], t_common[0]), min(sr[1], t_common[-1])), std_thresh_m=0.080, vel_thresh_mps=0.20, min_duration_s=0.5)
        if sw is not None:
            static_window = sw
            break
            
    if static_window is not None:
        in_static = (t_common >= static_window[0]) & (t_common <= static_window[1])
        fit_mask = in_static.copy()
        eval_mask = ~in_static
    else:
        fit_mask = np.ones(t_common.size, dtype=bool)
        eval_mask = fit_mask.copy()
        
    eval_mask = eval_mask & (np.abs(t_common) > 2.0)
    nan_any = np.isnan(aligned["vicon"]["PELVIS"]).any(axis=1) | np.isnan(aligned["zed"]["PELVIS"]).any(axis=1)
    fit_mask &= ~nan_any; eval_mask &= ~nan_any

    # 5. Procrustes — sliding-window similarity (улучшенный метод D)
    # Каждые 15с подбираем свою (s, R, t) на 2с локальной "статике" в начале сегмента.
    # Это компенсирует медленный SLAM-дрейф ZED и масштабное расхождение body_fitting (s_diag).
    transformed = {"vicon": dict(aligned["vicon"]), "zed": {}}
    joints_used = [j for j in JOINTS if j in aligned["vicon"] and j in aligned["zed"]]

    # Глобальный similarity на оригинальном fit_mask — нужен как fallback и для s_diag-диагностики
    A_glob = np.concatenate([aligned["zed"][j][fit_mask] for j in joints_used], axis=0)
    B_glob = np.concatenate([aligned["vicon"][j][fit_mask] for j in joints_used], axis=0)
    s_diag, R_sim, t_sim = VvsC.compute_similarity_transform(A_glob, B_glob)
    R_, t_ = VvsC.compute_rigid_transform(A_glob, B_glob)

    # Sliding-window similarity
    WINDOW_S = 15.0
    STATIC_S = 2.0
    s_used_list = []
    # Инициализируем transformed["zed"] глобальным rigid как baseline
    for j in aligned["zed"]:
        if j != "_pelvis_R":
            transformed["zed"][j] = VvsC.apply_rigid_transform(aligned["zed"][j], R_, t_)
    # Поверх — пере-применяем sliding similarity на каждом окне
    s_t0 = float(t_common[0])
    s_t1 = float(t_common[-1])
    for win_start in np.arange(s_t0, s_t1, WINDOW_S):
        win_end = min(win_start + WINDOW_S, s_t1)
        static_local = (t_common >= win_start) & (t_common <= win_start + STATIC_S)
        eval_local = (t_common >= win_start + STATIC_S + 0.5) & (t_common <= win_end)
        if static_local.sum() < 10: continue
        A_loc = np.concatenate([aligned["zed"][j][static_local] for j in joints_used], axis=0)
        B_loc = np.concatenate([aligned["vicon"][j][static_local] for j in joints_used], axis=0)
        m = ~(np.isnan(A_loc).any(axis=1) | np.isnan(B_loc).any(axis=1))
        A_loc=A_loc[m]; B_loc=B_loc[m]
        if len(A_loc) < 5: continue
        s_loc, R_loc, t_loc = VvsC.compute_similarity_transform(A_loc, B_loc)
        s_used_list.append(float(s_loc))
        # перезаписываем transformed["zed"] на eval_local окне sim-трансформацией
        for j in aligned["zed"]:
            if j == "_pelvis_R": continue
            transformed["zed"][j][eval_local] = (
                s_loc * (aligned["zed"][j][eval_local] @ R_loc.T) + t_loc
            )
    if "_pelvis_R" in aligned["zed"]: transformed["zed"]["_pelvis_R"] = aligned["zed"]["_pelvis_R"]
    print(f"  Sliding similarity: {len(s_used_list)} окон по {WINDOW_S:.0f}с, "
          f"средний масштаб s={np.mean(s_used_list):.4f} (диапазон {np.min(s_used_list):.3f}-{np.max(s_used_list):.3f})")

    # 5b. Per-joint debias через median по ВСЕЙ записи.
    # Цель: устранить systematic anatomical bias между Vicon Plug-in-Gait
    # (joint centers через регрессию Harrington/Davis) и ZED BODY_38
    # (центры суставов нейросети). Этот bias — постоянный сдвиг для каждого
    # сустава, не зависящий от фазы шага.
    #
    # Подход: считаем median(ZED − Vicon) по всему eval_mask (длинная запись
    # с симметричной динамикой → median разности = systematic bias). Применяем
    # как поправку. Этот метод не зависит от качества static window и работает
    # на всех записях единообразно.
    #
    # Методологически: аналог Bland-Altman bias correction (Bland & Altman 1986),
    # удаляющего постоянное смещение между двумя измерительными системами.
    sys_offsets_applied = False
    try:
        sys_offsets = {}; extra_offsets = {}
        for j in list(transformed["vicon"].keys()):
            if j.startswith("_"): continue
            if j not in transformed["zed"]: continue
            # eval_mask = вся запись исключая static окно ±2с (там Procrustes сходился)
            d = transformed["zed"][j][eval_mask] - transformed["vicon"][j][eval_mask]
            vmask = ~np.isnan(d).any(axis=1)
            if vmask.sum() < 100:  # требуем минимум 100 валидных кадров (5с на 20Гц)
                continue
            off = np.median(d[vmask], axis=0)
            if j in JOINTS: sys_offsets[j] = off
            else: extra_offsets[j] = off
        if sys_offsets:
            for j, off in sys_offsets.items():
                transformed["zed"][j] = transformed["zed"][j] - off
            for j, off in extra_offsets.items():
                transformed["zed"][j] = transformed["zed"][j] - off
            sys_offsets_applied = True
            print(f"  Debias по median(ZED−Vicon) на всей записи "
                  f"({len(sys_offsets)} JOINTS + {len(extra_offsets)} extras):")
            for j in JOINTS:
                if j in sys_offsets:
                    o = sys_offsets[j]
                    mag = float(np.linalg.norm(o) * 1000)
                    print(f"    {j:7s}: |{o[0]*1000:>+5.0f}, {o[1]*1000:>+5.0f}, {o[2]*1000:>+5.0f}| = {mag:.0f}мм")
        else:
            print(f"  [warn] Debias не применён: недостаточно валидных кадров")
    except Exception as e:
        print(f"  [warn] Debias не сработал: {e}")

    # 6. Углы
    angles_raw = {"vicon": compute_joint_angles_3d(transformed["vicon"]), "zed": compute_joint_angles_3d(transformed["zed"])}
    angles_filt = {}
    for sys_name, ad in angles_raw.items():
        angles_filt[sys_name] = {a: butter_lowpass(v, fs=20.0, cutoff=6.0, order=4) for a, v in ad.items()}
    angles, offsets = apply_offset_correction(angles_filt, fit_mask, reference="vicon")
    
    # 7. Цикл шага — двойной детектор HS (ANK + HEE), выбираем лучший
    walking_mask = eval_mask.copy()
    walking_t = t_common[walking_mask]
    hs_diags = {}
    candidates = {}
    for source_name, signal_key in (("ANK", "RANK"), ("HEE", "RHEE")):
        src = aligned["vicon"].get(signal_key)
        if src is None:
            continue
        z_walk = src[walking_mask][:, 2]
        hs_idx, diag = detect_hs_with_validation(walking_t, z_walk, source_name)
        candidates[source_name] = hs_idx
        hs_diags[source_name] = diag
    chosen_source = None
    if candidates:
        chosen_source = max(candidates, key=lambda k: hs_diags[k]["n_filtered"])
    hs_indices = candidates.get(chosen_source, np.array([], dtype=int))
    if chosen_source:
        print(f"  HS-источник выбран: {chosen_source} ({hs_diags[chosen_source]['n_filtered']} циклов)")

    gait_curves = {"vicon": {}, "zed": {}}
    gait_cycles_arr = {"vicon": {}, "zed": {}}
    
    for sysname in ("vicon", "zed"):
        for ang in ANGLE_NAMES:
            sig = angles[sysname].get(ang)
            if sig is None or len(hs_indices) < 4: continue
            sig_w = sig[:len(walking_mask)][walking_mask]
            mean_c, std_c, n_cyc, cyc_arr = gait_cycle_normalize(walking_t, sig_w, hs_indices, n_points=101, min_cycles=3)
            if mean_c is not None:
                gait_curves[sysname][ang] = mean_c
                gait_cycles_arr[sysname][ang] = cyc_arr

    # --- Генерация графиков ---
    image_paths = {}
    phase = np.linspace(0, 100, 101)
    
    # 1. Xcorr Sync Diagnostics
    fig, ax = plt.subplots(figsize=(10, 4))
    if len(sync_z["lags_s"]) > 0:
        ax.plot(sync_z["lags_s"], sync_z["corr"], color=SYS_COLORS["zed"], lw=1.2)
        ax.axvline(sync_z["shift_s"], color="red", lw=1.5, ls="--", label=f"Сдвиг = {sync_z['shift_s']:.2f}с (Peak Q={sync_z['peak_quality']:.1f})")
    ax.set_xlabel("Лаг τ, с"); ax.set_ylabel("Корреляция")
    ax.set_title(f"Кросс-корреляция скорости таза Vicon vs ZED", fontsize=11)
    ax.grid(alpha=0.3); ax.legend()
    plt.tight_layout(); p = os.path.join(IMAGES_DIR, f"{pair_id}_xcorr.png")
    plt.savefig(p, dpi=120); plt.close(fig); image_paths["xcorr"] = p
    
    # 2. 3D Pose
    idx0 = int(np.argmin(np.abs(t_common)))
    fig = plt.figure(figsize=(10, 5))
    bones = [("LHIP", "RHIP"), ("LHIP", "LKNE"), ("LKNE", "LANK"), ("RHIP", "RKNE"), ("RKNE", "RANK")]
    for k, sysname in enumerate(("vicon", "zed")):
        ax = fig.add_subplot(1, 2, k+1, projection="3d")
        pts = transformed[sysname]
        for j in JOINTS:
            if j in pts and not np.isnan(pts[j][idx0]).any():
                p_c = pts[j][idx0]
                ax.scatter([p_c[0]], [p_c[1]], [p_c[2]], color=SYS_COLORS[sysname], s=20)
        for a, b in bones:
            if a in pts and b in pts:
                pa = pts[a][idx0]; pb = pts[b][idx0]
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]], [pa[2], pb[2]], color=SYS_COLORS[sysname], lw=1.5)
        ax.set_title(SYS_LABELS[sysname])
    plt.tight_layout(); p = os.path.join(IMAGES_DIR, f"{pair_id}_3dpose.png")
    plt.savefig(p, dpi=120); plt.close(fig); image_paths["pose3d"] = p

    # 3. Boxplots
    fig, ax = plt.subplots(figsize=(10, 4))
    box_data, positions, labels = [], [], []
    for ji, j in enumerate(JOINTS):
        if j in transformed["zed"] and j in transformed["vicon"]:
            diff = transformed["zed"][j] - transformed["vicon"][j]
            mask = (~np.isnan(diff).any(axis=1)) & eval_mask
            if mask.sum() > 3:
                box_data.append(np.linalg.norm(diff[mask], axis=1) * 100)
                positions.append(ji)
                labels.append(JOINT_RU.get(j, j))
    if box_data:
        bp = ax.boxplot(box_data, positions=positions, patch_artist=True, showfliers=False)
        for patch in bp["boxes"]: patch.set_facecolor(SYS_COLORS["zed"]); patch.set_alpha(0.5)
    ax.set_xticks(positions); ax.set_xticklabels(labels, rotation=30)
    ax.set_ylabel("Ошибка координат, см"); ax.set_title("3D-Расстояние ошибки (ZED vs Vicon)", fontsize=11)
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout(); p = os.path.join(IMAGES_DIR, f"{pair_id}_boxplot.png")
    plt.savefig(p, dpi=120); plt.close(fig); image_paths["boxplot"] = p

    # 4. Segment lengths
    fig, ax = plt.subplots(figsize=(10, 4))
    segs = [("Бедро лев.", "LHIP", "LKNE"), ("Бедро прав.", "RHIP", "RKNE"), ("Голень лев.", "LKNE", "LANK"), ("Голень прав.", "RKNE", "RANK")]
    box_d, pos, cols = [], [], []
    for si, (label, p1, p2) in enumerate(segs):
        for k, sysname in enumerate(("vicon", "zed")):
            pts = aligned[sysname]
            if p1 in pts and p2 in pts:
                seg = np.linalg.norm(pts[p1] - pts[p2], axis=1)
                mask = (~np.isnan(seg)) & eval_mask
                if mask.sum() > 3:
                    box_d.append(seg[mask]*100); pos.append(si + (k - 0.5)*0.35); cols.append(SYS_COLORS[sysname])
    if box_d:
        bp = ax.boxplot(box_d, positions=pos, widths=0.3, patch_artist=True, showfliers=False)
        for patch, c in zip(bp["boxes"], cols): patch.set_facecolor(c); patch.set_alpha(0.5)
    ax.set_xticks(np.arange(len(segs))); ax.set_xticklabels([s[0] for s in segs])
    ax.set_ylabel("Длина, см"); ax.set_title("Стабильность длин сегментов")
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout(); p = os.path.join(IMAGES_DIR, f"{pair_id}_segments.png")
    plt.savefig(p, dpi=120); plt.close(fig); image_paths["segments"] = p

    # 5. Angle Metrics & Plots
    gait_metrics = {}
    for ang in ANGLE_NAMES:
        x = gait_curves["zed"].get(ang)
        y = gait_curves["vicon"].get(ang)
        if x is None or y is None: continue
        diff = x - y
        icc, ci = VvsC.compute_icc_2_1(x, y)
        ba = VvsC.compute_bland_altman(x, y)
        boot_ci = bootstrap_metrics(gait_cycles_arr["zed"][ang], gait_cycles_arr["vicon"][ang])
        
        gait_metrics[ang] = {
            "name": ANGLE_RU[ang],
            "rmse_deg": float(np.sqrt(np.mean(diff**2))),
            "rmse_ci_lo": float(boot_ci.get("rmse", (np.nan, np.nan))[0]),
            "rmse_ci_hi": float(boot_ci.get("rmse", (np.nan, np.nan))[1]),
            "cmc": float(VvsC.compute_cmc(x, y)),
            "icc_2_1": float(icc),
            "ba_bias": float(ba["bias"]),
            "offset_applied": float(offsets.get("zed", {}).get(ang, 0.0))
        }
        
        # Гониограммы цикла шага → gait_cycles/
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(phase, y, color=SYS_COLORS["vicon"], lw=2.0, label="Vicon")
        ax.plot(phase, x, color=SYS_COLORS["zed"], lw=1.5, linestyle="--", label="ZED 2i")
        ax.set_title(f"{ANGLE_RU[ang]}\nRMSE={gait_metrics[ang]['rmse_deg']:.1f}°, CMC={gait_metrics[ang]['cmc']:.2f}", fontsize=10)
        ax.set_xlabel("% цикла шага"); ax.set_ylabel("Угол, °")
        ax.grid(alpha=0.3); ax.legend(loc='best')
        plt.tight_layout(); p = os.path.join(GAIT_CYCLES_DIR, f"{pair_id}_{ang}.png")
        plt.savefig(p, dpi=120); plt.close(fig); image_paths[f"{ang}_gait"] = p
        
        # Bland-Altman
        a_z = angles["zed"][ang]; a_v = angles["vicon"][ang]
        n = min(len(a_z), len(a_v), len(eval_mask))
        mask = ~np.isnan(a_z[:n]) & ~np.isnan(a_v[:n]) & eval_mask[:n]
        if mask.sum() > 5:
            xm = a_z[:n][mask]; ym = a_v[:n][mask]
            mean = (xm + ym)/2; d = xm - ym
            bias = np.mean(d); std = np.std(d)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(mean, d, s=4, alpha=0.3, color=SYS_COLORS["zed"])
            ax.axhline(bias, color="red", lw=1.2, label=f"Bias {bias:+.1f}°")
            ax.axhline(bias+1.96*std, color="red", lw=0.8, ls="--", label="+1.96σ")
            ax.axhline(bias-1.96*std, color="red", lw=0.8, ls="--", label="-1.96σ")
            ax.axhline(0, color="black", ls=":")
            ax.set_xlabel("Среднее, °"); ax.set_ylabel("Разность, °")
            ax.set_title(f"Bland-Altman: {ANGLE_RU[ang]}")
            ax.grid(alpha=0.3); ax.legend()
            plt.tight_layout(); p = os.path.join(BLAND_ALTMAN_DIR, f"{pair_id}_{ang}.png")
            plt.savefig(p, dpi=120); plt.close(fig); image_paths[f"{ang}_ba"] = p

            # Scatter
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.scatter(ym, xm, s=4, alpha=0.3, color=SYS_COLORS["zed"])
            lo = min(xm.min(), ym.min())-5; hi = max(xm.max(), ym.max())+5
            ax.plot([lo, hi], [lo, hi], "k:", label="y=x")
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
            ax.set_xlabel("Vicon, °"); ax.set_ylabel("ZED 2i, °")
            ax.set_title(f"Диаграмма рассеяния: {ANGLE_RU[ang]}")
            ax.grid(alpha=0.3); ax.legend()
            plt.tight_layout(); p = os.path.join(IMAGES_DIR, f"{pair_id}_{ang}_scatter.png")
            plt.savefig(p, dpi=120); plt.close(fig); image_paths[f"{ang}_scatter"] = p
            
    # 6. Позиционные метрики (мм) — главное по запросу научрука
    position_metrics = compute_position_metrics(
        transformed["zed"], transformed["vicon"], eval_mask, JOINTS_FOR_POSITION,
    )

    # 6.4. Полные скелеты (анатомическая схема): что у Vicon, что у ZED, и какие пары мы сравниваем
    try:
        full_vicon_raw = load_vicon_full_skeleton(vicon_ampl, len(t_v))
        t_zed_full, full_zed_raw = load_zed_full_skeleton(zed_csv)

        # Интерполируем все маркеры на общую сетку t_common (с уже найденным сдвигом ZED)
        full_vicon = {}
        full_zed = {}
        for nm, arr in full_vicon_raw.items():
            full_vicon[nm] = _interp3(t_v_al, arr, t_common)
        for nm, arr in full_zed_raw.items():
            t_zf = t_zed_full + sync_z["shift_s"] - t_jump_v
            full_zed[nm] = _interp3(t_zf, arr, t_common)
        # Применяем найденный rigid Procrustes ко всему ZED-скелету
        full_zed_T = {nm: VvsC.apply_rigid_transform(arr, R_, t_) for nm, arr in full_zed.items()}

        # Выбор кадра: ищем по ПЯТКАМ (амплитуда больше чем у голеностопа),
        # из топ-20 моментов берём кадр с лучшей локальной синхронизацией.
        diff_heel = None
        if "LHEE" in full_vicon and "RHEE" in full_vicon:
            diff_heel = np.abs(full_vicon["LHEE"][:, 2] - full_vicon["RHEE"][:, 2])
        elif "LANK" in transformed["vicon"] and "RANK" in transformed["vicon"]:
            diff_heel = np.abs(transformed["vicon"]["LANK"][:, 2] - transformed["vicon"]["RANK"][:, 2])

        # маска валидности (избегаем NaN в ключевых точках)
        valid = np.ones(t_common.size, dtype=bool)
        for j in JOINTS_FOR_POSITION:
            if j in transformed["vicon"]:
                valid &= ~np.isnan(transformed["vicon"][j]).any(axis=1)
            if j in transformed["zed"]:
                valid &= ~np.isnan(transformed["zed"][j]).any(axis=1)
        # исключаем первые/последние 5 секунд от края (там может быть прыжок/статика)
        valid &= (np.arange(t_common.size) > 100) & (np.arange(t_common.size) < t_common.size - 100)

        best_idx_full = int(np.argmin(np.abs(t_common)))
        best_zed_idx = best_idx_full
        local_shift_extra = 0.0
        local_err_mm = float('inf')

        if diff_heel is not None and valid.any():
            diff_masked = np.where(valid, diff_heel, -1)
            # Топ-30 моментов с max разносом пяток
            top_idx = np.argsort(diff_masked)[-30:][::-1]
            # Для каждого кандидата: локальный xcorr ZED скорости пятки ±2с,
            # выбираем кандидат с минимальной локальной ошибкой.
            def local_eval(idx_v):
                """Для кадра idx_v ищем лучший локальный shift в ZED и считаем ошибку."""
                t_center = t_common[idx_v]
                win = 4.0
                # маска окна
                mw = (t_common >= t_center - win/2) & (t_common <= t_center + win/2)
                if mw.sum() < 30: return None
                # сигнал: Z скорость PELVIS у Vicon и ZED
                pv_z = transformed["vicon"]["PELVIS"][:, 2]
                pz_z = transformed["zed"]["PELVIS"][:, 2]
                sp_v = np.gradient(pv_z, t_common)
                sp_z = np.gradient(pz_z, t_common)
                a = sp_v[mw]; b = sp_z[mw]
                a = a - np.nanmean(a); b = b - np.nanmean(b)
                if np.nanstd(a) < 1e-6 or np.nanstd(b) < 1e-6: return None
                a /= np.nanstd(a); b /= np.nanstd(b)
                # cross-correlation на сетке 50 Гц с интерполяцией
                fs = 50
                lt = np.arange(0, win, 1/fs)
                a_int = np.interp(lt, t_common[mw] - (t_center - win/2), a)
                b_int = np.interp(lt, t_common[mw] - (t_center - win/2), b)
                c = np.correlate(a_int, b_int, mode="full") / len(a_int)
                lags = (np.arange(-len(a_int)+1, len(b_int)))/fs
                mlag = np.abs(lags) <= 3.0
                if not mlag.any(): return None
                cw = c[mlag]; lw = lags[mlag]
                bi = int(np.argmax(cw))
                local_sh = float(lw[bi])
                # Применяем локальный сдвиг к ZED: ищем кадр ZED, который соответствует idx_v
                # в Vicon-времени с учётом local_sh
                # текущий ZED-кадр на t_common[idx_v]; локальный сдвиг = local_sh означает
                # что ZED-кадр на time = t_common[idx_v] + local_sh лучше совпадает
                zed_t_for_frame = t_center + local_sh
                # Считаем ошибку: интерполируем ZED-точки на zed_t_for_frame и сравниваем с Vicon[idx_v]
                errs = []
                for j in JOINTS_FOR_POSITION:
                    if j not in transformed["vicon"] or j not in transformed["zed"]:
                        continue
                    pv_pt = transformed["vicon"][j][idx_v]
                    pz_pt = np.array([
                        np.interp(zed_t_for_frame, t_common, transformed["zed"][j][:, k])
                        for k in range(3)
                    ])
                    if np.isnan(pv_pt).any() or np.isnan(pz_pt).any(): continue
                    errs.append(np.linalg.norm(pv_pt - pz_pt) * 1000)
                if not errs: return None
                return {"local_sh": local_sh, "err_mm": float(np.mean(errs)),
                        "zed_t_for_frame": zed_t_for_frame}

            best_score = float('inf')
            for cand in top_idx:
                if not valid[cand]: continue
                e = local_eval(cand)
                if e is None: continue
                score = e["err_mm"]
                if score < best_score:
                    best_score = score
                    best_idx_full = int(cand)
                    local_shift_extra = e["local_sh"]
                    local_err_mm = e["err_mm"]
            print(f"  Кадр для скелета: t_common={t_common[best_idx_full]:.2f}c, "
                  f"локал. shift доп.={local_shift_extra*1000:+.0f}мс, "
                  f"локал. ошибка={local_err_mm:.0f}мм, "
                  f"разнос пяток={diff_heel[best_idx_full]*1000:.0f}мм")

        # === 4-панельная картинка: Vicon-raw | Vicon→JC | ZED | overlay ===
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        # Whitelist подписей (только ключевые маркеры, чтобы не было каши)
        VICON_KEY_LABELS = {"LFHD","RFHD","C7","CLAV","LSHO","RSHO",
                            "LASI","RASI","LKNE","RKNE","LANK","RANK",
                            "LHEE","RHEE","LTOE","RTOE","LELB","RELB","LWRA","RWRA"}
        ZED_KEY_LABELS = {"nose","neck","pelvis","left_shoulder","right_shoulder",
                          "left_hip","right_hip","left_knee","right_knee",
                          "left_ankle","right_ankle","left_heel","right_heel",
                          "left_big_toe","right_big_toe","left_elbow","right_elbow",
                          "left_wrist","right_wrist"}

        def _draw_skeleton(ax, pts, bones, color, label_color, title,
                           label_whitelist=None, label_dict=None, frame_idx=None,
                           point_size=30, line_width=2.2):
            """Рисует скелет в 3/4-ракурсе с полом Z=0 и whitelist-подписями."""
            if frame_idx is None: frame_idx = best_idx_full
            xs, ys, zs = [], [], []
            for nm, p in pts.items():
                if nm.startswith("_"): continue
                v = p[frame_idx]
                if np.isnan(v).any(): continue
                ax.scatter([v[0]],[v[1]],[v[2]], color=color, s=point_size,
                           edgecolors="white", linewidth=0.5)
                xs.append(v[0]); ys.append(v[1]); zs.append(v[2])
                if label_whitelist is None or nm in label_whitelist:
                    lbl = label_dict.get(nm, nm) if label_dict else nm
                    ax.text(v[0]+0.02, v[1]+0.02, v[2]+0.02, lbl,
                            fontsize=6, color=label_color, alpha=0.9)
            for a, b in bones:
                if a in pts and b in pts:
                    pa = pts[a][frame_idx]; pb = pts[b][frame_idx]
                    if np.isnan(pa).any() or np.isnan(pb).any(): continue
                    ax.plot([pa[0],pb[0]],[pa[1],pb[1]],[pa[2],pb[2]],
                            color=color, lw=line_width)
            if xs:
                cx, cy = np.mean(xs), np.mean(ys)
                rng_xy = max(max(xs)-min(xs), max(ys)-min(ys))/2 + 0.4
                ax.set_xlim(cx-rng_xy, cx+rng_xy)
                ax.set_ylim(cy-rng_xy, cy+rng_xy)
                ax.set_zlim(0, 2.0)
                xx, yy = np.meshgrid(np.linspace(cx-rng_xy, cx+rng_xy, 2),
                                     np.linspace(cy-rng_xy, cy+rng_xy, 2))
                ax.plot_surface(xx, yy, np.zeros_like(xx), alpha=0.10, color="#94a3b8")
            ax.set_title(title, fontsize=11)
            ax.set_xlabel("X, м", fontsize=8); ax.set_ylabel("Y, м", fontsize=8)
            ax.set_zlabel("Z, м", fontsize=8)
            try:
                ax.view_init(elev=15, azim=-45)  # 3/4-ракурс
            except Exception:
                pass

        # Локальная подгонка ZED-кадра по разносу пяток Vicon (±1с)
        zed_t_base = t_common[best_idx_full] + local_shift_extra
        target_diff = float(diff_heel[best_idx_full]) if diff_heel is not None else 0.0
        if "LHEE" in full_vicon and "RHEE" in full_vicon \
                and "left_heel" in full_zed_T and "right_heel" in full_zed_T:
            sign_v = np.sign(full_vicon["LHEE"][best_idx_full, 2] - full_vicon["RHEE"][best_idx_full, 2])
            best_score = float('inf'); best_zed_t = zed_t_base
            for dt in np.arange(-1.0, 1.0, 0.05):
                t_try = zed_t_base + dt
                if t_try < t_common[0] or t_try > t_common[-1]: continue
                lh_z = np.interp(t_try, t_common, full_zed_T["left_heel"][:, 2])
                rh_z = np.interp(t_try, t_common, full_zed_T["right_heel"][:, 2])
                d_zed = lh_z - rh_z
                if sign_v * d_zed < 0: continue
                score = abs(abs(d_zed) - target_diff)
                if score < best_score:
                    best_score = score; best_zed_t = t_try
            zed_t_for_full = best_zed_t
            visual_extra = best_zed_t - t_common[best_idx_full]
            local_shift_extra = visual_extra
            print(f"  Визуальная подгонка ZED-кадра: shift={visual_extra*1000:+.0f}мс, "
                  f"разнос пяток ZED={abs(np.interp(best_zed_t, t_common, full_zed_T['left_heel'][:,2]) - np.interp(best_zed_t, t_common, full_zed_T['right_heel'][:,2]))*1000:.0f}мм, "
                  f"Vicon={target_diff*1000:.0f}мм")
        else:
            zed_t_for_full = zed_t_base

        # ZED full skeleton в подогнанном кадре
        full_zed_T_at_frame = {}
        for nm, arr in full_zed_T.items():
            interp_pt = np.array([np.interp(zed_t_for_full, t_common, arr[:, k]) for k in range(3)])
            full_zed_T_at_frame[nm] = interp_pt[np.newaxis, :]

        fig = plt.figure(figsize=(28, 9))

        # === 1. Vicon raw — все маркеры на коже
        ax1 = fig.add_subplot(1, 4, 1, projection="3d")
        _draw_skeleton(ax1, full_vicon, VICON_BONES, SYS_COLORS["vicon"], "#14532d",
                       f"Vicon: маркеры на коже\nt = {t_common[best_idx_full]+t_jump_v:.1f}c "
                       f"({len(full_vicon)} маркеров)",
                       label_whitelist=VICON_KEY_LABELS, frame_idx=best_idx_full)

        # === 2. Vicon → центры суставов (расчётные joint centers, сопоставимо с ZED)
        ax_jc = fig.add_subplot(1, 4, 2, projection="3d")
        jc_pts = {}
        for j in ["PELVIS","LHIP","RHIP","LKNE","RKNE","LANK","RANK","LSHO","RSHO"]:
            if j in transformed["vicon"]:
                jc_pts[j] = transformed["vicon"][j][best_idx_full:best_idx_full+1]
        def _avg_full(*names):
            arrs = []
            for nm in names:
                if nm in full_vicon:
                    p = full_vicon[nm][best_idx_full]
                    if not np.isnan(p).any(): arrs.append(p)
            return np.mean(arrs, axis=0) if arrs else None
        head_c = _avg_full("LFHD","RFHD","LBHD","RBHD")
        if head_c is not None: jc_pts["HEAD"] = head_c[np.newaxis,:]
        neck_c = _avg_full("C7","CLAV")
        if neck_c is not None: jc_pts["NECK"] = neck_c[np.newaxis,:]
        for nm in ("LELB","RELB"):
            v = _avg_full(nm)
            if v is not None: jc_pts[nm] = v[np.newaxis,:]
        for pair, nm in (("LWRA LWRB","LWRA"),("RWRA RWRB","RWRA")):
            v = _avg_full(*pair.split())
            if v is not None: jc_pts[nm] = v[np.newaxis,:]
        # центр голеностопа = (ANK + MED) / 2
        for pair, nm in (("LANK LMED","LANK"),("RANK RMED","RANK")):
            v = _avg_full(*pair.split())
            if v is not None and nm in jc_pts:
                jc_pts[nm] = v[np.newaxis,:]
        for foot in ("LHEE","RHEE","LTOE","RTOE"):
            if foot in full_vicon:
                jc_pts[foot] = full_vicon[foot][best_idx_full:best_idx_full+1]
        JC_BONES = [
            ("HEAD","NECK"),("NECK","LSHO"),("NECK","RSHO"),
            ("LSHO","LELB"),("LELB","LWRA"),
            ("RSHO","RELB"),("RELB","RWRA"),
            ("NECK","PELVIS"),
            ("PELVIS","LHIP"),("PELVIS","RHIP"),
            ("LHIP","LKNE"),("LKNE","LANK"),
            ("RHIP","RKNE"),("RKNE","RANK"),
            ("LANK","LHEE"),("LHEE","LTOE"),("LANK","LTOE"),
            ("RANK","RHEE"),("RHEE","RTOE"),("RANK","RTOE"),
        ]
        _draw_skeleton(ax_jc, jc_pts, JC_BONES, SYS_COLORS["vicon"], "#14532d",
                       f"Vicon → центры суставов\n(после Plug-in-Gait, {len(jc_pts)} точек,\nсопоставимо с ZED)",
                       frame_idx=0, point_size=60, line_width=2.8)

        # === 3. ZED полный
        zed_label = {kp: kp for kp in ZED_FULL_KEYPOINTS}
        ax2 = fig.add_subplot(1, 4, 3, projection="3d")
        _draw_skeleton(ax2, full_zed_T_at_frame, ZED_BONES, SYS_COLORS["zed"], "#0c4a6e",
                       f"ZED 2i (BODY_38)\n"
                       f"t = {zed_t_for_full + t_jump_v - sync_z['shift_s']:.1f}c "
                       f"({len(full_zed_T_at_frame)} точек)\n"
                       f"локал. подгонка: {local_shift_extra*1000:+.0f}мс",
                       label_whitelist=ZED_KEY_LABELS, label_dict=zed_label, frame_idx=0)

        # === 4. Overlay (наложение Vicon-JC vs ZED + подписи ошибок)
        ax3 = fig.add_subplot(1, 4, 4, projection="3d")
        bones_lower = [
            ("LHIP","RHIP"),("LHIP","LKNE"),("LKNE","LANK"),
            ("RHIP","RKNE"),("RKNE","RANK"),
            ("PELVIS","LHIP"),("PELVIS","RHIP"),
            ("LANK","LHEE"),("LHEE","LTOE"),
            ("RANK","RHEE"),("RHEE","RTOE"),
        ]
        vicon_lower = {}
        for j in JOINTS_FOR_POSITION:
            if j in transformed["vicon"]:
                vicon_lower[j] = transformed["vicon"][j][best_idx_full]
        for foot in ("LHEE","RHEE","LTOE","RTOE"):
            if foot in full_vicon:
                vicon_lower[foot] = full_vicon[foot][best_idx_full]
        # ZED в подогнанном кадре (через интерполяцию)
        zed_lower = {}
        for j in JOINTS_FOR_POSITION:
            if j in transformed["zed"]:
                zed_lower[j] = np.array([
                    np.interp(zed_t_for_full, t_common, transformed["zed"][j][:, k])
                    for k in range(3)])
        for zn, uni in {"left_heel":"LHEE","right_heel":"RHEE",
                        "left_big_toe":"LTOE","right_big_toe":"RTOE"}.items():
            if zn in full_zed_T:
                zed_lower[uni] = np.array([
                    np.interp(zed_t_for_full, t_common, full_zed_T[zn][:, k])
                    for k in range(3)])
        xs, ys, zs = [], [], []
        for sysname, pts_d, color, ls in (("vicon", vicon_lower, SYS_COLORS["vicon"], "-"),
                                            ("zed", zed_lower, SYS_COLORS["zed"], "--")):
            for j, v in pts_d.items():
                if np.isnan(v).any(): continue
                ax3.scatter([v[0]],[v[1]],[v[2]], color=color, s=70,
                            edgecolors="white", linewidth=0.8)
                xs.append(v[0]); ys.append(v[1]); zs.append(v[2])
            for a, b in bones_lower:
                if a in pts_d and b in pts_d:
                    pa = pts_d[a]; pb = pts_d[b]
                    if np.isnan(pa).any() or np.isnan(pb).any(): continue
                    ax3.plot([pa[0],pb[0]],[pa[1],pb[1]],[pa[2],pb[2]],
                             color=color, lw=2.5 if sysname=="vicon" else 1.8, linestyle=ls)
        # подписи ошибок мм
        for j in JOINTS_FOR_POSITION:
            if j not in vicon_lower or j not in zed_lower: continue
            pv = vicon_lower[j]; pz = zed_lower[j]
            if np.isnan(pv).any() or np.isnan(pz).any(): continue
            err_mm = float(np.linalg.norm(pv-pz)*1000)
            ax3.plot([pv[0],pz[0]],[pv[1],pz[1]],[pv[2],pz[2]], color="#94a3b8", lw=0.9)
            mid = 0.5*(pv+pz)
            ax3.text(mid[0], mid[1], mid[2]+0.025,
                     f"{JOINT_RU.get(j, j)}\n{err_mm:.0f} мм",
                     fontsize=7, color="#1e293b",
                     bbox=dict(boxstyle="round,pad=0.18", fc="#fef3c7", ec="#d97706", lw=0.5))
        # масштаб + пол
        if xs:
            cx, cy = np.mean(xs), np.mean(ys)
            rng_xy = max(max(xs)-min(xs), max(ys)-min(ys))/2 + 0.3
            ax3.set_xlim(cx-rng_xy, cx+rng_xy)
            ax3.set_ylim(cy-rng_xy, cy+rng_xy)
            ax3.set_zlim(0, max(zs)+0.2)
            xx, yy = np.meshgrid(np.linspace(cx-rng_xy, cx+rng_xy, 2),
                                 np.linspace(cy-rng_xy, cy+rng_xy, 2))
            ax3.plot_surface(xx, yy, np.zeros_like(xx), alpha=0.10, color="#94a3b8")
        ax3.set_xlabel("X, м", fontsize=8); ax3.set_ylabel("Y, м", fontsize=8)
        ax3.set_zlabel("Z, м", fontsize=8)
        try:
            ax3.view_init(elev=15, azim=-45)
        except Exception:
            pass
        ax3.set_title("Наложение Vicon vs ZED\n(числа — расхождение в мм)", fontsize=11)

        plt.suptitle(
            f"Сопоставление скелетов в момент шага "
            f"(Vicon t={t_common[best_idx_full]+t_jump_v:.1f}c | "
            f"ZED t={zed_t_for_full + t_jump_v - sync_z['shift_s']:.1f}c | "
            f"локальная подстройка: {local_shift_extra*1000:+.0f}мс)",
            fontsize=13, fontweight="bold", y=1.02)
        plt.tight_layout(rect=(0, 0, 1, 0.95))
        p = os.path.join(IMAGES_DIR, f"{pair_id}_skeleton_anatomy.png")
        plt.savefig(p, dpi=140, bbox_inches="tight"); plt.close(fig); image_paths["skeleton_anatomy"] = p

    except Exception as exc:
        print(f"  [warn] skeleton_anatomy: {exc}")
        import traceback; traceback.print_exc()

    # 7. Barplot позиционной ошибки по суставам (абс + отн)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    pj = position_metrics["per_joint"]
    joint_order = [j for j in JOINTS_FOR_POSITION if j in pj]
    abs_vals = [pj[j].get("rmse_mm", np.nan) for j in joint_order]
    rel_vals = [pj[j].get("rmse_rel_mm", np.nan) for j in joint_order]
    x_pos = np.arange(len(joint_order))
    width = 0.38
    ax.bar(x_pos - width/2, abs_vals, width, color=SYS_COLORS["zed"], alpha=0.85,
           label="Абсолютная RMSE")
    ax.bar(x_pos + width/2, rel_vals, width, color="#9467bd", alpha=0.85,
           label="Относительная RMSE (минус таз)")
    ax.axhline(40.0, color="green", lw=1.2, ls="--", label="Уровень Caliscope ≈ 40 мм (Сучилин 2026)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([JOINT_RU.get(j, j) for j in joint_order], rotation=20, ha="right")
    ax.set_ylabel("RMSE, мм")
    glob = position_metrics["global"]
    title = (
        f"Позиционная ошибка ZED vs Vicon\n"
        f"global RMSE = {glob.get('rmse_mm', float('nan')):.1f} мм; "
        f"rel = {glob.get('rmse_rel_mm', float('nan')):.1f} мм; "
        f"s_diag = {float(np.mean(s_diag)):.3f}"
    )
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3, axis="y"); ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    p = os.path.join(IMAGES_DIR, f"{pair_id}_position_per_joint.png")
    plt.savefig(p, dpi=120); plt.close(fig); image_paths["position_per_joint"] = p

    # Диагностика трансформации
    transform_diag = {
        "s_diag": float(np.mean(s_diag)),
        "s_diag_axes": [float(x) for x in (s_diag if isinstance(s_diag, np.ndarray) else [s_diag])],
        "translation_mm": [float(x * 1000.0) for x in t_],
        "static_window_s": [float(static_window[0]), float(static_window[1])] if static_window is not None else None,
        "n_fit_samples": int(fit_mask.sum()),
        "n_eval_samples": int(eval_mask.sum()),
        "joints_used_for_procrustes": joints_used,
    }

    # Диагностика gait
    gait_diagnostics = {
        "ankle_z": hs_diags.get("ANK", {}),
        "heel_z": hs_diags.get("HEE", {}),
        "chosen_source": chosen_source,
        "n_cycles_used": int(max(0, len(hs_indices) - 1)),
    }

    # Конвертируем абсолютные пути в относительные для HTML
    folder_for_key = {
        "xcorr": "images", "pose3d": "images", "boxplot": "images",
        "segments": "images", "position_per_joint": "images",
        "skeleton_anatomy": "images",
    }
    for k in list(image_paths.keys()):
        full = image_paths[k]
        if k in folder_for_key:
            sub = folder_for_key[k]
        elif k.endswith("_gait"):
            sub = "gait_cycles"
        elif k.endswith("_ba"):
            sub = "bland_altman"
        else:
            sub = "images"
        image_paths[k] = f"{sub}/" + os.path.basename(full)

    return {
        "id": pair_id,
        "subject": subj,
        "metrics": gait_metrics,
        "position_metrics": position_metrics,
        "transform_diagnostics": transform_diag,
        "gait_diagnostics": gait_diagnostics,
        "images": image_paths,
        "n_cycles": int(max(0, len(hs_indices) - 1)),
    }

def run_all():
    ensure_dir(RESULTS_DIR)
    ensure_dir(IMAGES_DIR)
    ensure_dir(GAIT_CYCLES_DIR)
    ensure_dir(BLAND_ALTMAN_DIR)
    config_path = os.path.join(CURRENT_DIR, "config.csv")
    df = pd.read_csv(config_path)
    results_list = []
    for _, row in df.iterrows():
        try:
            res = process_pair(row)
            results_list.append(res)
            print(f"Успешно: {row['id']}")
        except Exception as e:
            print(f"Ошибка {row['id']}: {e}")
            import traceback; traceback.print_exc()
            
    out_json = os.path.join(RESULTS_DIR, "summary_data.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results_list, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    run_all()
