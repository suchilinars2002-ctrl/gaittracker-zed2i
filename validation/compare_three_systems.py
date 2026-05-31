"""
Тройное сравнение Vicon ↔ Caliscope ↔ ZED 2i для синхронных записей 07.04.2026.
Запуск: recording_3 и recording_4 (испытуемый №2, два прохода).

Vicon — эталон (готовые Modeled Markers + PiG Joint Angles из Vicon Nexus).
Caliscope — multicam-RGB + MediaPipe Holistic.
ZED 2i — RGB-D + BODY_38.

Выход: PNG-графики и CSV-сводки в caliscope_vicon_comparison/results_three_systems/.
DOCX-отчёт собирается отдельно через build_three_systems_report.py.
"""
from __future__ import annotations

import glob
import os
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from scipy.signal import butter, filtfilt

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False

# Импорт методологии
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import VvsC  # noqa: E402
from compare_zed_caliscope import load_zed_points  # noqa: E402


def xcorr_sync(
    t_ref: np.ndarray, sig_ref: np.ndarray,
    t_other: np.ndarray, sig_other: np.ndarray,
    fs_grid: float = 100.0,
    max_shift_s: float = 60.0,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """
    Синхронизация двух временных рядов через кросс-корреляцию.
    Стандартный метод DSP / motion-capture (Pose2Sim, OpenCap).

    Возвращает (shift_s, peak_quality, lags_s, corr):
      shift_s — сдвиг такой, что ref(t) ≈ other(t - shift_s);
      peak_quality — острота пика (max−mean)/std корреляционной функции (>3.0 — чёткий);
      lags_s, corr — для диагностического графика.

    Адаптивно: работает без прыжка, используя сам сигнал ходьбы.
    Подходит для пациентов с ДЦП (любая степень GMFCS), которые не могут прыгать.
    """
    # Общая сетка fs_grid Гц на пересечении интервалов
    t0 = max(t_ref[0], t_other[0])
    t1 = min(t_ref[-1], t_other[-1])
    if t1 - t0 < 5.0:
        return 0.0, 0.0, np.array([]), np.array([])
    grid = np.arange(t0, t1, 1.0 / fs_grid)
    a = np.interp(grid, t_ref, sig_ref)
    b = np.interp(grid, t_other, sig_other)
    # центрируем + нормируем
    a = a - np.mean(a); b = b - np.mean(b)
    sa = np.std(a); sb = np.std(b)
    if sa < 1e-9 or sb < 1e-9:
        return 0.0, 0.0, np.array([]), np.array([])
    a = a / sa; b = b / sb
    # полная кросс-корреляция
    corr = np.correlate(a, b, mode="full") / len(a)
    lags_samples = np.arange(-len(a) + 1, len(b))
    lags_s = lags_samples / fs_grid
    # ограничиваем окно поиска
    mask = np.abs(lags_s) <= max_shift_s
    if not mask.any():
        return 0.0, 0.0, lags_s, corr
    win_corr = corr[mask]; win_lags = lags_s[mask]
    best_idx = int(np.argmax(win_corr))
    shift_s = float(win_lags[best_idx])
    # острота пика
    peak_q = float((win_corr[best_idx] - np.mean(win_corr)) / (np.std(win_corr) + 1e-12))
    return shift_s, peak_q, lags_s, corr


def hybrid_sync(
    t_ref: np.ndarray, pelvis_ref: np.ndarray,
    t_other: np.ndarray, pelvis_other: np.ndarray,
    label: str = "",
    jump_search_ref: Tuple[float, float] = (3.0, 70.0),
    jump_search_other: Tuple[float, float] = (0.0, 30.0),
    max_xcorr_shift_s: float = 90.0,
) -> Dict[str, object]:
    """
    Гибридная адаптивная синхронизация: прыжок + кросс-корреляция, выбор лучшего.

    Стратегия (научно обоснована):
      1) Считаем сдвиг по апексу прыжка (если найден в обоих сигналах).
      2) Считаем сдвиг по кросс-корреляции вертикальной скорости таза.
      3) Если оба метода согласованы (|разница| < 1.0 с) — используем средний (двойная верификация).
      4) Если прыжка нет в одной из систем (например, Vicon recording_3) — используем xcorr.
      5) Если xcorr-пик недостаточно острый (peak_q < 2.0) — флаг ненадёжной синхронизации.

    Адаптивно: работает с прыжком (здоровые) и без (ДЦП), всегда перекрёстно проверено.
    """
    # 1) скорости 3D таза для xcorr
    def speed3d(t, P):
        dt = np.diff(t); dt[dt <= 0] = np.median(dt[dt > 0]) if np.any(dt > 0) else 0.01
        v = np.linalg.norm(np.diff(P, axis=0) / dt[:, None], axis=1)
        v = np.concatenate([v, [v[-1]]])
        return np.where(np.isnan(v), 0.0, v)

    sp_ref = speed3d(t_ref, pelvis_ref)
    sp_other = speed3d(t_other, pelvis_other)

    # 2) xcorr — модуль скорости (инвариант к направлению)
    shift_xc, peak_q, lags_s, corr = xcorr_sync(
        t_ref, sp_ref, t_other, sp_other,
        fs_grid=100.0, max_shift_s=max_xcorr_shift_s,
    )

    # 3) прыжки
    t_peak_ref = _find_jump_time_robust(t_ref, pelvis_ref,
                                         min_time_s=jump_search_ref[0],
                                         max_time_s=jump_search_ref[1])
    t_peak_other = _find_jump_time_robust(t_other, pelvis_other,
                                           min_time_s=jump_search_other[0],
                                           max_time_s=jump_search_other[1])
    # сдвиг по прыжку: ref(t_peak_ref) ≈ other(t_peak_other) → shift = t_peak_ref - t_peak_other
    shift_jump = float(t_peak_ref - t_peak_other)

    # 4) валидация — есть ли прыжок реально (амплитуда выше медианы+10см в окне ±0.5 с от пика)
    def has_real_jump(t, P, t_peak, win=0.5):
        m = (t >= t_peak - win) & (t <= t_peak + win)
        if m.sum() < 3:
            return False
        z = P[:, 2]; med = np.nanmedian(z)
        return (np.nanmax(z[m]) - med) > 0.10        # > 10 см выше медианы

    jump_in_ref = has_real_jump(t_ref, pelvis_ref, t_peak_ref)
    jump_in_other = has_real_jump(t_other, pelvis_other, t_peak_other)

    # 5) выбор финального сдвига
    method = ""
    final_shift = 0.0
    if jump_in_ref and jump_in_other:
        diff = abs(shift_jump - shift_xc)
        if diff < 1.0:
            final_shift = 0.5 * (shift_jump + shift_xc)
            method = f"hybrid: прыжок и xcorr согласованы (diff={diff:.2f} с) → среднее"
        else:
            # прыжок в обоих, но xcorr расходится — оставляем прыжок (он точнее на резком событии)
            final_shift = shift_jump
            method = (f"jump-only: прыжок и xcorr расходятся (diff={diff:.2f} с), "
                      f"берём прыжок как точное событие")
    elif jump_in_ref or jump_in_other:
        # прыжок только в одной системе — xcorr единственный источник
        final_shift = shift_xc
        method = (f"xcorr-only: прыжок есть только в {'ref' if jump_in_ref else 'other'}, "
                  f"использован xcorr (peak_q={peak_q:.2f})")
    else:
        # ни в одной нет прыжка — только xcorr
        final_shift = shift_xc
        method = f"xcorr-only: прыжков нет, использован xcorr (peak_q={peak_q:.2f})"

    if peak_q < 2.0 and "xcorr" in method:
        method += " [WARN: пик xcorr не острый!]"

    return {
        "label": label,
        "shift_s": final_shift,
        "shift_jump_s": shift_jump,
        "shift_xcorr_s": shift_xc,
        "peak_quality": peak_q,
        "lags_s": lags_s,
        "corr": corr,
        "t_peak_ref": t_peak_ref,
        "t_peak_other": t_peak_other,
        "jump_in_ref": jump_in_ref,
        "jump_in_other": jump_in_other,
        "method": method,
    }


def _find_jump_time_robust(
    time: np.ndarray,
    pelvis_xyz: np.ndarray,
    min_time_s: float = 3.0,
    max_time_s: float = 70.0,
) -> float:
    """
    Ищет апекс прыжка таза (максимум вертикали Z) в окне [min_time_s, max_time_s].
    Расширенная версия compare_zed_caliscope._find_jump_time:
      - окно поиска по умолчанию шире (Vicon начинал запись раньше Caliscope/ZED, прыжок может быть на 50+ с);
      - игнорируем первые 3 с (артефакты при старте Vicon Nexus, NaN-выбросы LHJC/RHJC);
      - дополнительно требуем, чтобы пик был хотя бы на 0.05 м выше медианы окна
        (отсекает шумовые узкие выбросы на статичной T-позе).
    """
    z = pelvis_xyz[:, 2]
    mask = (time >= min_time_s) & (time <= max_time_s) & ~np.isnan(z)
    if mask.sum() < 5:
        # fallback на обычное окно
        mask = (time <= 30.0) & ~np.isnan(z)
        if mask.sum() < 3:
            return float(time[0])
    z_win = z[mask]; t_win = time[mask]
    median = float(np.nanmedian(z_win))
    above = z_win - median > 0.05
    if above.any():
        idxs = np.flatnonzero(above)
        # первый «достаточно высокий» кластер — берём максимум в нём (или просто argmax)
        return float(t_win[idxs[int(np.argmax(z_win[idxs]))]])
    return float(t_win[int(np.argmax(z_win))])


# ---------- Пути и константы ----------
BASE = "/Users/suchilin_ars/ДИПЛОМ_МАГИСТРАТУРЫ/070426_cameras_comparison"
VICON_ROOT = os.path.join(BASE, "vicon")
CAL_ROOT = os.path.join(BASE, "caliscope_project", "recordings")
ZED_ROOT = os.path.join(BASE, "zed")
RESULTS = "/Users/suchilin_ars/ДИПЛОМ_МАГИСТРАТУРЫ/caliscope_vicon_comparison/results_three_systems"

RECORDING_MAP: Dict[int, Dict[str, str]] = {
    3: {
        "vicon_main": "N_2_T2_1.xlsx",
        "vicon_ampl": "N_2_T2_1_Ampl.xlsx",
        "subject": "Испытуемый №2 (норма), проход 1, дорожка",
        "duration_min": 7.17,
    },
    4: {
        "vicon_main": "N_2_T2_2.xlsx",
        "vicon_ampl": "N_2_T2_2_Ampl.xlsx",
        "subject": "Испытуемый №2 (норма), проход 2, дорожка",
        "duration_min": 3.27,
    },
}

JOINTS = ["LHIP", "RHIP", "LKNE", "RKNE", "LANK", "RANK", "PELVIS"]
TOE_JOINTS = ["LTOE", "RTOE"]
SHOULDER_JOINTS = ["LSHO", "RSHO"]               # для 3D-расчёта угла бедра
ANGLE_NAMES = ["L_hip", "R_hip", "L_knee", "R_knee", "L_ankle", "R_ankle"]

JOINT_RU = {
    "LHIP": "Тазобедренный (лев.)", "RHIP": "Тазобедренный (прав.)",
    "LKNE": "Коленный (лев.)", "RKNE": "Коленный (прав.)",
    "LANK": "Голеностоп (лев.)", "RANK": "Голеностоп (прав.)",
    "PELVIS": "Таз",
}
ANGLE_RU = {
    "L_hip": "Тазобедренный (левый)", "R_hip": "Тазобедренный (правый)",
    "L_knee": "Коленный (левый)", "R_knee": "Коленный (правый)",
    "L_ankle": "Голеностоп (левый)", "R_ankle": "Голеностоп (правый)",
}
SYS_COLORS = {"vicon": "#2ca02c", "caliscope": "#d62728", "zed": "#1f77b4"}
SYS_LABELS = {"vicon": "Vicon (эталон)", "caliscope": "Caliscope", "zed": "ZED 2i"}


# ============================================================
# Загрузчики Vicon
# ============================================================

def _read_xlsx_headers(ws) -> Tuple[List[Optional[str]], List[Optional[str]], List[Optional[str]]]:
    """Читает первые 5 строк xlsx и возвращает (имена_объектов, оси, единицы) после распространения имён вправо."""
    rows_iter = ws.iter_rows(values_only=True)
    next(rows_iter)            # Trajectories
    next(rows_iter)            # 100 (Hz)
    names_raw = list(next(rows_iter))
    axes = list(next(rows_iter))
    units = list(next(rows_iter))
    filled: List[Optional[str]] = []
    last: Optional[str] = None
    for n in names_raw:
        if n is not None:
            last = n
        filled.append(last)
    return filled, axes, units


def _detect_subject_prefix(filled_names: List[Optional[str]]) -> str:
    for n in filled_names:
        if n and ":" in str(n):
            return str(n).split(":", 1)[0]
    return "Subject"


def _read_xlsx_data(ws, needed_cols: List[int], skip_header_rows: int = 5) -> np.ndarray:
    """Читает все строки данных xlsx-листа, выбирая только нужные колонки. Возвращает (N, len(needed_cols)) с NaN для пустых."""
    rows_iter = ws.iter_rows(values_only=True)
    for _ in range(skip_header_rows):
        next(rows_iter)
    rows = []
    for row in rows_iter:
        rows.append([row[c] if c < len(row) else None for c in needed_cols])
    n = len(rows)
    arr = np.full((n, len(needed_cols)), np.nan)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            if val is None or val == "":
                continue
            try:
                arr[i, j] = float(val)
            except (TypeError, ValueError):
                pass
    return arr


def load_vicon_main(xlsx_path: str) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Читает основной Vicon xlsx (с Modeled Markers и PiG Joint Angles).
    Возвращает: (time_s [100 Гц], points в метрах, pig_angles в градусах X-компонента)
    points: LHIP, RHIP, LKNE, RKNE, LANK, RANK, PELVIS (PELVIS = (LHIP+RHIP)/2)
    pig_angles: L_hip, R_hip, L_knee, R_knee, L_ankle, R_ankle (X = flex/extension)
    """
    wb = openpyxl.load_workbook(xlsx_path, read_only=True)
    ws = wb[wb.sheetnames[0]]
    filled, axes, units = _read_xlsx_headers(ws)
    prefix = _detect_subject_prefix(filled)

    def find_cols(obj_name: str, want_unit: str) -> List[Optional[int]]:
        res: Dict[str, int] = {}
        for j, (n, a, u) in enumerate(zip(filled, axes, units)):
            if n == f"{prefix}:{obj_name}" and a in ("X", "Y", "Z") and u == want_unit:
                if a not in res:                       # первая встреча — позиция, не производная
                    res[a] = j
        return [res.get(a) for a in ("X", "Y", "Z")]

    needed: Dict[str, Tuple[str, List[int]]] = {}
    for obj in ("LHJC", "RHJC", "LKJC", "RKJC", "LAJC", "RAJC", "LSJC", "RSJC"):
        cs = find_cols(obj, "mm")
        if all(c is not None for c in cs):
            needed[obj] = ("xyz_mm", cs)
    for obj in ("LHipAngles", "RHipAngles", "LKneeAngles", "RKneeAngles",
                "LAnkleAngles", "RAnkleAngles"):
        cs = find_cols(obj, "deg")
        if all(c is not None for c in cs):
            needed[obj] = ("xyz_deg", cs)

    flat_idx = sorted({c for _, cs in needed.values() for c in cs})
    if not flat_idx:
        raise RuntimeError(f"Vicon: не найдено ни одной нужной колонки в {xlsx_path}")
    idx_map = {c: i for i, c in enumerate(flat_idx)}
    arr = _read_xlsx_data(ws, flat_idx, skip_header_rows=5)
    n_rows = arr.shape[0]

    points: Dict[str, np.ndarray] = {}
    name_to_unified = {"LHJC": "LHIP", "RHJC": "RHIP", "LKJC": "LKNE",
                       "RKJC": "RKNE", "LAJC": "LANK", "RAJC": "RANK",
                       "LSJC": "LSHO", "RSJC": "RSHO"}
    for obj, (kind, cs) in needed.items():
        if kind != "xyz_mm":
            continue
        xyz = np.column_stack([arr[:, idx_map[c]] for c in cs]) / 1000.0  # mm → м
        points[name_to_unified[obj]] = xyz

    if "LHIP" in points and "RHIP" in points:
        points["PELVIS"] = (points["LHIP"] + points["RHIP"]) / 2.0

    pig_angles: Dict[str, np.ndarray] = {}
    angle_to_unified = {"LHipAngles": "L_hip", "RHipAngles": "R_hip",
                        "LKneeAngles": "L_knee", "RKneeAngles": "R_knee",
                        "LAnkleAngles": "L_ankle", "RAnkleAngles": "R_ankle"}
    for obj, (kind, cs) in needed.items():
        if kind != "xyz_deg":
            continue
        # X компонента PiG-углов — flexion/extension в сагиттальной плоскости таза
        pig_angles[angle_to_unified[obj]] = arr[:, idx_map[cs[0]]]

    time_s = np.arange(n_rows) / 100.0
    return time_s, points, pig_angles


def load_vicon_ampl_extras(xlsx_path: str, n_rows: int) -> Tuple[Optional[np.ndarray], Dict[str, np.ndarray]]:
    """
    Читает _Ampl.xlsx (сырые маркеры Plug-in-Gait) и возвращает:
      _pelvis_R     — (n_rows, 3, 3) ориентация таза через ASIS/PSIS, или None;
      extras        — dict в метрах:
                      LTOE, RTOE (если найдены) — для углов голеностопа;
                      _PELVIS_RAW — midASIS = (LASI+RASI)/2 — стабильный сигнал
                                     для поиска прыжка и статики (не дрожит как
                                     модельные LHJC/RHJC, у которых дискретность
                                     ~1 мм даёт мгновенную скорость 100 мм/с
                                     даже при неподвижном тазе).
    """
    extras: Dict[str, np.ndarray] = {}
    if not os.path.exists(xlsx_path):
        return None, extras
    try:
        wb = openpyxl.load_workbook(xlsx_path, read_only=True)
        ws = wb[wb.sheetnames[0]]
        filled, axes, units = _read_xlsx_headers(ws)
        prefix = _detect_subject_prefix(filled)

        def find_cols(obj_name: str) -> List[Optional[int]]:
            res: Dict[str, int] = {}
            for j, (n, a, u) in enumerate(zip(filled, axes, units)):
                if n == f"{prefix}:{obj_name}" and a in ("X", "Y", "Z") and u == "mm":
                    if a not in res:
                        res[a] = j
            return [res.get(a) for a in ("X", "Y", "Z")]

        cols: Dict[str, List[int]] = {}
        for obj in ("LASI", "RASI", "LPSI", "RPSI", "LTOE", "RTOE"):
            cs = find_cols(obj)
            if all(c is not None for c in cs):
                cols[obj] = cs  # type: ignore[assignment]

        if not cols:
            return None, extras

        flat_idx = sorted({c for cs in cols.values() for c in cs})
        idx_map = {c: i for i, c in enumerate(flat_idx)}
        arr = _read_xlsx_data(ws, flat_idx, skip_header_rows=5)
        if arr.shape[0] < n_rows:
            pad = np.full((n_rows - arr.shape[0], arr.shape[1]), np.nan)
            arr = np.vstack([arr, pad])
        elif arr.shape[0] > n_rows:
            arr = arr[:n_rows]

        def get_xyz(obj: str) -> np.ndarray:
            return np.column_stack([arr[:, idx_map[c]] for c in cols[obj]]) / 1000.0

        if all(o in cols for o in ("LASI", "RASI", "LPSI", "RPSI")):
            LASI = get_xyz("LASI"); RASI = get_xyz("RASI")
            LPSI = get_xyz("LPSI"); RPSI = get_xyz("RPSI")
            _, R_pelv, _, _ = VvsC.build_pelvic_cs(LASI, RASI, LPSI, RPSI)
            # сырой midASIS — стабильный сигнал для синхронизации и статики
            extras["_PELVIS_RAW"] = 0.5 * (LASI + RASI)
        elif "LASI" in cols and "RASI" in cols:
            LASI = get_xyz("LASI"); RASI = get_xyz("RASI")
            extras["_PELVIS_RAW"] = 0.5 * (LASI + RASI)
            R_pelv = None
        else:
            R_pelv = None

        for obj in ("LTOE", "RTOE"):
            if obj in cols:
                extras[obj] = get_xyz(obj)

        return R_pelv, extras
    except Exception as exc:
        print(f"  [warn] _Ampl: ошибка при чтении: {exc}")
        return None, extras


# ============================================================
# Главный pipeline
# ============================================================

def _interp3(t_src: np.ndarray, vals: np.ndarray, t_tgt: np.ndarray) -> np.ndarray:
    return np.column_stack([np.interp(t_tgt, t_src, vals[:, i]) for i in range(3)])


def _interp_matrix(t_src: np.ndarray, R: np.ndarray, t_tgt: np.ndarray) -> np.ndarray:
    """Покомпонентная интерполяция (N,3,3) на новую сетку времени."""
    flat = R.reshape(-1, 9)
    out = np.column_stack([np.interp(t_tgt, t_src, flat[:, i]) for i in range(9)])
    return out.reshape(-1, 3, 3)


def butter_lowpass(signal: np.ndarray, fs: float = 20.0,
                   cutoff: float = 6.0, order: int = 4) -> np.ndarray:
    """
    Двунаправленный фильтр Butterworth по Winter 2009 (стандарт биомеханики ходьбы).
    Применяется к углам перед расчётом метрик. Сохраняет NaN-кадры как NaN.
    """
    if len(signal) < 20:
        return signal
    nyq = 0.5 * fs
    b, a = butter(order, cutoff / nyq, btype="low")
    valid = ~np.isnan(signal)
    if valid.sum() < 20:
        return signal
    # Простой подход: NaN заменим линейной интерполяцией, отфильтруем, NaN-маски вернём
    s_filled = signal.copy()
    if (~valid).any():
        idx = np.arange(len(signal))
        s_filled[~valid] = np.interp(idx[~valid], idx[valid], signal[valid])
    try:
        s_filt = filtfilt(b, a, s_filled, method="gust")
    except Exception:
        return signal
    out = s_filt.copy()
    out[~valid] = np.nan
    return out


def hip_flexion_3d_torso(hip: np.ndarray, knee: np.ndarray,
                         lsho: np.ndarray, rsho: np.ndarray) -> np.ndarray:
    """
    3D-угол бедра БЕЗ pelvic_R: между torso-вектором (тазовой → плечевой осью)
    и thigh-вектором (бедром → коленом). Строго аналогично knee_flexion_3d.

    torso_vec = mid_shoulder − hip       (направлен ВВЕРХ от таза к плечам)
    thigh_vec = knee − hip               (направлен ВНИЗ от таза к колену)

    При прямой стойке угол ≈ 180° (векторы коллинеарны но противоположны).
    При ходьбе — отклонение от 180° = сгибание/разгибание.

    Возвращаем 180° − raw_angle, чтобы при стоянии было ≈ 0°, а при сгибании > 0.

    Преимущество перед hip_flexion_sagittal:
    - Не требует pelvic_R (никакой грубой аппроксимации через плечи).
    - 3D-инвариант (не зависит от СК наблюдателя).
    - Прямо сопоставим между системами с любым качеством локальных СК.

    Это «GA convention» 3D-flexion, используется в Theia3D и Pose2Sim для случая,
    когда нет ASIS/PSIS-маркеров.
    """
    mid_sho = 0.5 * (lsho + rsho)
    torso = mid_sho - hip
    thigh = knee - hip
    raw = VvsC._angle_between(torso, thigh)
    return 180.0 - raw                                       # стояние ≈ 0°, сгибание > 0


def compute_joint_angles_3d(points: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """
    Полностью 3D-инвариантный набор суставных углов: НЕ зависит от pelvic_R.
    Использует только относительные геометрические соотношения между маркерами.

    Это методологически САМОЕ ЧЕСТНОЕ сравнение трёх систем — мы сравниваем
    одни и те же геометрические углы в локальной анатомии субъекта, не
    «накладывая» одну СК на другую.
    """
    angs: Dict[str, np.ndarray] = {}
    if all(k in points for k in ("LHIP", "LKNE", "LANK")):
        angs["L_knee"] = VvsC.knee_flexion_3d(points["LHIP"], points["LKNE"], points["LANK"])
    if all(k in points for k in ("RHIP", "RKNE", "RANK")):
        angs["R_knee"] = VvsC.knee_flexion_3d(points["RHIP"], points["RKNE"], points["RANK"])
    if all(k in points for k in ("LHIP", "LKNE", "LSHO", "RSHO")):
        angs["L_hip"] = hip_flexion_3d_torso(points["LHIP"], points["LKNE"],
                                              points["LSHO"], points["RSHO"])
    if all(k in points for k in ("RHIP", "RKNE", "LSHO", "RSHO")):
        angs["R_hip"] = hip_flexion_3d_torso(points["RHIP"], points["RKNE"],
                                              points["LSHO"], points["RSHO"])
    if all(k in points for k in ("LKNE", "LANK", "LTOE")):
        angs["L_ankle"] = VvsC.ankle_dorsi_plantarflexion(points["LKNE"], points["LANK"], points["LTOE"])
    if all(k in points for k in ("RKNE", "RANK", "RTOE")):
        angs["R_ankle"] = VvsC.ankle_dorsi_plantarflexion(points["RKNE"], points["RANK"], points["RTOE"])
    return angs


def detect_heel_strikes_zeni(
    time: np.ndarray, ankle_z: np.ndarray, fs_hint: float = 20.0,
    min_interval_s: float = 0.4,
) -> np.ndarray:
    """
    Heel-strike детекция по Zeni-протоколу (стандарт биомеханики, J Biomech 2008).
    Локальные минимумы Z голеностопа после Butterworth-сглаживания, с адаптивным
    порогом значимости (минимум должен быть на 1 см ниже медианы окна ±2 с) и
    ограничением минимального интервала (физиологически шаг не короче 0.4 с).

    Подходит для здоровых, беговой дорожки, и ДЦП-пациентов (адаптивные пороги).
    """
    valid = ~np.isnan(ankle_z)
    if valid.sum() < 50:
        return np.array([], dtype=int)
    dt = np.diff(time[valid])
    fs = 1.0 / np.median(dt[dt > 0]) if np.any(dt > 0) else fs_hint
    z = ankle_z.copy()
    z[valid] = butter_lowpass(ankle_z[valid], fs=fs, cutoff=6.0, order=4)

    n = len(z)
    half_win = max(3, int(0.15 * fs))
    min_distance = max(1, int(min_interval_s * fs))
    events = []
    last = -min_distance
    for i in range(half_win, n - half_win):
        if np.isnan(z[i]):
            continue
        seg = z[i - half_win:i + half_win + 1]
        if np.nanargmin(seg) != half_win:
            continue
        wider = z[max(0, i - int(2 * fs)):min(n, i + int(2 * fs))]
        med = np.nanmedian(wider)
        if z[i] >= med - 0.01:                             # < 1 см ниже медианы — не heel
            continue
        if i - last >= min_distance:
            events.append(i)
            last = i
    return np.array(events, dtype=int)


def gait_cycle_normalize(
    time: np.ndarray, signal: np.ndarray, hs_indices: np.ndarray,
    n_points: int = 101, min_cycles: int = 3,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int, Optional[np.ndarray]]:
    """
    Нормировка сигнала по gait-cycle: от heel-strike до heel-strike той же ноги.
    Каждый цикл интерполируется на n_points точек (0-100% gait cycle), затем
    усредняется по всем циклам. Это стандарт биомеханических публикаций
    валидации markerless систем (Theia3D, OpenCap, Pose2Sim, Menolotto 2024).

    Возвращает: (mean_curve, std_curve, n_cycles_used, cycles_array)
      mean_curve, std_curve: (n_points,) усреднённая гониограмма ± SD
      cycles_array: (n_cycles, n_points) — все индивидуальные циклы для bootstrap CI
    """
    if len(hs_indices) < min_cycles + 1:
        return None, None, 0, None
    cycles = []
    for k in range(len(hs_indices) - 1):
        i0 = hs_indices[k]; i1 = hs_indices[k + 1]
        if i1 - i0 < 5:
            continue
        seg_t = time[i0:i1 + 1]
        seg_v = signal[i0:i1 + 1]
        valid = ~np.isnan(seg_v)
        if valid.sum() < 5:
            continue
        phase_src = (seg_t[valid] - seg_t[0]) / max(seg_t[-1] - seg_t[0], 1e-6) * 100.0
        phase_tgt = np.linspace(0, 100, n_points)
        cycle_norm = np.interp(phase_tgt, phase_src, seg_v[valid])
        cycles.append(cycle_norm)
    if len(cycles) < min_cycles:
        return None, None, len(cycles), None
    arr = np.array(cycles)
    return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0), arr.shape[0], arr


def bootstrap_metrics(
    cycles_a: np.ndarray, cycles_b: np.ndarray,
    n_boot: int = 1000, seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """
    Bootstrap 95% CI для метрик согласия двух систем на gait-cycle уровне.
    На каждой итерации случайно выбираем N циклов с заменой из каждого набора,
    усредняем, считаем метрики. Возвращаем 2.5% и 97.5% перцентили.

    Закрывает главную методологическую брешь n=1 (одна запись) — bootstrap
    оценивает надёжность метрик на основе вариативности между циклами.
    Стандарт для проверки CMC/ICC/RMSE при малой выборке (Bates 2019,
    Lake et al. 2018, McGinley 2009).

    Возвращает {"rmse": (lo, hi), "cmc": (lo, hi), "icc": (lo, hi)} в градусах/единицах.
    """
    rng = np.random.default_rng(seed)
    n_a = len(cycles_a); n_b = len(cycles_b)
    if n_a < 3 or n_b < 3:
        return {}
    rmses, cmcs, iccs = [], [], []
    for _ in range(n_boot):
        idx_a = rng.integers(0, n_a, size=n_a)
        idx_b = rng.integers(0, n_b, size=n_b)
        mean_a = np.nanmean(cycles_a[idx_a], axis=0)
        mean_b = np.nanmean(cycles_b[idx_b], axis=0)
        diff = mean_a - mean_b
        rmses.append(np.sqrt(np.mean(diff ** 2)))
        cmcs.append(VvsC.compute_cmc(mean_a, mean_b))
        try:
            icc, _ = VvsC.compute_icc_2_1(mean_a, mean_b)
            iccs.append(icc)
        except Exception:
            iccs.append(np.nan)
    rmses = np.array(rmses); cmcs = np.array(cmcs); iccs = np.array(iccs)
    return {
        "rmse": (float(np.nanpercentile(rmses, 2.5)), float(np.nanpercentile(rmses, 97.5))),
        "cmc":  (float(np.nanpercentile(cmcs, 2.5)),  float(np.nanpercentile(cmcs, 97.5))),
        "icc":  (float(np.nanpercentile(iccs, 2.5)),  float(np.nanpercentile(iccs, 97.5))),
    }


def apply_offset_correction(
    angles: Dict[str, Dict[str, np.ndarray]],
    static_mask: np.ndarray,
    reference: str = "vicon",
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, Dict[str, float]]]:
    """
    Анатомическая коррекция смещения (offset correction по Menolotto 2024 / Theia3D-протоколу).
    Для каждого угла на ОДНОМ статическом окне считаем средний bias между test и reference,
    вычитаем его из всей записи test. Это эмулирует калибровку по T-позе и убирает фантомные
    градусы, появляющиеся из-за разной анатомической привязки landmarks.

    Возвращает:
      angles_corrected — те же системы, но test-системы со скорректированными углами
      offsets          — словарь применённых offset'ов в градусах (для отчёта)
    """
    out: Dict[str, Dict[str, np.ndarray]] = {reference: dict(angles[reference])}
    offsets: Dict[str, Dict[str, float]] = {}
    for sys_name, ang_dict in angles.items():
        if sys_name == reference:
            continue
        out[sys_name] = {}
        offsets[sys_name] = {}
        for ang_name, vals in ang_dict.items():
            ref_vals = angles[reference].get(ang_name)
            if ref_vals is None:
                out[sys_name][ang_name] = vals
                continue
            n = min(len(vals), len(ref_vals), len(static_mask))
            x = vals[:n]; y = ref_vals[:n]; m = static_mask[:n]
            valid = m & (~np.isnan(x)) & (~np.isnan(y))
            if valid.sum() < 3:
                out[sys_name][ang_name] = vals
                offsets[sys_name][ang_name] = float("nan")
                continue
            offset = float(np.mean(x[valid] - y[valid]))
            out[sys_name][ang_name] = vals - offset
            offsets[sys_name][ang_name] = offset
    return out, offsets


def compute_three_systems_metrics(rec_idx: int) -> Dict[str, object]:
    info = RECORDING_MAP[rec_idx]
    print(f"\n=== recording_{rec_idx} | {info['subject']} ===")

    print(f"  [Vicon] {info['vicon_main']} (≈{info['duration_min']:.2f} мин)…")
    t_v, v_pts, v_pig = load_vicon_main(os.path.join(VICON_ROOT, info["vicon_main"]))

    print(f"  [Vicon-Ampl] pelvic CS + TOE + сырой midASIS из {info['vicon_ampl']}…")
    R_pelv_v, extras_v = load_vicon_ampl_extras(
        os.path.join(VICON_ROOT, info["vicon_ampl"]), len(t_v))
    if R_pelv_v is not None:
        v_pts["_pelvis_R"] = R_pelv_v
    for k, v in extras_v.items():
        v_pts[k] = v       # LTOE / RTOE / _PELVIS_RAW из сырых Vicon-маркеров

    # Если есть сырой midASIS — переопределим PELVIS на него для стабильности.
    # Модельная midHJC = (LHJC+RHJC)/2 имеет дискретность ~1 мм → мгновенная скорость
    # 100 мм/с при стоянии, что ломает поиск статики. Сырой midASIS гладкий.
    if "_PELVIS_RAW" in v_pts:
        v_pts["PELVIS"] = v_pts["_PELVIS_RAW"]
        print(f"    → PELVIS Vicon переопределён на сырой midASIS (стабильнее)")

    print(f"  [Caliscope] recording_{rec_idx}…")
    cal_csv = os.path.join(CAL_ROOT, f"recording_{rec_idx}",
                           "SIMPLE_HOLISTIC", "xyz_SIMPLE_HOLISTIC_labelled.csv")
    t_c, c_pts = VvsC.load_caliscope_points_with_pelvis(cal_csv, fs=20.0)
    t_c = t_c - t_c[0]                                                # отнормируем к 0

    print(f"  [ZED] recording_{rec_idx}…")
    zed_csvs = sorted(glob.glob(os.path.join(ZED_ROOT, f"recording_{rec_idx}_*.csv")))
    if not zed_csvs:
        raise RuntimeError(f"ZED: не найден recording_{rec_idx}_*.csv в {ZED_ROOT}")
    t_z, z_pts = load_zed_points(zed_csvs[0])

    # === Адаптивная гибридная синхронизация (прыжок + xcorr) ===
    # Caliscope-эталон для синхронизации (всегда есть прыжок и ходьба, низкий шум).
    # Для каждой пары (Vicon, ZED) с Caliscope считаем гибридный сдвиг.
    # Метод научно обоснован: согласует два независимых способа синхронизации,
    # работает на здоровых (с прыжком) и пациентах с ДЦП (без прыжка).
    print("  --- Адаптивная синхронизация ---")

    sync_v = hybrid_sync(
        t_c, c_pts["PELVIS"], t_v, v_pts["PELVIS"],
        label="Vicon vs Caliscope",
        jump_search_ref=(0.0, 30.0),                    # Caliscope всегда имеет прыжок в начале
        jump_search_other=(0.0, 200.0),                 # Vicon — широкое окно
    )
    sync_z = hybrid_sync(
        t_c, c_pts["PELVIS"], t_z, z_pts["PELVIS"],
        label="ZED vs Caliscope",
        jump_search_ref=(0.0, 30.0),
        jump_search_other=(0.0, 30.0),
    )
    print(f"  Vicon синхронизация: shift={sync_v['shift_s']:.2f} с | "
          f"jump={sync_v['shift_jump_s']:.2f} | xcorr={sync_v['shift_xcorr_s']:.2f} "
          f"| peak_q={sync_v['peak_quality']:.2f}")
    print(f"    метод: {sync_v['method']}")
    print(f"  ZED синхронизация:   shift={sync_z['shift_s']:.2f} с | "
          f"jump={sync_z['shift_jump_s']:.2f} | xcorr={sync_z['shift_xcorr_s']:.2f} "
          f"| peak_q={sync_z['peak_quality']:.2f}")
    print(f"    метод: {sync_z['method']}")

    # ref = Caliscope, центрируем по прыжку Caliscope: t_c_al = t_c - t_peak_c.
    # xcorr_sync вернул shift такое, что ref(t) ≈ other(t − shift). Это значит,
    # чтобы перевести other-time в ref-frame, надо: other_time_in_ref = other_time + shift.
    # Тогда: t_other_aligned = (t_other + shift) − t_peak_c.
    t_jump_c = _find_jump_time_robust(t_c, c_pts["PELVIS"], min_time_s=0.0, max_time_s=30.0)
    t_c_al = t_c - t_jump_c
    t_v_al = t_v + sync_v["shift_s"] - t_jump_c
    t_z_al = t_z + sync_z["shift_s"] - t_jump_c
    # для совместимости с прежними структурами вывода
    t_jump_v = t_jump_c - sync_v["shift_s"]                    # пик прыжка в Vicon-time
    t_jump_z = t_jump_c - sync_z["shift_s"]                    # пик прыжка в ZED-time

    # === Общая сетка = Caliscope (20 Гц равномерная) ===
    start_t = max(t_v_al[0], t_c_al[0], t_z_al[0])
    end_t = min(t_v_al[-1], t_c_al[-1], t_z_al[-1])
    mask_c_in = (t_c_al >= start_t) & (t_c_al <= end_t)
    t_common = t_c_al[mask_c_in]
    if t_common.size < 5:
        raise RuntimeError("Слишком короткое пересечение временных интервалов")

    # === Интерполяция трёх систем на t_common ===
    aligned: Dict[str, Dict[str, np.ndarray]] = {"vicon": {}, "caliscope": {}, "zed": {}}

    all_joints = JOINTS + TOE_JOINTS + SHOULDER_JOINTS
    for j in all_joints:
        if j in v_pts:
            aligned["vicon"][j] = _interp3(t_v_al, v_pts[j], t_common)
        if j in c_pts:
            aligned["caliscope"][j] = c_pts[j][mask_c_in]
        if j in z_pts:
            aligned["zed"][j] = _interp3(t_z_al, z_pts[j], t_common)

    if "_pelvis_R" in v_pts:
        aligned["vicon"]["_pelvis_R"] = _interp_matrix(t_v_al, v_pts["_pelvis_R"], t_common)
    if "_pelvis_R" in c_pts:
        aligned["caliscope"]["_pelvis_R"] = c_pts["_pelvis_R"][mask_c_in]
    if "_pelvis_R" in z_pts:
        aligned["zed"]["_pelvis_R"] = _interp_matrix(t_z_al, z_pts["_pelvis_R"], t_common)

    # === Vicon PiG-углы интерполируем тоже на t_common ===
    vicon_pig_aligned: Dict[str, np.ndarray] = {}
    for name, vals in v_pig.items():
        vicon_pig_aligned[name] = np.interp(t_common, t_v_al, vals)

    # === Статическое окно (по Vicon-тазу) ===
    # Стратегия: сначала ищем ПОСЛЕ прыжка (испытуемый встал в статичную позу),
    # затем ДО прыжка с большим отступом. Базовый search_range (-3, -0.3) часто
    # попадает прямо в фазу прыжка — пропускаем.
    # Если строгие пороги (std<3 см, vel<5 см/с) не дают результата (например,
    # испытуемый медленно ходит по дорожке всю запись), пробуем ослабленные пороги
    # (std<8 см, vel<20 см/с) — это даёт «квази-статику», лучше чем full_record_fallback.
    static_window = None
    used_relaxed = False
    ranges = [(3.0, 30.0), (-30.0, -5.0), (5.0, 60.0), (-60.0, -10.0)]
    threshold_levels = [
        ("strict", dict(std_thresh_m=0.030, vel_thresh_mps=0.05, min_duration_s=0.5)),
        ("relaxed", dict(std_thresh_m=0.080, vel_thresh_mps=0.20, min_duration_s=0.5)),
    ]
    for level_name, params in threshold_levels:
        for sr in ranges:
            t0_lim = max(sr[0], float(t_common[0]))
            t1_lim = min(sr[1], float(t_common[-1]))
            if t1_lim <= t0_lim + 0.5:
                continue
            sw = VvsC.find_static_window(
                t_common, aligned["vicon"]["PELVIS"],
                search_range=(t0_lim, t1_lim),
                **params,
            )
            if sw is not None:
                static_window = sw
                used_relaxed = level_name == "relaxed"
                print(f"  статическое окно [{level_name}] в диапазоне {sr}: {sw}")
                break
        if static_window is not None:
            break
    align_mode = VvsC.classify_alignment_mode(static_window)
    if used_relaxed:
        align_mode = "rigid_static_relaxed"
    if static_window is None:
        print(f"  статическое окно не найдено ни в одном диапазоне ({align_mode})")

    if static_window is not None and align_mode != "full_record_fallback":
        in_static = (t_common >= static_window[0]) & (t_common <= static_window[1])
        fit_mask = in_static.copy()
        eval_mask = ~in_static
    else:
        fit_mask = np.ones(t_common.size, dtype=bool)
        eval_mask = fit_mask.copy()

    # NaN-маска по всем суставам трёх систем
    nan_any = np.zeros(t_common.size, dtype=bool)
    for sys_name, pts in aligned.items():
        for j in JOINTS:
            if j in pts:
                nan_any |= np.isnan(pts[j]).any(axis=1)
    valid_mask = ~nan_any
    fit_mask &= valid_mask
    eval_mask &= valid_mask
    if fit_mask.sum() < 5:
        print(f"  [warn] fit_mask = {fit_mask.sum()} кадров — fallback на eval_mask")
        fit_mask = valid_mask.copy()
        eval_mask = valid_mask.copy()
        align_mode = "full_record_fallback"

    # === Procrustes: Caliscope → Vicon, ZED → Vicon (+ scale correction) ===
    # Применяем (а) жёсткий Procrustes (rotation + translation) для координатных метрик,
    # (б) scale correction (масштаб длин сегментов) — известная проблема ZED body fitting,
    # которая фиксирует длины сегментов по первому кадру и переносит ошибку на всю запись
    # (Stereolabs Body Tracking docs). Scale corr даёт более честные RMSE.
    transformed: Dict[str, Dict[str, np.ndarray]] = {"vicon": dict(aligned["vicon"])}
    transformed_scaled: Dict[str, Dict[str, np.ndarray]] = {"vicon": dict(aligned["vicon"])}
    transforms: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    for src in ("caliscope", "zed"):
        joints_used = [j for j in JOINTS
                       if j in aligned["vicon"] and j in aligned[src]]
        A = np.concatenate([aligned[src][j][fit_mask] for j in joints_used], axis=0)
        B = np.concatenate([aligned["vicon"][j][fit_mask] for j in joints_used], axis=0)
        s_diag, R_sim, t_sim = VvsC.compute_similarity_transform(A, B)
        R_, t_ = VvsC.compute_rigid_transform(A, B)
        transforms[src] = (R_, t_, s_diag)
        print(f"  Procrustes {src}→vicon: s_diag={s_diag:.3f}, fit-точек={A.shape[0]}")
        transformed[src] = {}
        transformed_scaled[src] = {}
        for j in all_joints:
            if j in aligned[src]:
                transformed[src][j] = VvsC.apply_rigid_transform(aligned[src][j], R_, t_)
                # scale-corrected: применяем similarity (s, R, t) — масштаб подгоняется
                transformed_scaled[src][j] = VvsC.apply_similarity_transform(
                    aligned[src][j], s_diag, R_sim, t_sim)
        # ВАЖНО: каждая система использует свою СОБСТВЕННУЮ pelvic_R для расчёта углов.
        # Hip_flexion_sagittal — анатомический угол: проекция вектора бедра на
        # сагиттальную плоскость таза, измеренную в локальной СК этой системы.
        # У Vicon — настоящая pelvic frame (ASIS/PSIS). У Caliscope/ZED — построенная
        # из их собственных landmarks (плечи, нос, бёдра). Каждая система видит
        # «свою» сагиттальную плоскость, и угол bedра от неё — внутренняя
        # анатомическая характеристика. Сравнение этих углов — методологически
        # корректное (как в публикациях Menolotto 2024, Pose2Sim, OpenCap).
        # Применение Vicon-pelvic_R к Caliscope/ZED данным не имеет смысла, т.к.
        # Vicon-pelvic_R — это направления В МИРОВОЙ СК Vicon, а не в локальных
        # системах Caliscope/ZED.
        if "_pelvis_R" in aligned[src]:
            transformed[src]["_pelvis_R"] = aligned[src]["_pelvis_R"]
            transformed_scaled[src]["_pelvis_R"] = aligned[src]["_pelvis_R"]

    # === Метрики координат на eval_mask ===
    pos_metrics: Dict[Tuple[str, str], Dict[str, Dict[str, float]]] = {}
    pairs_pos = [("caliscope", "vicon"), ("zed", "vicon"), ("caliscope", "zed")]
    for src, ref in pairs_pos:
        pos_metrics[(src, ref)] = {}
        all_d: List[float] = []
        for j in JOINTS:
            if j not in transformed.get(src, {}) or j not in transformed[ref]:
                continue
            diff = transformed[src][j] - transformed[ref][j]
            mask = (~np.isnan(diff).any(axis=1)) & eval_mask
            if mask.sum() < 3:
                continue
            d = np.linalg.norm(diff[mask], axis=1)
            all_d.extend(d.tolist())
            pos_metrics[(src, ref)][j] = {
                "n": int(mask.sum()),
                "rmse_m": float(np.sqrt(np.mean(d ** 2))),
                "mae_m": float(np.mean(d)),
                "max_m": float(np.max(d)),
                "median_m": float(np.median(d)),
            }
        if all_d:
            arr = np.array(all_d)
            pos_metrics[(src, ref)]["ВСЕ"] = {
                "n": int(arr.size),
                "rmse_m": float(np.sqrt(np.mean(arr ** 2))),
                "mae_m": float(np.mean(arr)),
                "max_m": float(np.max(arr)),
                "median_m": float(np.median(arr)),
            }

    # === Углы — ОДИНАКОВАЯ ФОРМУЛА ДЛЯ ВСЕХ СИСТЕМ + Butterworth + offset correction ===
    # Все три системы пропускаем через VvsC.compute_joint_angles, используя
    # ОДНУ pelvic_R (от Vicon, по ASIS/PSIS — самая точная). Это устраняет
    # «фантомные градусы» из-за несовпадения локальных систем координат.
    #
    # Затем применяем:
    #   1) Butterworth 4-го порядка, 6 Hz, двунаправленный (Winter 2009) —
    #      убирает шум markerless систем перед расчётом метрик.
    #   2) Anatomical offset correction (Menolotto 2024, Theia3D-протокол):
    #      на статическом окне меряем средний bias и вычитаем — это эмулирует
    #      T-pose калибровку и убирает разницу анатомических определений.
    # ИСПОЛЬЗУЕМ 3D-ИНВАРИАНТНЫЕ УГЛЫ (compute_joint_angles_3d): не зависят от pelvic_R,
    # сравнимы между системами с любым качеством локальных СК. Это самая честная
    # методика для валидации markerless систем (Theia3D, Pose2Sim, OpenCap).
    angles_raw: Dict[str, Dict[str, np.ndarray]] = {
        "vicon": compute_joint_angles_3d(transformed["vicon"]),
        "caliscope": compute_joint_angles_3d(transformed["caliscope"]),
        "zed": compute_joint_angles_3d(transformed["zed"]),
    }

    # Butterworth-фильтр (sample rate = 20 Гц, общая сетка)
    angles_filt: Dict[str, Dict[str, np.ndarray]] = {}
    for sys_name, ad in angles_raw.items():
        angles_filt[sys_name] = {a: butter_lowpass(v, fs=20.0, cutoff=6.0, order=4)
                                 for a, v in ad.items()}

    # Offset correction по статическому окну (или fit_mask = первые секунды записи)
    offsets_applied: Dict[str, Dict[str, float]] = {}
    angles, offsets_applied = apply_offset_correction(angles_filt, fit_mask, reference="vicon")
    pig_angles_aligned = vicon_pig_aligned  # сохраняем для контроля (не для метрик)

    # === Маска для метрик: исключаем фазу прыжка ===
    jump_window_s = 2.0
    not_jump = np.abs(t_common) > jump_window_s
    eval_mask = eval_mask & not_jump
    print(f"  кадров для метрик: {int(eval_mask.sum())} (исключён прыжок ±{jump_window_s} с)")

    # === Heel-strike детекция и нормировка по gait-cycle ===
    # Стандарт литературы: метрики на нормированных гониограммах (101 точка, 5+ циклов),
    # что РЕЗКО снижает шум и делает RMSE сопоставимым с публикациями
    # (Theia3D, OpenCap, Pose2Sim, Menolotto 2024). Тут — Vicon-голеностопы как опора
    # для разрезания записи на циклы (Vicon — наиболее точный детектор контакта),
    # затем все три системы режутся ТЕМИ ЖЕ индексами для согласованной фазы.
    print("  --- Gait-cycle нормировка ---")
    walking_mask = eval_mask.copy()
    walking_t = t_common[walking_mask]
    walking_signals = {}
    for sysname in ("vicon", "caliscope", "zed"):
        walking_signals[sysname] = {ang: angles[sysname].get(ang, np.array([]))[:len(walking_mask)][walking_mask]
                                     for ang in ANGLE_NAMES if ang in angles.get(sysname, {})}

    # heel-strikes по Vicon-RANK (Vicon — эталон, его heel-strikes — opora)
    rank_z_v = aligned["vicon"].get("RANK")
    if rank_z_v is not None:
        rank_z_walking = rank_z_v[:len(walking_mask)][walking_mask][:, 2]
        hs_indices = detect_heel_strikes_zeni(walking_t, rank_z_walking,
                                              fs_hint=20.0, min_interval_s=0.4)
        print(f"  Найдено {len(hs_indices)} heel-strikes по Vicon-RANK Z")
    else:
        hs_indices = np.array([], dtype=int)
        print("  Vicon-RANK недоступен — нормировка невозможна")

    # gait-cycle нормированные кривые + индивидуальные циклы (для bootstrap CI)
    gait_curves: Dict[str, Dict[str, np.ndarray]] = {}
    gait_cycles_arr: Dict[str, Dict[str, np.ndarray]] = {}        # все циклы для bootstrap
    gait_n_cycles: Dict[str, int] = {}
    for sysname in ("vicon", "caliscope", "zed"):
        gait_curves[sysname] = {}
        gait_cycles_arr[sysname] = {}
        for ang in ANGLE_NAMES:
            sig = walking_signals[sysname].get(ang)
            if sig is None or len(sig) < 50 or len(hs_indices) < 4:
                continue
            mean_c, std_c, n_cyc, cyc_arr = gait_cycle_normalize(
                walking_t, sig, hs_indices, n_points=101, min_cycles=3)
            if mean_c is not None:
                gait_curves[sysname][ang] = mean_c
                gait_cycles_arr[sysname][ang] = cyc_arr
                gait_n_cycles[sysname] = n_cyc
    if gait_curves.get("vicon"):
        print(f"  Усреднено по {gait_n_cycles.get('vicon', 0)} циклам Vicon")

    # === GAIT-CYCLE метрики (главные для ВКР, сопоставимы с литературой) ===
    # Метрики на усреднённой кривой + bootstrap 95% CI на циклах (n=1000 resample)
    # Bootstrap закрывает методологическую брешь малой выборки (n=1 испытуемый),
    # давая статистически обоснованные доверительные интервалы.
    gait_metrics: Dict[Tuple[str, str], Dict[str, Dict[str, float]]] = {}
    for src, ref in pairs_pos:
        gait_metrics[(src, ref)] = {}
        for ang in ANGLE_NAMES:
            x = gait_curves.get(src, {}).get(ang)
            y = gait_curves.get(ref, {}).get(ang)
            if x is None or y is None or len(x) != len(y):
                continue
            diff = x - y
            rmse = float(np.sqrt(np.mean(diff ** 2)))
            mae = float(np.mean(np.abs(diff)))
            bias = float(np.mean(diff))
            icc, ci = VvsC.compute_icc_2_1(x, y)
            cmc = VvsC.compute_cmc(x, y)
            ba = VvsC.compute_bland_altman(x, y)
            # Bootstrap CI на циклах
            cyc_a = gait_cycles_arr.get(src, {}).get(ang)
            cyc_b = gait_cycles_arr.get(ref, {}).get(ang)
            boot_ci = bootstrap_metrics(cyc_a, cyc_b, n_boot=1000) if cyc_a is not None and cyc_b is not None else {}
            gait_metrics[(src, ref)][ang] = {
                "n_points": int(len(x)),
                "n_cycles": int(gait_n_cycles.get(src, 0)),
                "rmse_deg": rmse, "mae_deg": mae, "bias_deg": bias,
                "icc_2_1": icc, "icc_ci_lo": float(ci[0]), "icc_ci_hi": float(ci[1]),
                "cmc": cmc,
                "ba_bias_deg": ba["bias"],
                "ba_loa_lo_deg": ba["loa_lo"], "ba_loa_hi_deg": ba["loa_hi"],
                "mcginley_class": VvsC.mcginley_class(rmse),
                # bootstrap 95% CI
                "rmse_ci_lo": boot_ci.get("rmse", (np.nan, np.nan))[0],
                "rmse_ci_hi": boot_ci.get("rmse", (np.nan, np.nan))[1],
                "cmc_ci_lo": boot_ci.get("cmc", (np.nan, np.nan))[0],
                "cmc_ci_hi": boot_ci.get("cmc", (np.nan, np.nan))[1],
                "icc_boot_ci_lo": boot_ci.get("icc", (np.nan, np.nan))[0],
                "icc_boot_ci_hi": boot_ci.get("icc", (np.nan, np.nan))[1],
            }

    # === Покадровые метрики (как раньше, для дополнительной информации) ===
    angle_metrics: Dict[Tuple[str, str], Dict[str, Dict[str, float]]] = {}
    for src, ref in pairs_pos:
        angle_metrics[(src, ref)] = {}
        for ang in ANGLE_NAMES:
            if ang not in angles.get(src, {}) or ang not in angles[ref]:
                continue
            x = angles[src][ang]
            y = angles[ref][ang]
            n = min(len(x), len(y), len(eval_mask))
            x = x[:n]; y = y[:n]
            mask = (~np.isnan(x)) & (~np.isnan(y)) & eval_mask[:n]
            if mask.sum() < 5:
                continue
            xm = x[mask]; ym = y[mask]
            diff = xm - ym
            rmse = float(np.sqrt(np.mean(diff ** 2)))
            icc, ci = VvsC.compute_icc_2_1(xm, ym)
            cmc = VvsC.compute_cmc(xm, ym)
            ba = VvsC.compute_bland_altman(xm, ym)
            angle_metrics[(src, ref)][ang] = {
                "n": int(mask.sum()),
                "rmse_deg": rmse,
                "mae_deg": float(np.mean(np.abs(diff))),
                "bias_deg": float(np.mean(diff)),
                "icc_2_1": icc,
                "icc_ci_lo": float(ci[0]), "icc_ci_hi": float(ci[1]),
                "cmc": cmc,
                "ba_bias_deg": ba["bias"],
                "ba_loa_lo_deg": ba["loa_lo"],
                "ba_loa_hi_deg": ba["loa_hi"],
                "mcginley_class": VvsC.mcginley_class(rmse),
                "src_mean_deg": float(np.mean(xm)),
                "ref_mean_deg": float(np.mean(ym)),
            }

    return {
        "rec_idx": rec_idx,
        "info": info,
        "t_common": t_common,
        "sync_v": sync_v,                               # гибридная диагностика Vicon vs Cal
        "sync_z": sync_z,                               # гибридная диагностика ZED vs Cal
        "t_jumps": {"vicon": t_jump_v, "caliscope": t_jump_c, "zed": t_jump_z},
        "t_aligned_raw": {
            "vicon": (t_v_al, v_pts["PELVIS"]),
            "caliscope": (t_c_al, c_pts["PELVIS"]),
            "zed": (t_z_al, z_pts["PELVIS"]),
        },
        "aligned": aligned,
        "transformed": transformed,
        "transforms": transforms,
        "static_window": static_window,
        "align_mode": align_mode,
        "fit_mask": fit_mask,
        "eval_mask": eval_mask,
        "valid_mask": valid_mask,
        "angles": angles,                      # Butterworth + offset-corrected
        "angles_raw": angles_raw,              # без фильтра/коррекции (для контроля)
        "angles_filt": angles_filt,            # с фильтром, без offset
        "pig_angles_vicon": pig_angles_aligned, # PiG-углы Vicon (контроль)
        "offsets_applied": offsets_applied,    # величина offset, °
        "gait_curves": gait_curves,            # ГЛАВНОЕ: нормированные гониограммы 0-100% gait cycle
        "gait_n_cycles": gait_n_cycles,
        "hs_indices": hs_indices,
        "pos_metrics": pos_metrics,
        "angle_metrics": angle_metrics,        # покадровые (дополнительные)
        "gait_metrics": gait_metrics,          # ГЛАВНЫЕ: на нормированных циклах
        "n_fit": int(fit_mask.sum()),
        "n_eval": int(eval_mask.sum()),
    }


# ============================================================
# Графики
# ============================================================

def _ensure(d: str) -> str:
    os.makedirs(d, exist_ok=True)
    return d


def plot_gait_cycles(res: Dict[str, object], out_dir: str) -> List[str]:
    """
    ГЛАВНЫЙ график для ВКР: нормированные гониограммы 0-100% gait cycle.
    Усреднение по N циклам = стандарт литературы (Theia3D, OpenCap, Pose2Sim).
    """
    rec = res["rec_idx"]
    gc = res["gait_curves"]    # type: ignore[index]
    gm = res["gait_metrics"]    # type: ignore[index]
    n_cyc_v = res["gait_n_cycles"].get("vicon", 0)    # type: ignore[index]
    out_paths: List[str] = []
    if not gc.get("vicon"):
        return out_paths
    phase = np.linspace(0, 100, 101)
    for ang in ANGLE_NAMES:
        if ang not in gc.get("vicon", {}):
            continue
        fig, ax = plt.subplots(figsize=(11, 5))
        for sysname in ("vicon", "caliscope", "zed"):
            if ang in gc.get(sysname, {}):
                ls = "-" if sysname == "vicon" else "--"
                lw = 2.0 if sysname == "vicon" else 1.4
                ax.plot(phase, gc[sysname][ang],
                        color=SYS_COLORS[sysname], lw=lw, linestyle=ls,
                        label=SYS_LABELS[sysname])
        ax.set_xlabel("% цикла шага (heel-strike → heel-strike)")
        ax.set_ylabel("Угол, градусы")
        m_zv = gm.get(("zed", "vicon"), {}).get(ang, {})
        m_cv = gm.get(("caliscope", "vicon"), {}).get(ang, {})
        title = f"Запись №{rec} | {ANGLE_RU[ang]} (среднее по {n_cyc_v} циклам)\n"
        if m_zv:
            title += (f"ZED vs Vicon: RMSE={m_zv['rmse_deg']:.1f}°, "
                      f"CMC={m_zv['cmc']:.2f}, ICC={m_zv['icc_2_1']:.2f}, "
                      f"{m_zv['mcginley_class']}   |   ")
        if m_cv:
            title += (f"Caliscope vs Vicon: RMSE={m_cv['rmse_deg']:.1f}°, "
                      f"CMC={m_cv['cmc']:.2f}")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3); ax.legend(loc="best", fontsize=10)
        plt.tight_layout()
        out = os.path.join(out_dir, f"запись_{rec}_{ang}_gait_cycle.png")
        plt.savefig(out, dpi=140); plt.close(fig)
        out_paths.append(out)
    return out_paths


def plot_xcorr_diagnostic(res: Dict[str, object], out_dir: str) -> str:
    """
    Диагностика синхронизации: кросс-корреляционные функции для пар Vicon-Cal и ZED-Cal.
    Острый пик — синхронизация надёжна; плоский — ненадёжна. Это визуальное
    доказательство правильности выбора сдвига в гибридной стратегии.
    """
    rec = res["rec_idx"]
    sv = res["sync_v"]; sz = res["sync_z"]
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    for ax, sync, color, title in [
        (axes[0], sv, "#2ca02c", f"Vicon vs Caliscope: {sv['method']}"),
        (axes[1], sz, "#1f77b4", f"ZED 2i vs Caliscope: {sz['method']}"),
    ]:
        if len(sync["lags_s"]) == 0:
            ax.text(0.5, 0.5, "нет данных", transform=ax.transAxes, ha="center")
            continue
        ax.plot(sync["lags_s"], sync["corr"], color=color, lw=0.8)
        ax.axvline(sync["shift_s"], color="red", lw=1.5, ls="--",
                   label=f"финальный сдвиг = {sync['shift_s']:.2f} с (peak_q={sync['peak_quality']:.1f})")
        ax.axvline(sync["shift_jump_s"], color="black", lw=0.8, ls=":",
                   label=f"по прыжку = {sync['shift_jump_s']:.2f} с")
        ax.axvline(sync["shift_xcorr_s"], color="orange", lw=0.8, ls=":",
                   label=f"по xcorr = {sync['shift_xcorr_s']:.2f} с")
        ax.set_xlabel("Лаг τ, с"); ax.set_ylabel("Нормированная корреляция")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3); ax.legend(loc="best", fontsize=9)
    fig.suptitle(f"Запись №{rec}: диагностика гибридной синхронизации",
                 fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(out_dir, f"запись_{rec}_xcorr.png")
    plt.savefig(out, dpi=140); plt.close(fig)
    return out


def plot_sync(res: Dict[str, object], out_dir: str) -> str:
    rec = res["rec_idx"]
    raw = res["t_aligned_raw"]    # type: ignore[index]
    fig, axes = plt.subplots(3, 1, figsize=(13, 8.5), sharex=False)
    for ax, sysname in zip(axes, ("vicon", "caliscope", "zed")):
        t, pts = raw[sysname]
        z = pts[:, 2]
        ax.plot(t, z, color=SYS_COLORS[sysname], lw=0.8)
        ax.axvline(0.0, color="black", lw=0.8, linestyle=":", label="t=0 (пик прыжка)")
        ax.set_title(f"{SYS_LABELS[sysname]}: вертикаль таза Z(t)")
        ax.set_ylabel("Z, м"); ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=9)
    axes[-1].set_xlabel("Время после пика прыжка, с")
    fig.suptitle(f"Запись №{rec}: синхронизация трёх систем по апексу прыжка", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(out_dir, f"запись_{rec}_синхронизация.png")
    plt.savefig(out, dpi=140); plt.close(fig)
    return out


def plot_static_window(res: Dict[str, object], out_dir: str) -> str:
    rec = res["rec_idx"]
    sw = res["static_window"]    # type: ignore[index]
    t = res["t_common"]          # type: ignore[index]
    pelv = res["aligned"]["vicon"]["PELVIS"]    # type: ignore[index]
    fig, ax = plt.subplots(figsize=(13, 4.5))
    for i, lbl in enumerate(("X", "Y", "Z")):
        ax.plot(t, pelv[:, i], lw=0.8, label=f"{lbl}")
    if sw is not None:
        ax.axvspan(sw[0], sw[1], color="orange", alpha=0.25,
                   label=f"статика {sw[0]:.2f}…{sw[1]:.2f} с")
    ax.axvline(0.0, color="black", lw=0.6, linestyle=":")
    ax.set_xlabel("Время после прыжка, с")
    ax.set_ylabel("Координата таза, м")
    ax.set_title(f"Запись №{rec}: подбор статического окна по Vicon-тазу")
    ax.grid(alpha=0.3); ax.legend(loc="best", fontsize=9)
    plt.tight_layout()
    out = os.path.join(out_dir, f"запись_{rec}_статическое_окно.png")
    plt.savefig(out, dpi=140); plt.close(fig)
    return out


def plot_pelvis_z_three(res: Dict[str, object], out_dir: str) -> str:
    rec = res["rec_idx"]
    t = res["t_common"]    # type: ignore[index]
    tr = res["transformed"]    # type: ignore[index]
    fig, ax = plt.subplots(figsize=(13, 4.5))
    for sysname in ("vicon", "caliscope", "zed"):
        if "PELVIS" in tr[sysname]:
            ax.plot(t, tr[sysname]["PELVIS"][:, 2],
                    color=SYS_COLORS[sysname], lw=1.0, label=SYS_LABELS[sysname],
                    linestyle="-" if sysname == "vicon" else "--")
    ax.axvline(0.0, color="black", lw=0.6, linestyle=":")
    ax.set_xlabel("Время после прыжка, с"); ax.set_ylabel("Z PELVIS, м")
    ax.set_title(f"Запись №{rec}: вертикаль таза после жёсткого выравнивания (Procrustes)")
    ax.grid(alpha=0.3); ax.legend(loc="best", fontsize=10)
    plt.tight_layout()
    out = os.path.join(out_dir, f"запись_{rec}_таз_вертикаль.png")
    plt.savefig(out, dpi=140); plt.close(fig)
    return out


def plot_goniograms(res: Dict[str, object], out_dir: str) -> List[str]:
    rec = res["rec_idx"]
    t = res["t_common"]    # type: ignore[index]
    angles = res["angles"]    # type: ignore[index]
    am = res["angle_metrics"]    # type: ignore[index]
    out_paths: List[str] = []
    for ang in ANGLE_NAMES:
        if ang not in angles["vicon"]:
            continue
        fig, ax = plt.subplots(figsize=(13, 4.5))
        for sysname in ("vicon", "caliscope", "zed"):
            if ang in angles[sysname]:
                ls = "-" if sysname == "vicon" else "--"
                lw = 1.5 if sysname == "vicon" else 1.1
                ax.plot(t[:len(angles[sysname][ang])], angles[sysname][ang],
                        color=SYS_COLORS[sysname], lw=lw, linestyle=ls,
                        label=SYS_LABELS[sysname])
        ax.axvline(0.0, color="black", lw=0.6, linestyle=":")
        ax.set_xlabel("Время после прыжка, с")
        ax.set_ylabel("Угол, градусы")
        # Метрики
        m_cv = am.get(("caliscope", "vicon"), {}).get(ang, {})
        m_zv = am.get(("zed", "vicon"), {}).get(ang, {})
        title = f"Запись №{rec} | {ANGLE_RU[ang]}\n"
        if m_cv:
            title += (f"Caliscope vs Vicon: RMSE={m_cv['rmse_deg']:.1f}°, "
                      f"CMC={m_cv['cmc']:.2f}, ICC={m_cv['icc_2_1']:.2f}, "
                      f"{m_cv['mcginley_class']}   |   ")
        if m_zv:
            title += (f"ZED vs Vicon: RMSE={m_zv['rmse_deg']:.1f}°, "
                      f"CMC={m_zv['cmc']:.2f}, ICC={m_zv['icc_2_1']:.2f}, "
                      f"{m_zv['mcginley_class']}")
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.3); ax.legend(loc="best", fontsize=10)
        plt.tight_layout()
        out = os.path.join(out_dir, f"запись_{rec}_{ang}.png")
        plt.savefig(out, dpi=140); plt.close(fig)
        out_paths.append(out)
    return out_paths


def plot_bland_altman(res: Dict[str, object], out_dir: str) -> List[str]:
    rec = res["rec_idx"]
    angles = res["angles"]    # type: ignore[index]
    am = res["angle_metrics"]    # type: ignore[index]
    eval_mask = res["eval_mask"]    # type: ignore[index]
    out_paths: List[str] = []
    pairs = [("caliscope", "vicon"), ("zed", "vicon")]
    for src, ref in pairs:
        for ang in ANGLE_NAMES:
            if ang not in angles.get(src, {}) or ang not in angles[ref]:
                continue
            x = angles[src][ang]; y = angles[ref][ang]
            n = min(len(x), len(y), len(eval_mask))
            x = x[:n]; y = y[:n]; ev = eval_mask[:n]
            mask = (~np.isnan(x)) & (~np.isnan(y)) & ev
            if mask.sum() < 5:
                continue
            xm = x[mask]; ym = y[mask]
            mean = (xm + ym) / 2
            diff = xm - ym
            m = am[(src, ref)].get(ang, {})
            bias = m.get("ba_bias_deg", float(np.mean(diff)))
            loa_lo = m.get("ba_loa_lo_deg", bias - 1.96 * np.std(diff))
            loa_hi = m.get("ba_loa_hi_deg", bias + 1.96 * np.std(diff))
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.scatter(mean, diff, s=6, alpha=0.4, color=SYS_COLORS[src])
            ax.axhline(bias, color="red", lw=1.4, label=f"смещение {bias:+.1f}°")
            ax.axhline(loa_hi, color="red", lw=0.8, linestyle="--",
                       label=f"+1.96σ {loa_hi:+.1f}°")
            ax.axhline(loa_lo, color="red", lw=0.8, linestyle="--",
                       label=f"−1.96σ {loa_lo:+.1f}°")
            ax.axhline(0.0, color="black", lw=0.4, linestyle=":")
            ax.set_xlabel(f"Среднее ({SYS_LABELS[src]} + {SYS_LABELS[ref]})/2, °")
            ax.set_ylabel(f"Разность ({SYS_LABELS[src]} − {SYS_LABELS[ref]}), °")
            ax.set_title(f"Запись №{rec} | {ANGLE_RU[ang]} | "
                         f"{SYS_LABELS[src]} vs {SYS_LABELS[ref]} — Bland-Altman",
                         fontsize=10)
            ax.grid(alpha=0.3); ax.legend(loc="best", fontsize=8)
            plt.tight_layout()
            out = os.path.join(out_dir, f"запись_{rec}_{ang}_{src}_vs_{ref}.png")
            plt.savefig(out, dpi=140); plt.close(fig)
            out_paths.append(out)
    return out_paths


def plot_scatter(res: Dict[str, object], out_dir: str) -> List[str]:
    rec = res["rec_idx"]
    angles = res["angles"]    # type: ignore[index]
    am = res["angle_metrics"]    # type: ignore[index]
    eval_mask = res["eval_mask"]    # type: ignore[index]
    out_paths: List[str] = []
    pairs = [("caliscope", "vicon"), ("zed", "vicon")]
    for src, ref in pairs:
        for ang in ANGLE_NAMES:
            if ang not in angles.get(src, {}) or ang not in angles[ref]:
                continue
            x = angles[src][ang]; y = angles[ref][ang]
            n = min(len(x), len(y), len(eval_mask))
            x = x[:n]; y = y[:n]; ev = eval_mask[:n]
            mask = (~np.isnan(x)) & (~np.isnan(y)) & ev
            if mask.sum() < 5:
                continue
            xm = x[mask]; ym = y[mask]
            m = am[(src, ref)].get(ang, {})
            fig, ax = plt.subplots(figsize=(7, 7))
            ax.scatter(ym, xm, s=6, alpha=0.4, color=SYS_COLORS[src])
            lo = float(min(xm.min(), ym.min())) - 5
            hi = float(max(xm.max(), ym.max())) + 5
            ax.plot([lo, hi], [lo, hi], color="black", lw=0.7, linestyle=":", label="y = x")
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
            ax.set_xlabel(f"{SYS_LABELS[ref]}, °"); ax.set_ylabel(f"{SYS_LABELS[src]}, °")
            title = f"Запись №{rec} | {ANGLE_RU[ang]} | scatter\n"
            if m:
                title += (f"RMSE={m['rmse_deg']:.1f}°, CMC={m['cmc']:.2f}, "
                          f"ICC={m['icc_2_1']:.2f} ({m['icc_ci_lo']:.2f}…{m['icc_ci_hi']:.2f})")
            ax.set_title(title, fontsize=10)
            ax.grid(alpha=0.3); ax.legend(loc="best", fontsize=9)
            plt.tight_layout()
            out = os.path.join(out_dir, f"запись_{rec}_{ang}_{src}_vs_{ref}.png")
            plt.savefig(out, dpi=140); plt.close(fig)
            out_paths.append(out)
    return out_paths


def plot_position_boxplot(res: Dict[str, object], out_dir: str) -> str:
    rec = res["rec_idx"]
    tr = res["transformed"]    # type: ignore[index]
    eval_mask = res["eval_mask"]    # type: ignore[index]
    pairs = [("caliscope", "vicon"), ("zed", "vicon")]
    data: Dict[str, Dict[str, np.ndarray]] = {}
    for src, ref in pairs:
        data[f"{src}_vs_{ref}"] = {}
        for j in JOINTS:
            if j not in tr.get(src, {}) or j not in tr[ref]:
                continue
            diff = tr[src][j] - tr[ref][j]
            mask = (~np.isnan(diff).any(axis=1)) & eval_mask
            if mask.sum() < 3:
                continue
            d = np.linalg.norm(diff[mask], axis=1)
            data[f"{src}_vs_{ref}"][j] = d * 100  # м → см

    fig, ax = plt.subplots(figsize=(13, 5.2))
    positions = []
    labels = []
    box_data = []
    box_colors = []
    width = 0.35
    n_joints = len(JOINTS)
    for ji, j in enumerate(JOINTS):
        for k, (src, ref) in enumerate(pairs):
            key = f"{src}_vs_{ref}"
            if j not in data[key]:
                continue
            positions.append(ji + (k - 0.5) * width * 1.05)
            box_data.append(data[key][j])
            box_colors.append(SYS_COLORS[src])
            labels.append(f"{j}/{src[:3]}")
    bp = ax.boxplot(box_data, positions=positions, widths=width, patch_artist=True,
                    showfliers=False)
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c); patch.set_alpha(0.5)
    ax.set_xticks(range(n_joints))
    ax.set_xticklabels([JOINT_RU.get(j, j) for j in JOINTS], rotation=30, ha="right")
    ax.set_ylabel("3D-расстояние ошибки, см")
    ax.set_title(f"Запись №{rec}: распределение покадровых ошибок координат по суставам\n"
                 f"красный = Caliscope vs Vicon, синий = ZED vs Vicon")
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    out = os.path.join(out_dir, f"запись_{rec}_boxplot.png")
    plt.savefig(out, dpi=140); plt.close(fig)
    return out


def plot_angle_histograms(res: Dict[str, object], out_dir: str) -> List[str]:
    rec = res["rec_idx"]
    angles = res["angles"]    # type: ignore[index]
    eval_mask = res["eval_mask"]    # type: ignore[index]
    out_paths: List[str] = []
    pairs = [("caliscope", "vicon"), ("zed", "vicon")]
    for ang in ANGLE_NAMES:
        if ang not in angles["vicon"]:
            continue
        fig, ax = plt.subplots(figsize=(8, 4.6))
        any_plotted = False
        for src, ref in pairs:
            if ang not in angles.get(src, {}):
                continue
            x = angles[src][ang]; y = angles[ref][ang]
            n = min(len(x), len(y), len(eval_mask))
            mask = (~np.isnan(x[:n])) & (~np.isnan(y[:n])) & eval_mask[:n]
            if mask.sum() < 5:
                continue
            diff = (x[:n] - y[:n])[mask]
            ax.hist(diff, bins=40, color=SYS_COLORS[src], alpha=0.5,
                    label=f"{SYS_LABELS[src]} − {SYS_LABELS[ref]} "
                          f"(μ={np.mean(diff):+.1f}°, σ={np.std(diff):.1f}°)")
            any_plotted = True
        if not any_plotted:
            plt.close(fig); continue
        ax.axvline(0.0, color="black", lw=0.8, linestyle=":")
        ax.set_xlabel("Разность углов, °")
        ax.set_ylabel("Частота, кадров")
        ax.set_title(f"Запись №{rec} | {ANGLE_RU[ang]} — гистограмма разности",
                     fontsize=11)
        ax.grid(alpha=0.3); ax.legend(loc="best", fontsize=9)
        plt.tight_layout()
        out = os.path.join(out_dir, f"запись_{rec}_{ang}.png")
        plt.savefig(out, dpi=140); plt.close(fig)
        out_paths.append(out)
    return out_paths


def plot_segment_lengths(res: Dict[str, object], out_dir: str) -> str:
    rec = res["rec_idx"]
    aligned = res["aligned"]    # type: ignore[index]
    valid = res["valid_mask"]    # type: ignore[index]
    segments = [
        ("Бедро лев.", "LHIP", "LKNE"),
        ("Бедро прав.", "RHIP", "RKNE"),
        ("Голень лев.", "LKNE", "LANK"),
        ("Голень прав.", "RKNE", "RANK"),
    ]
    fig, ax = plt.subplots(figsize=(13, 5))
    box_data = []
    box_colors = []
    positions = []
    labels_x = []
    width = 0.27
    n_seg = len(segments)
    for si, (label, p1, p2) in enumerate(segments):
        for k, sysname in enumerate(("vicon", "caliscope", "zed")):
            pts = aligned[sysname]
            if p1 not in pts or p2 not in pts:
                continue
            seg = np.linalg.norm(pts[p1] - pts[p2], axis=1)
            mask = (~np.isnan(seg)) & valid
            if mask.sum() < 3:
                continue
            box_data.append(seg[mask] * 100.0)  # см
            box_colors.append(SYS_COLORS[sysname])
            positions.append(si + (k - 1) * width)
            labels_x.append(label)
    bp = ax.boxplot(box_data, positions=positions, widths=width, patch_artist=True,
                    showfliers=False)
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c); patch.set_alpha(0.5)
    ax.set_xticks(range(n_seg))
    ax.set_xticklabels([s[0] for s in segments])
    ax.set_ylabel("Длина сегмента, см")
    ax.set_title(f"Запись №{rec}: стабильность длин сегментов по системам\n"
                 f"зелёный = Vicon, красный = Caliscope, синий = ZED")
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    out = os.path.join(out_dir, f"запись_{rec}_длины_сегментов.png")
    plt.savefig(out, dpi=140); plt.close(fig)
    return out


def plot_3d_pose(res: Dict[str, object], out_dir: str) -> str:
    """Скелет в момент пика прыжка t=0 — три системы в общей системе координат после Procrustes."""
    rec = res["rec_idx"]
    t = res["t_common"]    # type: ignore[index]
    tr = res["transformed"]    # type: ignore[index]
    idx0 = int(np.argmin(np.abs(t)))
    bones = [
        ("LHIP", "RHIP"),
        ("LHIP", "LKNE"), ("LKNE", "LANK"),
        ("RHIP", "RKNE"), ("RKNE", "RANK"),
    ]
    fig = plt.figure(figsize=(15, 5.5))
    for k, sysname in enumerate(("vicon", "caliscope", "zed")):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        pts = tr.get(sysname, {})
        # маркеры
        for j in JOINTS:
            if j in pts and not np.isnan(pts[j][idx0]).any():
                p = pts[j][idx0]
                ax.scatter([p[0]], [p[1]], [p[2]], color=SYS_COLORS[sysname], s=22)
                ax.text(p[0], p[1], p[2] + 0.02, j, fontsize=7)
        # кости
        for a, b in bones:
            if a in pts and b in pts:
                pa = pts[a][idx0]; pb = pts[b][idx0]
                if np.isnan(pa).any() or np.isnan(pb).any():
                    continue
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]], [pa[2], pb[2]],
                        color=SYS_COLORS[sysname], lw=1.2)
        ax.set_title(SYS_LABELS[sysname])
        ax.set_xlabel("X, м"); ax.set_ylabel("Y, м"); ax.set_zlabel("Z, м")
        # Унифицируем масштаб ~ ±1 м вокруг центра
        if "PELVIS" in pts and not np.isnan(pts["PELVIS"][idx0]).any():
            cx, cy, cz = pts["PELVIS"][idx0]
            r = 0.7
            ax.set_xlim(cx - r, cx + r); ax.set_ylim(cy - r, cy + r); ax.set_zlim(cz - r, cz + r)
    fig.suptitle(f"Запись №{rec}: 3D-реконструкция нижней конечности в момент пика прыжка (t=0)",
                 fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(out_dir, f"запись_{rec}_3d_pose.png")
    plt.savefig(out, dpi=140); plt.close(fig)
    return out


# ============================================================
# Сводки
# ============================================================

def write_csv_summaries(results: List[Dict[str, object]]) -> Dict[str, str]:
    out = {}
    sync_rows = []
    procrustes_rows = []
    pos_rows = []
    angle_rows = []
    for res in results:
        rec = res["rec_idx"]
        info = res["info"]    # type: ignore[index]
        tj = res["t_jumps"]    # type: ignore[index]
        sw = res["static_window"]    # type: ignore[index]

        sv = res["sync_v"]; sz = res["sync_z"]    # type: ignore[index]
        sync_rows.append({
            "запись": f"recording_{rec}",
            "испытуемый": info["subject"],
            "Vicon_сдвиг_финал_с": sv["shift_s"],
            "Vicon_сдвиг_прыжок_с": sv["shift_jump_s"],
            "Vicon_сдвиг_xcorr_с": sv["shift_xcorr_s"],
            "Vicon_xcorr_peak_q": sv["peak_quality"],
            "Vicon_прыжок_в_ref": sv["jump_in_ref"],
            "Vicon_прыжок_в_other": sv["jump_in_other"],
            "Vicon_метод": sv["method"],
            "ZED_сдвиг_финал_с": sz["shift_s"],
            "ZED_сдвиг_прыжок_с": sz["shift_jump_s"],
            "ZED_сдвиг_xcorr_с": sz["shift_xcorr_s"],
            "ZED_xcorr_peak_q": sz["peak_quality"],
            "ZED_метод": sz["method"],
            "пик_Vicon_с": tj["vicon"], "пик_Caliscope_с": tj["caliscope"],
            "пик_ZED_с": tj["zed"],
            "статика_t0_с": sw[0] if sw is not None else None,
            "статика_t1_с": sw[1] if sw is not None else None,
            "длина_статики_с": (sw[1] - sw[0]) if sw is not None else None,
            "режим_выравнивания": res["align_mode"],
            "n_fit": res["n_fit"], "n_eval": res["n_eval"],
            "длина_общая_с": float(res["t_common"][-1] - res["t_common"][0]),    # type: ignore[index]
        })
        for src, (R_, t_, s_diag) in res["transforms"].items():    # type: ignore[index]
            procrustes_rows.append({
                "запись": f"recording_{rec}", "src": src, "ref": "vicon",
                "s_diag": s_diag,
                "t_x_м": float(t_[0]), "t_y_м": float(t_[1]), "t_z_м": float(t_[2]),
                "R_trace": float(np.trace(R_)),
            })
        for (src, ref), per_joint in res["pos_metrics"].items():    # type: ignore[index]
            for j, m in per_joint.items():
                row = {"запись": f"recording_{rec}", "пара": f"{src}_vs_{ref}",
                       "сустав": j}
                row.update(m); pos_rows.append(row)
        for (src, ref), per_ang in res["angle_metrics"].items():    # type: ignore[index]
            for ang, m in per_ang.items():
                row = {"запись": f"recording_{rec}", "пара": f"{src}_vs_{ref}",
                       "угол": ang}
                row.update(m); angle_rows.append(row)

    # GAIT-CYCLE сводка (главные числа для ВКР)
    gait_rows = []
    for res in results:
        rec = res["rec_idx"]
        for (src, ref), per_ang in res.get("gait_metrics", {}).items():    # type: ignore[union-attr]
            for ang, m in per_ang.items():
                row = {"запись": f"recording_{rec}", "пара": f"{src}_vs_{ref}",
                       "угол": ang}
                row.update(m); gait_rows.append(row)

    out["sync"] = os.path.join(RESULTS, "сводка_синхронизация.csv")
    out["procrustes"] = os.path.join(RESULTS, "сводка_прокруст.csv")
    out["pos"] = os.path.join(RESULTS, "сводка_позиция.csv")
    out["angles"] = os.path.join(RESULTS, "сводка_углы.csv")
    out["gait"] = os.path.join(RESULTS, "сводка_углы_gait_cycle.csv")
    pd.DataFrame(sync_rows).to_csv(out["sync"], index=False)
    pd.DataFrame(procrustes_rows).to_csv(out["procrustes"], index=False)
    pd.DataFrame(pos_rows).to_csv(out["pos"], index=False)
    pd.DataFrame(angle_rows).to_csv(out["angles"], index=False)
    pd.DataFrame(gait_rows).to_csv(out["gait"], index=False)
    return out


def plot_summary_charts(results: List[Dict[str, object]]) -> List[str]:
    """Сводные bar-charts по двум записям: RMSE координат и CMC углов."""
    out_dir = _ensure(os.path.join(RESULTS, "сводки"))
    paths: List[str] = []

    # 1) Сводный bar RMSE по суставам (для каждой пары)
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5), sharey=True)
    if len(results) == 1:
        axes = [axes]
    for ax, res in zip(axes, results):
        rec = res["rec_idx"]
        pm = res["pos_metrics"]    # type: ignore[index]
        joints = JOINTS
        xs = np.arange(len(joints))
        w = 0.35
        for k, (src, ref) in enumerate([("caliscope", "vicon"), ("zed", "vicon")]):
            heights = [pm.get((src, ref), {}).get(j, {}).get("rmse_m", np.nan) * 100.0
                       for j in joints]
            ax.bar(xs + (k - 0.5) * w, heights, w, color=SYS_COLORS[src], alpha=0.7,
                   label=f"{SYS_LABELS[src]} vs Vicon")
        ax.set_xticks(xs)
        ax.set_xticklabels([JOINT_RU.get(j, j) for j in joints], rotation=30, ha="right")
        ax.set_ylabel("RMSE координат, см")
        ax.set_title(f"Запись №{rec}")
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=9)
    fig.suptitle("Сводка позиционных ошибок по суставам", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    p = os.path.join(out_dir, "rmse_по_суставам.png")
    plt.savefig(p, dpi=140); plt.close(fig); paths.append(p)

    # 2) Сводный bar CMC и ICC по углам
    for metric, ylabel, ylim in [("cmc", "CMC", (0.0, 1.05)),
                                 ("icc_2_1", "ICC(2,1)", (-0.1, 1.05)),
                                 ("rmse_deg", "RMSE угла, °", None)]:
        fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5),
                                 sharey=True)
        if len(results) == 1:
            axes = [axes]
        for ax, res in zip(axes, results):
            rec = res["rec_idx"]
            am = res["angle_metrics"]    # type: ignore[index]
            xs = np.arange(len(ANGLE_NAMES))
            w = 0.35
            for k, (src, ref) in enumerate([("caliscope", "vicon"), ("zed", "vicon")]):
                heights = [am.get((src, ref), {}).get(ang, {}).get(metric, np.nan)
                           for ang in ANGLE_NAMES]
                ax.bar(xs + (k - 0.5) * w, heights, w,
                       color=SYS_COLORS[src], alpha=0.7,
                       label=f"{SYS_LABELS[src]} vs Vicon")
            if metric == "cmc":
                ax.axhline(0.85, color="orange", lw=0.8, linestyle="--",
                           label="«хорошо» (CMC ≥ 0.85)")
                ax.axhline(0.95, color="green", lw=0.8, linestyle="--",
                           label="«отлично» (CMC ≥ 0.95)")
            elif metric == "rmse_deg":
                ax.axhline(5.0, color="green", lw=0.8, linestyle="--",
                           label="excellent (≤5°)")
                ax.axhline(8.0, color="orange", lw=0.8, linestyle="--",
                           label="acceptable (≤8°)")
            ax.set_xticks(xs)
            ax.set_xticklabels([ANGLE_RU[a] for a in ANGLE_NAMES], rotation=30, ha="right")
            ax.set_ylabel(ylabel)
            if ylim:
                ax.set_ylim(*ylim)
            ax.set_title(f"Запись №{rec}")
            ax.grid(alpha=0.3, axis="y")
            ax.legend(fontsize=8)
        fig.suptitle(f"Сводка: {ylabel} по суставным углам", fontsize=12)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        p = os.path.join(out_dir, f"{metric}_по_углам.png")
        plt.savefig(p, dpi=140); plt.close(fig); paths.append(p)

    return paths


# ============================================================
# Оркестратор
# ============================================================

def run_all() -> List[Dict[str, object]]:
    _ensure(RESULTS)
    dirs = {
        "gait":    _ensure(os.path.join(RESULTS, "gait_cycles")),
        "sync":    _ensure(os.path.join(RESULTS, "синхронизация")),
        "xcorr":   _ensure(os.path.join(RESULTS, "xcorr_диагностика")),
        "static":  _ensure(os.path.join(RESULTS, "статическое_окно")),
        "pelv_z":  _ensure(os.path.join(RESULTS, "таз_вертикаль")),
        "gonio":   _ensure(os.path.join(RESULTS, "гониограммы")),
        "ba":      _ensure(os.path.join(RESULTS, "bland_altman")),
        "scatter": _ensure(os.path.join(RESULTS, "scatter")),
        "boxplot": _ensure(os.path.join(RESULTS, "boxplot")),
        "hist":    _ensure(os.path.join(RESULTS, "гистограммы")),
        "seg":     _ensure(os.path.join(RESULTS, "длины_сегментов")),
        "pose":    _ensure(os.path.join(RESULTS, "3d_pose")),
    }

    results: List[Dict[str, object]] = []
    for rec in sorted(RECORDING_MAP.keys()):
        try:
            res = compute_three_systems_metrics(rec)
        except Exception as exc:
            print(f"  [ОШИБКА] recording_{rec}: {exc}")
            import traceback; traceback.print_exc()
            continue
        # Графики
        plot_gait_cycles(res, dirs["gait"])
        plot_xcorr_diagnostic(res, dirs["xcorr"])
        plot_sync(res, dirs["sync"])
        plot_static_window(res, dirs["static"])
        plot_pelvis_z_three(res, dirs["pelv_z"])
        plot_goniograms(res, dirs["gonio"])
        plot_bland_altman(res, dirs["ba"])
        plot_scatter(res, dirs["scatter"])
        plot_position_boxplot(res, dirs["boxplot"])
        plot_angle_histograms(res, dirs["hist"])
        plot_segment_lengths(res, dirs["seg"])
        plot_3d_pose(res, dirs["pose"])
        results.append(res)
        print(f"  ✓ recording_{rec} обработан")

    write_csv_summaries(results)
    plot_summary_charts(results)
    print(f"\nГотово. Результаты в {RESULTS}/")
    return results


if __name__ == "__main__":
    run_all()
