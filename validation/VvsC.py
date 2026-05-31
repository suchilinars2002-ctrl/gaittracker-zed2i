import os
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------- Анатомические константы (Plug-in-Gait, Davis 1991) ----------

# Дефолты антропометрии в метрах. Источник: Davis 1991 (HMS 10:575) / Kadaba 1990 (J Orthop Res 8:383).
# Используются в отсутствие индивидуальных замеров пациента.
DEFAULT_KNEE_WIDTH_M = 0.09     # ширина коленного сустава (медиально-латерально)
DEFAULT_ANKLE_WIDTH_M = 0.07    # ширина голеностопа
DEFAULT_MARKER_DIAMETER_M = 0.014  # диаметр светоотражающего маркера Vicon (14 мм)


# ---------- Анатомическая нормализация (Harrington 2007 + PiG) ----------

def build_pelvic_cs(
    LASI: np.ndarray,
    RASI: np.ndarray,
    LPSI: np.ndarray,
    RPSI: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Строит правую систему координат таза по покадрово выровненным маркерам ASIS/PSIS.

    Конвенция осей (Wu/ISB-2002, согласно которой Harrington 2007 заданы регрессии):
      y_p (anterior)  : единичный вектор от midPSIS к midASIS
      z_p (superior)  : единичный, перпендикуляр к плоскости (LASI−RASI, y_p), направлен «вверх»
      x_p (lateral, +LEFT) : y_p × z_p, замыкает правую тройку (+x указывает на левую сторону субъекта)

    Возвращает:
      origin   (N,3)   : midASIS — начало координат таза
      R_pelvis (N,3,3) : столбцы = [x_p, y_p, z_p] в мировой СК
      PW       (N,)    : pelvic width  = ||LASI − RASI||  (мировой)
      PD       (N,)    : pelvic depth  = ||midASIS − midPSIS||  (мировой)

    Входы — в метрах. PW/PD возвращаются в метрах.

    Источники: Harrington M.E. et al. (2007), J Biomech 40:595–602;
    Wu G. et al. (2002), J Biomech 35:543–548 (ISB recommendation).
    """
    midASIS = 0.5 * (LASI + RASI)
    midPSIS = 0.5 * (LPSI + RPSI)

    y_p = midASIS - midPSIS                                # anterior
    y_p = y_p / np.linalg.norm(y_p, axis=1, keepdims=True)

    lat_asis = LASI - RASI                                 # вспомогательная (R→L)
    # Правая тройка: cross(y_p, lat_asis) = superior (Vicon Z+ вверх);
    # x_p (lateral, +LEFT) = cross(z_p, y_p).
    z_tmp = np.cross(y_p, lat_asis)                         # superior (+up)
    z_p = z_tmp / np.linalg.norm(z_tmp, axis=1, keepdims=True)

    x_p = np.cross(z_p, y_p)                                # lateral, +x на LEFT
    x_p = x_p / np.linalg.norm(x_p, axis=1, keepdims=True)

    R = np.stack([x_p, y_p, z_p], axis=-1)                  # (N,3,3): столбцы — оси таза
    PW = np.linalg.norm(LASI - RASI, axis=1)
    PD = np.linalg.norm(midASIS - midPSIS, axis=1)
    return midASIS, R, PW, PD


def harrington_hjc(
    LASI: np.ndarray,
    RASI: np.ndarray,
    LPSI: np.ndarray,
    RPSI: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Регрессионные оценки центров тазобедренных суставов по Harrington 2007:
      X_hjc =  −0.24·PD − 9.9   мм   (anterior; отрицательный = posterior)
      Y_hjc =  −0.30·PW − 10.9  мм   (superior; отрицательный = inferior)
      Z_hjc =  ±0.33·PW + 7.3   мм   (lateral; + для LEFT, − для RIGHT)

    Маппинг осей Harrington → нашей системе координат таза:
      его X (anterior)  → y_p
      его Y (superior)  → z_p
      его Z (lateral)   → x_p

    Все регрессии в мм; входные/выходные координаты в метрах. Точность относительно
    МРТ ground truth: RMSE ~11 мм (валидировано на 13 взрослых, 6 детях, 11 пациентах с ДЦП —
    Harrington 2007), что в 2–3 раза лучше Bell 1990 (~25 мм) и Davis 1991 (~30 мм).

    Возвращает:
      LHJC   (N,3) : центр левого тазобедренного сустава в мировой СК
      RHJC   (N,3)
      origin (N,3) : midASIS, начало pelvic CS
      R      (N,3,3) : pelvic CS (см. build_pelvic_cs)
    """
    origin, R, PW_m, PD_m = build_pelvic_cs(LASI, RASI, LPSI, RPSI)

    PW_mm = PW_m * 1000.0
    PD_mm = PD_m * 1000.0

    anterior_mm = -0.24 * PD_mm - 9.9
    superior_mm = -0.30 * PW_mm - 10.9
    lateral_mm = 0.33 * PW_mm + 7.3

    # В локальной СК таза (x_p лево, y_p anterior, z_p superior):
    L_local = np.stack([+lateral_mm, anterior_mm, superior_mm], axis=1) / 1000.0
    R_local = np.stack([-lateral_mm, anterior_mm, superior_mm], axis=1) / 1000.0

    # world = origin + R @ local; R имеет оси как столбцы → einsum("nij,nj->ni", R, local)
    LHJC = origin + np.einsum("nij,nj->ni", R, L_local)
    RHJC = origin + np.einsum("nij,nj->ni", R, R_local)
    return LHJC, RHJC, origin, R


def pig_knee_center(
    pelvis_R: np.ndarray,
    KNE: np.ndarray,
    side: str,
    knee_width_m: float = DEFAULT_KNEE_WIDTH_M,
    marker_diameter_m: float = DEFAULT_MARKER_DIAMETER_M,
) -> np.ndarray:
    """
    Оценка центра коленного сустава по конвенции Plug-in-Gait (Davis 1991, Kadaba 1990):
    латеральный маркер коленного сустава (KNE) сдвигается медиально на половину
    (knee_width + marker_diameter) вдоль оси x_p таза (lateral axis pelvic CS).

    Для стоящего субъекта медиальная ось сустава ≈ противоположна x_p pelvic frame:
      - левая нога (side="L"): медиально = −x_p
      - правая нога (side="R"): медиально = +x_p

    Это упрощение по сравнению с классическим PiG (plane-through-HJC-KNE-THI wand),
    но при отсутствии THI-оси в pelvic frame это наиболее robust эвристика.
    Точность смещения: ~5–10 мм (+остаточная ошибка от индивидуальной knee_width).
    """
    if side not in ("L", "R"):
        raise ValueError("side должен быть 'L' или 'R'")
    x_p = pelvis_R[:, :, 0]  # (N,3) — ось lateral, +LEFT
    sign = -1.0 if side == "L" else +1.0
    medial_dir = sign * x_p
    offset = 0.5 * (knee_width_m + marker_diameter_m)
    return KNE + offset * medial_dir


# ---------- Сагиттальные суставные углы (scale- и offset-invariant клиническая метрика) ----------

def _angle_between(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Угол (в градусах) между покадровыми 3D-векторами u, v (N,3). Возвращает (N,)."""
    un = u / np.linalg.norm(u, axis=1, keepdims=True)
    vn = v / np.linalg.norm(v, axis=1, keepdims=True)
    cos = np.clip(np.einsum("ni,ni->n", un, vn), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def knee_flexion_3d(hip: np.ndarray, knee: np.ndarray, ankle: np.ndarray) -> np.ndarray:
    """
    3D-угол сгибания коленного сустава (градусы, положительный = flexion):
      flexion = ∠(thigh_vec, shank_vec)
    где thigh_vec = knee − hip, shank_vec = ankle − knee.

    При прямой ноге оба вектора коллинеарны → flexion ≈ 0°.
    При согнутой на 90° (колено вперёд) — flexion ≈ 90°.

    Эта метрика НЕ проецируется на сагиттальную плоскость — это честный 3D-угол.
    Для клинических кривых flex/extension он практически совпадает с сагиттальным,
    так как knee не делает сильных ротаций во фронтали.

    Инвариантна к: выбору системы координат (R, t), масштабу `s`, и большим
    анатомическим смещениям landmarks вдоль оси сегмента — поэтому robust для
    сравнения Vicon vs markerless систем.
    """
    thigh = knee - hip    # направлен вниз/от бедра к колену
    shank = ankle - knee  # направлен вниз/от колена к голеностопу
    return _angle_between(thigh, shank)


def hip_flexion_sagittal(
    pelvis_R: np.ndarray,
    hip: np.ndarray,
    knee: np.ndarray,
) -> np.ndarray:
    """
    Угол сгибания тазобедренного сустава в сагиттальной плоскости таза (градусы).
    flexion > 0 означает бедро впереди (anterior) относительно вертикали таза.

    pelvis_R: (N,3,3) pelvic CS — столбцы [x_lat, y_ant, z_sup].
    hip, knee: (N,3) в мировой СК.

    Проецируем вектор thigh = (knee − hip) на сагиттальную плоскость (y_ant, z_sup)
    таза, считаем угол от z_sup_down (нижняя вертикаль) к этой проекции.
    """
    thigh = knee - hip
    # локальные координаты thigh в pelvic frame (транспонированное умножение)
    thigh_local = np.einsum("nji,nj->ni", pelvis_R, thigh)  # R.T @ thigh
    ant = thigh_local[:, 1]    # y_p: anterior
    sup = thigh_local[:, 2]    # z_p: superior
    # Вертикальное положение (стоя): thigh направлен вниз → sup < 0, ant ≈ 0 → flex ≈ 0
    # atan2(ant, -sup): положительно если thigh смещён вперёд (flexion)
    return np.degrees(np.arctan2(ant, -sup))


def ankle_dorsi_plantarflexion(
    knee: np.ndarray,
    ankle: np.ndarray,
    toe: np.ndarray,
) -> np.ndarray:
    """
    Угол дорсифлексии/плантарной флексии голеностопа (градусы).
    В нейтральной позе (стопа перпендикулярна голени) угол ≈ 0°.
    dorsi > 0 = носок вверх, plantar < 0 = носок вниз.

    Геометрически: угол между foot-axis (ankle→toe) и «нейтральной осью стопы»,
    которая перпендикулярна shank (knee→ankle).
    Считаем 90° − ∠(shank_down, foot_forward); shank_down = ankle−knee, foot_forward = toe−ankle.
    При нейтрали эти два вектора ⊥ → 90° − 90° = 0.
    """
    shank = ankle - knee
    foot = toe - ankle
    ang = _angle_between(shank, foot)
    return 90.0 - ang


# ---------- Расчёт суставных углов для системы (Vicon/Caliscope/ZED единый контракт) ----------

def compute_joint_angles(points: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """
    Для системы с единым именованием суставов (LHIP, RHIP, LKNE, RKNE, LANK, RANK,
    LTOE/RTOE + опционально _pelvis_R) возвращает словарь покадровых углов в градусах:
      L_knee, R_knee     : flexion (0° = прямая нога)
      L_hip, R_hip       : сагиттальный flexion таза (требует _pelvis_R)
      L_ankle, R_ankle   : dorsi/plantar flexion (0° = перпендикулярно голени)

    Если каких-то точек/кадров нет, соответствующий ключ отсутствует в выходе.
    """
    angs: Dict[str, np.ndarray] = {}
    if all(k in points for k in ("LHIP", "LKNE", "LANK")):
        angs["L_knee"] = knee_flexion_3d(points["LHIP"], points["LKNE"], points["LANK"])
    if all(k in points for k in ("RHIP", "RKNE", "RANK")):
        angs["R_knee"] = knee_flexion_3d(points["RHIP"], points["RKNE"], points["RANK"])
    if "_pelvis_R" in points and all(k in points for k in ("LHIP", "LKNE")):
        angs["L_hip"] = hip_flexion_sagittal(points["_pelvis_R"], points["LHIP"], points["LKNE"])
    if "_pelvis_R" in points and all(k in points for k in ("RHIP", "RKNE")):
        angs["R_hip"] = hip_flexion_sagittal(points["_pelvis_R"], points["RHIP"], points["RKNE"])
    if all(k in points for k in ("LKNE", "LANK", "LTOE")):
        angs["L_ankle"] = ankle_dorsi_plantarflexion(points["LKNE"], points["LANK"], points["LTOE"])
    if all(k in points for k in ("RKNE", "RANK", "RTOE")):
        angs["R_ankle"] = ankle_dorsi_plantarflexion(points["RKNE"], points["RANK"], points["RTOE"])
    return angs


# ---------- Метрики согласия (Bland-Altman, ICC(2,1), CMC) ----------

def compute_icc_2_1(x: np.ndarray, y: np.ndarray) -> Tuple[float, Tuple[float, float]]:
    """
    ICC(2,1) — two-way random, single measurement, absolute agreement.
    Применим для сравнения двух измерительных систем (Vicon vs Caliscope) как случайных
    рейтеров (Shrout & Fleiss 1979; Koo & Li 2016, J Chiropr Med).

    x, y: (N,) одинаковые по длине массивы парных измерений (одно время — одна пара).

    Возвращает: ICC + приближённый 95% CI (F-распределение).
    Интерпретация (Koo & Li):
      < 0.5   : poor
      0.5–0.75: moderate
      0.75–0.9: good
      > 0.9   : excellent

    Реализация через one-way ANOVA по двум «raters» (Shrout-Fleiss формула A,1):
      ICC(A,1) = (MS_row − MS_err) / (MS_row + (k−1)·MS_err + k·(MS_col − MS_err)/n)
    где k = 2 (Vicon, Caliscope), n = число наблюдений (кадров).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    n = x.size
    if n < 3:
        return float("nan"), (float("nan"), float("nan"))

    k = 2
    data = np.stack([x, y], axis=1)        # (n, 2)
    row_mean = data.mean(axis=1)            # (n,)
    col_mean = data.mean(axis=0)            # (2,)
    grand = data.mean()

    ss_total = ((data - grand) ** 2).sum()
    ss_row = k * ((row_mean - grand) ** 2).sum()
    ss_col = n * ((col_mean - grand) ** 2).sum()
    ss_err = ss_total - ss_row - ss_col

    ms_row = ss_row / (n - 1) if n > 1 else float("nan")
    ms_col = ss_col / (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1)) if n > 1 else float("nan")

    denom = ms_row + (k - 1) * ms_err + k * (ms_col - ms_err) / n
    icc = (ms_row - ms_err) / denom if denom > 0 else float("nan")

    # Приближённый 95% CI по F-распределению (Shrout & Fleiss 1979)
    try:
        from scipy import stats
        alpha = 0.05
        f_obs = ms_row / ms_err if ms_err > 0 else float("nan")
        df1, df2 = n - 1, (n - 1) * (k - 1)
        f_low = f_obs / stats.f.ppf(1 - alpha / 2, df1, df2)
        f_up = f_obs * stats.f.ppf(1 - alpha / 2, df2, df1)
        # ICC CI (приближённый)
        fl = (f_low - 1) / (f_low + (k - 1))
        fu = (f_up - 1) / (f_up + (k - 1))
        ci = (float(fl), float(fu))
    except Exception:
        ci = (float("nan"), float("nan"))

    return float(icc), ci


def compute_bland_altman(
    x: np.ndarray,
    y: np.ndarray,
) -> Dict[str, float]:
    """
    Bland-Altman анализ согласия двух методов: bias (среднее разности) ± 1.96·SD = 95% LoA.
    Bland & Altman 1986 (Lancet); для повторных измерений в пределах одного субъекта
    рекомендуется поправка Bland & Altman 2007 (J Biopharm Stat), но для первого
    приближения стандартная формула пригодна.

    Принимает x, y: (N,) парные массивы. Возвращает dict с bias_m, sd_m, loa_lo_m, loa_hi_m.
    Если вход в градусах — ключи всё равно "_m" для единообразия (единица зависит от контекста).
    """
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    if x.size < 2:
        return {"n": 0, "bias": float("nan"), "sd": float("nan"),
                "loa_lo": float("nan"), "loa_hi": float("nan")}
    diff = x - y
    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    return {
        "n": int(x.size),
        "bias": bias,
        "sd": sd,
        "loa_lo": bias - 1.96 * sd,
        "loa_hi": bias + 1.96 * sd,
    }


def compute_cmc(x: np.ndarray, y: np.ndarray) -> float:
    """
    Coefficient of Multiple Correlation (Kadaba 1989, J Orthop Res 7:849).
    Мера схожести ФОРМЫ двух waveforms во времени (покадрово). В отличие от Pearson r
    учитывает общий mean; в отличие от RMSE не зависит от амплитуды сдвига.

    CMC > 0.9 — отличное совпадение формы, 0.85–0.9 — хорошее, < 0.75 — плохое.

    x, y: (N,) массивы одинаковой длины.
    """
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    n = x.size
    if n < 3:
        return float("nan")
    grand = 0.5 * (x + y)
    grand_mean = grand.mean()

    # SST — дисперсия обоих сигналов вокруг общего среднего
    sst = ((x - grand_mean) ** 2).sum() + ((y - grand_mean) ** 2).sum()
    # SSE — покадровая разница от среднего
    mean_t = 0.5 * (x + y)
    sse = ((x - mean_t) ** 2).sum() + ((y - mean_t) ** 2).sum()

    if sst <= 0:
        return float("nan")
    val = 1.0 - sse / sst
    return float(np.sqrt(max(0.0, val)))


def mcginley_class(rmse_deg: float) -> str:
    """
    Классификация согласно McGinley et al. (2009) Gait & Posture 29(3):360-9,
    стандартный порог клинической приемлемости сагиттальных углов нижней конечности
    в анализе походки:
      ≤5°  — excellent (клинически пригоден для хирургических решений)
      ≤8°  — acceptable (пригоден для скрининга/мониторинга)
      ≤10° — marginal
      >10° — poor
    """
    if not np.isfinite(rmse_deg):
        return "NA"
    if rmse_deg <= 5.0:
        return "excellent"
    if rmse_deg <= 8.0:
        return "acceptable"
    if rmse_deg <= 10.0:
        return "marginal"
    return "poor"


def pig_ankle_center(
    pelvis_R: np.ndarray,
    ANK: np.ndarray,
    side: str,
    ankle_width_m: float = DEFAULT_ANKLE_WIDTH_M,
    marker_diameter_m: float = DEFAULT_MARKER_DIAMETER_M,
) -> np.ndarray:
    """
    Аналог pig_knee_center для голеностопа: ANK (латеральная лодыжка) сдвигается медиально
    на половину (ankle_width + marker_diameter) вдоль −x_p (L) или +x_p (R) pelvic frame.
    """
    if side not in ("L", "R"):
        raise ValueError("side должен быть 'L' или 'R'")
    x_p = pelvis_R[:, :, 0]
    sign = -1.0 if side == "L" else +1.0
    medial_dir = sign * x_p
    offset = 0.5 * (ankle_width_m + marker_diameter_m)
    return ANK + offset * medial_dir


# ---------- Загрузка и подготовка данных Vicon ----------

def load_vicon_points_with_pelvis(filepath: str) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Читает экспорт Vicon Trajectories (Excel) и возвращает:
      frames: (N,) массив номеров кадров
      points: dict[str -> (N,3)] в метрах
        включает LASI, RASI, LKNE, RKNE, LANK, RANK и
        производные LHIP, RHIP, PELVIS.
    """
    df_raw = pd.read_excel(filepath)

    # Строки с заголовками
    header_marker = df_raw.iloc[1]  # имена маркеров (LASI, RASI, ...)
    axis_row = df_raw.iloc[2]       # 'X', 'Y', 'Z' или 'Frame', 'Sub Frame'

    new_cols: Dict[str, Tuple[Optional[str], Optional[str]]] = {}
    current_marker: Optional[str] = None

    for j, col in enumerate(df_raw.columns):
        if j == 0:
            new_cols[col] = ("meta", "Frame")
            continue
        if j == 1:
            new_cols[col] = ("meta", "SubFrame")
            continue

        marker_cell = header_marker[col]
        axis = axis_row[col]

        # Если в ячейке есть имя маркера, запоминаем его
        if isinstance(marker_cell, str) and ":" in marker_cell:
            current_marker = marker_cell.split(":", 1)[1].strip()

        # Если столбец с X/Y/Z и у нас есть текущий маркер – сохраняем
        if isinstance(axis, str) and axis.strip() in ("X", "Y", "Z") and current_marker is not None:
            new_cols[col] = (current_marker, axis.strip())
        else:
            new_cols[col] = (None, None)

    # Данные начинаются с 5-й строки (индекс 4)
    data = df_raw.iloc[4:].reset_index(drop=True)

    # Номера кадров
    frames = data[df_raw.columns[0]].astype(float).to_numpy()

    # Собираем координаты по маркерам
    markers: Dict[str, Dict[str, np.ndarray]] = {}
    for col, (name, axis) in new_cols.items():
        if name is None or axis is None or name == "meta":
            continue
        markers.setdefault(name, {})[axis] = data[col].astype(float).to_numpy()

    points: Dict[str, np.ndarray] = {}
    for name, comps in markers.items():
        if all(a in comps for a in ("X", "Y", "Z")):
            arr_mm = np.stack([comps["X"], comps["Y"], comps["Z"]], axis=1)
            arr_m = arr_mm / 1000.0  # mm -> m
            points[name] = arr_m

    # Анатомическая нормализация: функциональные центры суставов (НИЖЕ).
    # LHIP/RHIP = HJC по Harrington 2007 (требует полного кластера ASIS+PSIS).
    # При отсутствии PSIS — fallback на ASIS (legacy-поведение, помеченное флагом).
    # LKNE/RKNE и LANK/RANK заменяются на функциональные центры PiG (Davis 1991),
    # если есть THI/TIB; иначе оставляем латеральный маркер.
    points_out = dict(points)
    has_full_pelvis = all(m in points for m in ("LASI", "RASI", "LPSI", "RPSI"))
    points_out["_anatomy"] = {  # type: ignore[assignment]
        "hjc_method": "harrington2007" if has_full_pelvis else "asis_fallback",
        "knee_method": "pig_default" if "LTHI" in points and "RTHI" in points else "lat_marker_only",
        "ankle_method": "pig_default" if "LTIB" in points and "RTIB" in points else "lat_marker_only",
    }

    if has_full_pelvis:
        LHJC, RHJC, pelvis_origin, R_pelvis = harrington_hjc(
            points["LASI"], points["RASI"], points["LPSI"], points["RPSI"]
        )
        points_out["LHIP"] = LHJC
        points_out["RHIP"] = RHJC
        points_out["PELVIS"] = pelvis_origin
        points_out["_pelvis_R"] = R_pelvis  # сохраняем для будущего расчёта суставных углов
    elif "LASI" in points and "RASI" in points:
        # legacy fallback (ASIS вместо HJC) — анатомически некорректно, помечается флагом
        points_out["LHIP"] = points["LASI"]
        points_out["RHIP"] = points["RASI"]
        points_out["PELVIS"] = 0.5 * (points["LASI"] + points["RASI"])
    elif "LASI" in points or "RASI" in points:
        base = points.get("LASI", points.get("RASI"))
        points_out["LHIP"] = base
        points_out["RHIP"] = base
        points_out["PELVIS"] = base

    # Knee/ankle сдвиги в pelvic frame (упрощённый PiG). Требует _pelvis_R.
    if "_pelvis_R" in points_out:
        R_pel = points_out["_pelvis_R"]
        if "LKNE" in points:
            points_out["LKNE"] = pig_knee_center(R_pel, points["LKNE"], side="L")
        if "RKNE" in points:
            points_out["RKNE"] = pig_knee_center(R_pel, points["RKNE"], side="R")
        if "LANK" in points:
            points_out["LANK"] = pig_ankle_center(R_pel, points["LANK"], side="L")
        if "RANK" in points:
            points_out["RANK"] = pig_ankle_center(R_pel, points["RANK"], side="R")

    return frames, points_out


# ---------- Загрузка и подготовка данных Caliscope ----------

def load_caliscope_points_with_pelvis(filepath: str, fs: float = 20.0) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Читает CSV Caliscope / MediaPipe Holistic и возвращает:
      time: (N,) массив времени в секундах
      points: dict[str -> (N,3)]
        LHIP, RHIP, LKNE, RKNE, LANK, RANK, PELVIS
    """
    df = pd.read_csv(filepath)

    if "sync_index" in df.columns:
        time = df["sync_index"].to_numpy().astype(float) / fs
    else:
        time = np.arange(len(df), dtype=float) / fs

    points: Dict[str, np.ndarray] = {}

    def get_as(name: str, prefix: str) -> None:
        cols = [f"{prefix}_x", f"{prefix}_y", f"{prefix}_z"]
        if all(c in df.columns for c in cols):
            points[name] = df[cols].to_numpy().astype(float)

    get_as("LANK", "left_ankle")
    get_as("RANK", "right_ankle")
    get_as("LKNE", "left_knee")
    get_as("RKNE", "right_knee")
    get_as("LHIP", "left_hip")
    get_as("RHIP", "right_hip")
    # Верхняя часть тела (для приближённого pelvic frame Caliscope)
    get_as("LSHO", "left_shoulder")
    get_as("RSHO", "right_shoulder")
    # Ориентир направления лица — для определения anterior в pelvic frame
    get_as("NOSE", "nose_tip")
    # Стопы (для ankle dorsi/plantarflexion)
    get_as("LTOE", "left_foot_index")
    get_as("RTOE", "right_foot_index")
    get_as("LHEE", "left_heel")
    get_as("RHEE", "right_heel")

    if "LHIP" in points and "RHIP" in points:
        points["PELVIS"] = 0.5 * (points["LHIP"] + points["RHIP"])

    # Приближённая pelvic CS у Caliscope (нет PSIS, используем линию плеч как trunk-axis proxy).
    # Anterior направление — через nose_tip (куда смотрит субъект), чтобы не полагаться на знак
    # лабораторной X-оси Caliscope.
    if all(k in points for k in ("LHIP", "RHIP", "LSHO", "RSHO")):
        anterior_ref = points.get("NOSE")
        points["_pelvis_R"] = build_caliscope_pelvic_cs(
            points["LHIP"], points["RHIP"], points["LSHO"], points["RSHO"],
            anterior_ref=anterior_ref,
        )

    return time, points


def build_caliscope_pelvic_cs(
    LHIP: np.ndarray,
    RHIP: np.ndarray,
    LSHO: np.ndarray,
    RSHO: np.ndarray,
    anterior_ref: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Приближённая pelvic CS у Caliscope. Столбцы R = [x_p (lateral +LEFT), y_p (anterior), z_p (superior)].

    z_p (superior) = midSHO − midHIP, нормализованный.
    Anterior определяется через `anterior_ref` (обычно `nose_tip` — указывает куда смотрит субъект).
    Лабораторная СК Caliscope может иметь X-ось в любую сторону, поэтому полагаться на знак
    LHIP−RHIP нельзя — получаем правильное направление anterior только через внешнюю реперную точку.

    Если anterior_ref не передан — fallback на правило правой тройки из LHIP−RHIP (может дать
    инвертированный anterior; будет видно по отрицательному ICC с Vicon).
    """
    midHIP = 0.5 * (LHIP + RHIP)
    midSHO = 0.5 * (LSHO + RSHO)
    z_p = midSHO - midHIP
    z_p = z_p / np.linalg.norm(z_p, axis=1, keepdims=True)

    x_raw = LHIP - RHIP  # направление в лабораторной СК — НЕ обязательно +LEFT анатомически
    x_ortho = x_raw - (np.einsum("ni,ni->n", x_raw, z_p))[:, None] * z_p
    x_ortho = x_ortho / np.linalg.norm(x_ortho, axis=1, keepdims=True)

    if anterior_ref is not None:
        # anterior = проекция (anterior_ref − midSHO) на плоскость, перпендикулярную z_p
        ant_raw = anterior_ref - midSHO
        y_p = ant_raw - (np.einsum("ni,ni->n", ant_raw, z_p))[:, None] * z_p
        y_p = y_p / np.linalg.norm(y_p, axis=1, keepdims=True)
        # Теперь x_p должен быть LEFT (анатомически). Определяем через правую тройку.
        x_p = np.cross(y_p, z_p)
        x_p = x_p / np.linalg.norm(x_p, axis=1, keepdims=True)
    else:
        # Fallback (без реперной точки): используем x_ortho как LEFT и считаем anterior как
        # cross(z_p, x_p). Знак anterior может быть неверным — это известное ограничение.
        x_p = x_ortho
        y_p = np.cross(z_p, x_p)
        y_p = y_p / np.linalg.norm(y_p, axis=1, keepdims=True)

    return np.stack([x_p, y_p, z_p], axis=-1)


# ---------- Поиск прыжка по скорости ----------

# ---------- Детекция статического окна (T-pose / стояние перед прыжком) ----------

def find_static_window(
    time: np.ndarray,
    pelvis_xyz: np.ndarray,
    search_range: Tuple[float, float] = (-3.0, -0.5),
    std_thresh_m: float = 0.030,
    vel_thresh_mps: float = 0.05,
    min_duration_s: float = 1.0,
) -> Optional[Tuple[float, float]]:
    """
    Ищет самое длинное непрерывное окно тишины (стоя/T-pose) в заданном диапазоне
    времени, где одновременно:
      - максимальная мгновенная 3D-скорость PELVIS < vel_thresh_mps;
      - стандартное отклонение ||PELVIS − mean(PELVIS)|| внутри окна < std_thresh_m;
      - суммарная длительность ≥ min_duration_s.

    Возвращает (t0, t1) в той же временной системе, что и `time`. Если ничего не найдено,
    возвращает None.

    Используется для подбора (R, t) Procrustes на статике без data leakage:
    Camomilla 2017 (J Biomech) — выравнивание не должно подгоняться на тех же кадрах,
    по которым потом считается ошибка валидации.
    """
    n = len(time)
    if n < 3:
        return None

    # покадровая 3D-скорость
    dt = np.diff(time)
    pos_dt = dt[dt > 0]
    if pos_dt.size == 0:
        return None
    dt = np.where(dt > 0, dt, float(np.median(pos_dt)))
    vel = np.linalg.norm(np.diff(pelvis_xyz, axis=0) / dt[:, None], axis=1)
    # привести к длине n (последний кадр повторяет последнюю скорость)
    vel = np.concatenate([vel, [vel[-1]]])

    in_range = (time >= search_range[0]) & (time <= search_range[1])
    finite = ~np.isnan(vel) & ~np.isnan(pelvis_xyz).any(axis=1)
    candidate = in_range & (vel < vel_thresh_mps) & finite

    if not candidate.any():
        return None

    # связные сегменты по candidate
    diff = np.diff(candidate.astype(int))
    starts = np.where(diff == 1)[0] + 1
    ends = np.where(diff == -1)[0] + 1
    if candidate[0]:
        starts = np.concatenate([[0], starts])
    if candidate[-1]:
        ends = np.concatenate([ends, [n]])

    best: Optional[Tuple[float, float]] = None
    best_dur = 0.0
    for s, e in zip(starts, ends):
        if e - s < 2:
            continue
        seg_time = time[s:e]
        seg_pel = pelvis_xyz[s:e]
        seg_std = float(np.std(np.linalg.norm(seg_pel - seg_pel.mean(axis=0), axis=1)))
        if seg_std > std_thresh_m:
            continue
        dur = float(seg_time[-1] - seg_time[0])
        if dur < min_duration_s:
            continue
        if dur > best_dur:
            best_dur = dur
            best = (float(seg_time[0]), float(seg_time[-1]))

    return best


def classify_alignment_mode(static_window: Optional[Tuple[float, float]]) -> str:
    """
    Политика выбора режима выравнивания на основе найденного статического окна:
      - >= 1.0 c       → "static"
      - 0.3 .. 1.0 c   → "static_short" (используем, но помечаем флагом)
      - < 0.3 c / None → "full_record_fallback"
    """
    if static_window is None:
        return "full_record_fallback"
    dur = static_window[1] - static_window[0]
    if dur >= 1.0:
        return "static"
    if dur >= 0.3:
        return "static_short"
    return "full_record_fallback"


# ---------- Поиск события (прыжка) ----------

def detect_event_index(
    time: np.ndarray,
    point: np.ndarray,
    max_search_time: Optional[float] = None,
    mode: str = "speed",
) -> int:
    """
    Находит индекс кадра события в начале записи.

    mode:
      - "speed": максимум 3D-скорости (как было раньше);
      - "zmax": максимум координаты Z (апекс прыжка).
    """
    n = len(time)
    if n < 2:
        return 0

    # Ограничиваемся началом записи, если задано
    if max_search_time is not None:
        idx_use = np.where(time <= max_search_time)[0]
        if len(idx_use) < 2:
            idx_use = np.arange(n)
    else:
        idx_use = np.arange(n)

    t_use = time[idx_use]
    p_use = point[idx_use]

    if mode == "speed":
        dt = np.diff(t_use)
        if np.any(dt == 0):
            non_zero = dt[dt > 0]
            if len(non_zero) == 0:
                dt[dt == 0] = 1.0
            else:
                dt[dt == 0] = np.min(non_zero)

        vel = np.diff(p_use, axis=0) / dt[:, None]
        speed = np.linalg.norm(vel, axis=1)

        if len(speed) == 0:
            return int(idx_use[0])

        rel = int(np.argmax(speed))
        event_idx = int(idx_use[rel + 1])  # скорость между кадрами -> относим к следующему
        return event_idx

    elif mode == "zmax":
        # Предполагаем, что вертикальная ось – Z (индекс 2)
        if p_use.shape[1] < 3:
            raise ValueError("У точки нет Z-координаты для поиска максимума")
        z = p_use[:, 2]
        rel = int(np.argmax(z))  # максимум Z в окне
        event_idx = int(idx_use[rel])
        return event_idx

    else:
        raise ValueError(f"Неизвестный режим события: {mode}")

def find_z_peak_index_in_window(
    time_al: np.ndarray,
    point: np.ndarray,
    window: Tuple[float, float],
) -> int:
    """
    Ищет индекс максимума Z для точки point в заданном окне времени.

    time_al : (N,) текущая временная шкала (после грубого выравнивания)
    point   : (N,3) координаты точки (например, PELVIS)
    window  : (t_start, t_end) в секундах относительно time_al

    Если в окне нет точек, возвращает глобальный максимум Z.
    """
    t_start, t_end = window
    if t_end <= t_start:
        raise ValueError("Некорректное окно для поиска пика по Z")

    if point.shape[1] < 3:
        raise ValueError("У точки нет Z-координаты")

    z = point[:, 2]
    mask = (time_al >= t_start) & (time_al <= t_end)

    if not np.any(mask):
        # Нет ни одной точки в окне – берём глобальный максимум
        return int(np.argmax(z))

    # Локальный максимум в окне
    idx_local = int(np.argmax(z[mask]))
    idx_global = int(np.arange(len(time_al))[mask][idx_local])
    return idx_global

def detect_jump_index(time: np.ndarray, point: np.ndarray, max_search_time: Optional[float] = None) -> int:
    """
    Обёртка для совместимости: старое поведение (по скорости).
    """
    return detect_event_index(time, point, max_search_time=max_search_time, mode="speed")


# ---------- Пространственное подобие (масштаб + поворот + сдвиг) ----------

def compute_similarity_transform(A: np.ndarray, B: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Находит подобие (s, R, t) такое, что B ≈ s * A @ R.T + t.
    A, B: (N,3)
    """
    assert A.shape == B.shape
    mu_A = A.mean(axis=0)
    mu_B = B.mean(axis=0)

    A0 = A - mu_A
    B0 = B - mu_B

    H = A0.T @ B0
    U, S, Vt = np.linalg.svd(H)

    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    var_A = (A0 ** 2).sum()
    s = S.sum() / var_A
    t = mu_B - s * (R @ mu_A)
    return s, R, t


def apply_similarity_transform(A: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    Применяет найденное подобие к массиву точек A (N,3).
    """
    return s * (A @ R.T) + t


def compute_rigid_transform(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Жёсткое выравнивание (rotation + translation, без масштаба):
    минимизирует ||B − (A @ R.T + t)||² по (R, t).

    Используется в валидации безмаркерных систем как академически корректный
    подход (Gower & Dijksterhuis 2004, Procrustes Problems, Oxford UP):
    подгонка масштаба `s` маскирует калибровочные ошибки и биомеханически
    некорректна — длины сегментов должны совпадать, а не подгоняться.

    A, B: (N,3) — соответствующие точки в двух СК.
    """
    assert A.shape == B.shape
    mu_A = A.mean(axis=0)
    mu_B = B.mean(axis=0)
    A0 = A - mu_A
    B0 = B - mu_B
    H = A0.T @ B0
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = mu_B - R @ mu_A
    return R, t


def apply_rigid_transform(A: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Применяет (R, t) к массиву точек A (N,3)."""
    return A @ R.T + t


# ---------- Временное выравнивание и интерполяция ----------

def align_time_and_interpolate(
    vicon_time: np.ndarray,
    vicon_points: Dict[str, np.ndarray],
    cal_time: np.ndarray,
    cal_points: Dict[str, np.ndarray],
    joint_names: List[str],
    event_mode: str = "speed",
    z_peak_window: Optional[Tuple[float, float]] = (0.0, 5.0),
    max_xcorr_shift: float = 2.0,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, object]]:
    """
    event_mode:
      - "speed": синхронизация по максимуму 3D-скорости;
      - "zmax": по максимуму Z;
      - "xcorr": по кросс-корреляции скорости PELVIS.

    z_peak_window:
      - если None, дополнительная подстройка по пику Z не выполняется;
      - иначе (t_start, t_end) – окно, в котором ищем максимум Z PELVIS
        и ещё раз выравниваем обе шкалы так, чтобы этот максимум был в t=0.

    Возвращает четвёртым элементом sync_info (dict): диагностика синхронизации.
    """
    if "PELVIS" in vicon_points and "PELVIS" in cal_points:
        sync_joint = "PELVIS"
    elif joint_names:
        sync_joint = joint_names[0]
    else:
        raise ValueError("Нет сустава для синхронизации")

    sync_info: Dict[str, object] = {
        "event_mode": event_mode,
        "sync_joint": sync_joint,
        "max_xcorr_shift": max_xcorr_shift,
        "xcorr_shift_sec": float("nan"),
        "xcorr_at_boundary": False,
        "z_peak_refine_v_sec": float("nan"),
        "z_peak_refine_c_sec": float("nan"),
    }

    # --- Шаг 1. Грубое выравнивание по event_mode ---
    if event_mode in ("speed", "zmax"):
        idx_v = detect_event_index(
            vicon_time, vicon_points[sync_joint], max_search_time=2.0, mode=event_mode
        )
        idx_c = detect_event_index(
            cal_time, cal_points[sync_joint], max_search_time=2.0, mode=event_mode
        )

        t_v_al = vicon_time - vicon_time[idx_v]
        t_c_al = cal_time - cal_time[idx_c]

    elif event_mode == "xcorr":
        shift_sec = estimate_time_shift_by_xcorr(
            vicon_time,
            vicon_points[sync_joint],
            cal_time,
            cal_points[sync_joint],
            fs_grid=100.0,
            max_shift=max_xcorr_shift,
        )
        sync_info["xcorr_shift_sec"] = float(shift_sec)
        # абсолютная близость к границе ±max_xcorr_shift с допуском 1 семпл (10 мс)
        sync_info["xcorr_at_boundary"] = bool(abs(abs(shift_sec) - max_xcorr_shift) < 1.0 / 100.0)
        # Vicon оставляем как есть, Caliscope сдвигаем
        t_v_al = vicon_time.copy()
        t_c_al = cal_time - shift_sec
    else:
        raise ValueError(f"Неизвестный event_mode: {event_mode}")

    # --- Шаг 2. Тонкая подстройка по пику Z в заданном окне ---
    if z_peak_window is not None:
        idx_v_peak = find_z_peak_index_in_window(
            t_v_al, vicon_points[sync_joint], z_peak_window
        )
        idx_c_peak = find_z_peak_index_in_window(
            t_c_al, cal_points[sync_joint], z_peak_window
        )

        t0_v = t_v_al[idx_v_peak]
        t0_c = t_c_al[idx_c_peak]

        sync_info["z_peak_refine_v_sec"] = float(t0_v)
        sync_info["z_peak_refine_c_sec"] = float(t0_c)

        # Сдвигаем шкалы так, чтобы их пики оказались в t=0
        t_v_al = t_v_al - t0_v
        t_c_al = t_c_al - t0_c

    # --- Шаг 3. Общий интервал и интерполяция ---
    start_t = max(t_v_al[0], t_c_al[0])
    end_t = min(t_v_al[-1], t_c_al[-1])

    mask_c = (t_c_al >= start_t) & (t_c_al <= end_t)
    t_common = t_c_al[mask_c]

    if t_common.size < 2:
        raise ValueError("Нет пересечения по времени между Vicon и Caliscope")

    def interp(time_src: np.ndarray, values_src: np.ndarray, time_tgt: np.ndarray) -> np.ndarray:
        return np.column_stack([
            np.interp(time_tgt, time_src, values_src[:, 0]),
            np.interp(time_tgt, time_src, values_src[:, 1]),
            np.interp(time_tgt, time_src, values_src[:, 2]),
        ])

    vicon_res: Dict[str, np.ndarray] = {}
    cal_res: Dict[str, np.ndarray] = {}

    for name in joint_names:
        if name in vicon_points:
            vicon_res[name] = interp(t_v_al, vicon_points[name], t_common)
        if name in cal_points:
            cal_res[name] = cal_points[name][mask_c]

    # Сохраняем выровненные временные оси для возможного выделения статического окна
    sync_info["t_v_aligned"] = t_v_al
    sync_info["t_c_aligned"] = t_c_al

    return t_common, vicon_res, cal_res, sync_info

# ---------- Расчёт ошибок для одного испытания ----------

def compute_errors_for_trial(
    vicon_path: str,
    cal_path: str,
    vicon_fps: float = 100.0,
    cal_fps: float = 20.0,
    joint_names: Optional[List[str]] = None,
    event_mode: str = "speed",
    align_mode: str = "legacy",
) -> Dict[str, object]:
    """
    Обрабатывает одну пару файлов (Vicon + Caliscope).

    align_mode:
      - "legacy"        : Procrustes с масштабом (s, R, t), подбор и метрики на ВСЕХ кадрах.
                          Старая методология, используется только для A/B-сравнения с новой.
      - "rigid_static"  : Жёсткий Procrustes (R, t) — без масштаба — подбирается ТОЛЬКО на
                          кадрах статического окна (T-pose перед прыжком), метрики считаются на
                          оставшейся части записи. Корректно научно (Camomilla 2017): нет
                          data leakage, и нет искусственного скрытия калибровочных ошибок
                          через scale (Gower & Dijksterhuis 2004).
                          Если статическое окно не найдено (alignment_mode == "full_record_fallback") —
                          (R, t) подгоняется на всей записи (с явным флагом).

    Дополнительно для align_mode == "rigid_static" сохраняется s_diag — масштаб, который
    нашёл бы similarity-Procrustes на тех же статических кадрах. Это диагностика
    калибровки безмаркерной системы: ожидаем s_diag ≈ 1.0 ± 0.05.
    """
    if joint_names is None:
        joint_names = ["LHIP", "RHIP", "LKNE", "RKNE", "LANK", "RANK", "PELVIS"]

    # Загрузка данных
    frames, vicon_pts = load_vicon_points_with_pelvis(vicon_path)
    vicon_time = frames.astype(float) / vicon_fps

    cal_time, cal_pts = load_caliscope_points_with_pelvis(cal_path, fs=cal_fps)

    # Временное выравнивание и интерполяция
    t_common, vicon_al, cal_al, sync_info = align_time_and_interpolate(
        vicon_time,
        vicon_pts,
        cal_time,
        cal_pts,
        joint_names,
        event_mode=event_mode,
        z_peak_window=(0.0, 5.0),  # окно поиска первого большого пика по Z
    )

    # Поиск статического окна (T-pose / стояние перед прыжком) на выровненной оси Vicon.
    # На выровненной оси пик Z находится в t=0, статика — в t<0.
    static_window: Optional[Tuple[float, float]] = None
    alignment_mode: str = "full_record_fallback"
    if "PELVIS" in vicon_pts and "t_v_aligned" in sync_info:
        t_v_al_raw = sync_info["t_v_aligned"]  # type: ignore[index]
        static_window = find_static_window(
            time=t_v_al_raw,
            pelvis_xyz=vicon_pts["PELVIS"],
            search_range=(-3.0, -0.3),
            std_thresh_m=0.030,
            vel_thresh_mps=0.05,
            min_duration_s=0.3,  # снимаем порог здесь — классификация решает дальше
        )
        alignment_mode = classify_alignment_mode(static_window)

    joints_used = [j for j in joint_names if j in vicon_al and j in cal_al]
    if not joints_used:
        raise ValueError("Нет общих суставов в Vicon и Caliscope")

    T = t_common.size

    # Общая маска кадров без NaN для всех суставов
    mask_all = np.ones(T, dtype=bool)
    for j in joints_used:
        v = vicon_al[j]
        c = cal_al[j]
        mask_joint = (~np.isnan(v).any(axis=1)) & (~np.isnan(c).any(axis=1))
        mask_all &= mask_joint

    if not mask_all.any():
        raise ValueError("Все кадры содержат пропуски, нельзя оценить трансформацию")

    # --- Маски для подбора (fit) и оценки (eval) ---
    # legacy: подбор и оценка на одних и тех же кадрах (data leakage; для сравнения).
    # rigid_static: подбор на static_window, оценка — за его пределами.
    if align_mode == "rigid_static" and static_window is not None and alignment_mode != "full_record_fallback":
        in_static = (t_common >= static_window[0]) & (t_common <= static_window[1])
        fit_mask = mask_all & in_static
        eval_mask_extra = mask_all & ~in_static
        # порог в кадрах сетки Caliscope (20 Гц): 15 кадров ≈ 0.75 с при 7 суставах = 105 точек,
        # этого с запасом хватает для устойчивого SVD (6 параметров R+t).
        if fit_mask.sum() < 15:
            fit_mask = mask_all
            eval_mask_extra = mask_all
            alignment_mode = "full_record_fallback"
    else:
        # legacy ИЛИ rigid_static с fallback
        fit_mask = mask_all
        eval_mask_extra = mask_all

    # --- Подбор трансформации ---
    A_list_fit: List[np.ndarray] = []
    B_list_fit: List[np.ndarray] = []
    for j in joints_used:
        A_list_fit.append(vicon_al[j][fit_mask])
        B_list_fit.append(cal_al[j][fit_mask])
    A_fit = np.concatenate(A_list_fit, axis=0)
    B_fit = np.concatenate(B_list_fit, axis=0)

    # Параметры similarity на fit-кадрах (всегда считаем — для legacy это финал, для rigid это s_diag)
    s_fit, R_sim, t_sim = compute_similarity_transform(A_fit, B_fit)

    if align_mode == "rigid_static":
        R_used, t_used = compute_rigid_transform(A_fit, B_fit)
        s_used = 1.0
        s_diag = float(s_fit)  # масштаб similarity на тех же fit-кадрах — для диагностики
    else:
        R_used, t_used = R_sim, t_sim
        s_used = float(s_fit)
        s_diag = float("nan")

    # Применяем выбранную трансформацию ко всему vicon_al
    vicon_transformed: Dict[str, np.ndarray] = {}
    for j in joints_used:
        if align_mode == "rigid_static":
            vicon_transformed[j] = apply_rigid_transform(vicon_al[j], R_used, t_used)
        else:
            vicon_transformed[j] = apply_similarity_transform(vicon_al[j], s_used, R_used, t_used)

    # --- Относительные координаты в системе таза ---
    vicon_rel: Dict[str, np.ndarray] = {}
    cal_rel: Dict[str, np.ndarray] = {}
    has_pelvis = "PELVIS" in vicon_transformed and "PELVIS" in cal_al

    if has_pelvis:
        pelvis_v = vicon_transformed["PELVIS"]
        pelvis_c = cal_al["PELVIS"]
        for j in joints_used:
            vicon_rel[j] = vicon_transformed[j] - pelvis_v
            cal_rel[j] = cal_al[j] - pelvis_c

    # --- Метрики ---
    joint_metrics: Dict[str, Dict[str, float]] = {}
    all_dists_abs: List[np.ndarray] = []
    all_dists_rel: List[np.ndarray] = []

    for j in joints_used:
        v = vicon_transformed[j]
        c = cal_al[j]

        diff = v - c
        mask = (~np.isnan(diff).any(axis=1)) & eval_mask_extra
        if not mask.any():
            continue

        diff_valid = diff[mask]
        dists = np.linalg.norm(diff_valid, axis=1)
        all_dists_abs.append(dists)

        ex = diff_valid[:, 0]
        ey = diff_valid[:, 1]
        ez = diff_valid[:, 2]

        rmse = float(np.sqrt(np.mean(dists ** 2)))
        mae = float(np.mean(np.abs(dists)))
        max_err = float(np.max(dists))
        median_err = float(np.median(dists))

        rmse_x = float(np.sqrt(np.mean(ex ** 2)))
        rmse_y = float(np.sqrt(np.mean(ey ** 2)))
        rmse_z = float(np.sqrt(np.mean(ez ** 2)))

        metrics_j: Dict[str, float] = {
            "n_samples": int(dists.size),
            "rmse_m": rmse,
            "mae_m": mae,
            "max_m": max_err,
            "median_m": median_err,
            "rmse_x_m": rmse_x,
            "rmse_y_m": rmse_y,
            "rmse_z_m": rmse_z,
        }

        # Относительные координаты (если есть таз)
        if has_pelvis:
            v_r = vicon_rel[j]
            c_r = cal_rel[j]
            diff_r = v_r - c_r
            mask_r = (~np.isnan(diff_r).any(axis=1)) & eval_mask_extra
            if mask_r.any():
                diff_r_valid = diff_r[mask_r]
                dists_r = np.linalg.norm(diff_r_valid, axis=1)
                all_dists_rel.append(dists_r)

                ex_r = diff_r_valid[:, 0]
                ey_r = diff_r_valid[:, 1]
                ez_r = diff_r_valid[:, 2]

                rmse_rel = float(np.sqrt(np.mean(dists_r ** 2)))
                rmse_rel_x = float(np.sqrt(np.mean(ex_r ** 2)))
                rmse_rel_y = float(np.sqrt(np.mean(ey_r ** 2)))
                rmse_rel_z = float(np.sqrt(np.mean(ez_r ** 2)))

                metrics_j["rmse_rel_m"] = rmse_rel
                metrics_j["rmse_rel_x_m"] = rmse_rel_x
                metrics_j["rmse_rel_y_m"] = rmse_rel_y
                metrics_j["rmse_rel_z_m"] = rmse_rel_z
            else:
                metrics_j["rmse_rel_m"] = float("nan")
                metrics_j["rmse_rel_x_m"] = float("nan")
                metrics_j["rmse_rel_y_m"] = float("nan")
                metrics_j["rmse_rel_z_m"] = float("nan")

        joint_metrics[j] = metrics_j

    # --- Глобальные метрики ---
    if all_dists_abs:
        all_concat_abs = np.concatenate(all_dists_abs)
        global_metrics: Dict[str, float] = {
            "n_samples": int(all_concat_abs.size),
            "rmse_m": float(np.sqrt(np.mean(all_concat_abs ** 2))),
            "mae_m": float(np.mean(np.abs(all_concat_abs))),
            "max_m": float(np.max(all_concat_abs)),
            "median_m": float(np.median(all_concat_abs)),
        }
    else:
        global_metrics = {
            "n_samples": 0,
            "rmse_m": float("nan"),
            "mae_m": float("nan"),
            "max_m": float("nan"),
            "median_m": float("nan"),
        }

    if all_dists_rel:
        all_concat_rel = np.concatenate(all_dists_rel)
        global_metrics["rmse_rel_m"] = float(np.sqrt(np.mean(all_concat_rel ** 2)))
    else:
        global_metrics["rmse_rel_m"] = float("nan")

    # --- Суставные углы и метрики согласия (scale-invariant, главная клиническая метрика) ---
    # Углы считаем на сырых данных и интерполируем на общую сетку t_common.
    v_ang_raw = compute_joint_angles(vicon_pts)
    c_ang_raw = compute_joint_angles(cal_pts)

    t_v_al_full = sync_info.get("t_v_aligned")
    t_c_al_full = sync_info.get("t_c_aligned")

    angle_metrics: Dict[str, Dict[str, float]] = {}
    angle_waveforms: Dict[str, Dict[str, np.ndarray]] = {}
    if t_v_al_full is not None and t_c_al_full is not None:
        for joint_name in set(v_ang_raw) & set(c_ang_raw):
            v_raw = v_ang_raw[joint_name]
            c_raw = c_ang_raw[joint_name]
            # Интерполяция на t_common (обе шкалы уже выровнены через align_time_and_interpolate)
            v_on_common = np.interp(t_common, t_v_al_full, v_raw)
            c_on_common = np.interp(t_common, t_c_al_full, c_raw)

            mask = (~np.isnan(v_on_common)) & (~np.isnan(c_on_common)) & eval_mask_extra
            if mask.sum() < 3:
                continue

            v_m = v_on_common[mask]
            c_m = c_on_common[mask]
            diff = v_m - c_m
            rmse = float(np.sqrt(np.mean(diff ** 2)))
            mae = float(np.mean(np.abs(diff)))
            bias = float(np.mean(diff))
            peak_diff = float(np.max(np.abs(diff)))
            icc_val, icc_ci = compute_icc_2_1(v_m, c_m)
            cmc = compute_cmc(v_m, c_m)
            ba = compute_bland_altman(v_m, c_m)

            angle_metrics[joint_name] = {
                "n": int(mask.sum()),
                "rmse_deg": rmse,
                "mae_deg": mae,
                "bias_deg": bias,
                "peak_abs_diff_deg": peak_diff,
                "icc_2_1": icc_val,
                "icc_ci_lo": float(icc_ci[0]),
                "icc_ci_hi": float(icc_ci[1]),
                "cmc": cmc,
                "ba_bias_deg": ba["bias"],
                "ba_loa_lo_deg": ba["loa_lo"],
                "ba_loa_hi_deg": ba["loa_hi"],
                "mcginley_class": mcginley_class(rmse),
                "vicon_mean_deg": float(np.mean(v_m)),
                "cal_mean_deg": float(np.mean(c_m)),
            }
            angle_waveforms[joint_name] = {"vicon": v_on_common, "cal": c_on_common}

    return {
        "t": t_common,
        "joints_used": joints_used,
        "vicon_transformed": vicon_transformed,
        "caliscope": cal_al,
        "joint_metrics": joint_metrics,
        "global_metrics": global_metrics,
        "transform": {"s_used": s_used, "R": R_used, "t": t_used, "s_diag": s_diag},
        "sync_info": sync_info,
        "static_window": static_window,
        "alignment_mode": alignment_mode,
        "align_mode_used": align_mode,
        "n_fit_frames": int(fit_mask.sum()),
        "n_eval_frames": int(eval_mask_extra.sum()),
        "angle_metrics": angle_metrics,
        "angle_waveforms": angle_waveforms,
    }


# ---------- Обработка всех пар файлов и запись сводки ----------

def process_all_pairs(
    pairs: List[Tuple[str, str]],
    vicon_fps: float = 100.0,
    cal_fps: float = 20.0,
    output_summary_path: str = "results_summary.csv",
) -> pd.DataFrame:
    """
    Обрабатывает все пары файлов и сохраняет сводку в CSV:
      trial, joint, n_samples, rmse_m, mae_m, max_m, median_m,
      rmse_x_m, rmse_y_m, rmse_z_m, rmse_rel_m, rmse_rel_x_m, rmse_rel_y_m, rmse_rel_z_m (если есть таз)
    """
    summary_rows: List[Dict[str, object]] = []
    sync_rows: List[Dict[str, object]] = []
    transform_rows: List[Dict[str, object]] = []
    angle_rows: List[Dict[str, object]] = []

    out_dir = os.path.dirname(output_summary_path) or "."
    angles_plot_dir = os.path.join(out_dir, "joint_angles")
    os.makedirs(angles_plot_dir, exist_ok=True)

    for idx, (vicon_path, cal_path) in enumerate(pairs, start=1):
        print(f"Обработка пары {idx}:")
        trial_name = f"trial_{idx}"

        # Запускаем оба режима выравнивания: legacy (similarity на всём) и new (rigid на статике)
        results_by_mode: Dict[str, Dict[str, object]] = {}
        for mode in ("legacy", "rigid_static"):
            results_by_mode[mode] = compute_errors_for_trial(
                vicon_path,
                cal_path,
                vicon_fps=vicon_fps,
                cal_fps=cal_fps,
                event_mode="xcorr",
                align_mode=mode,
            )

        # Sync-диагностика + статическое окно (одинаковы для обоих режимов; берём из new)
        ref = results_by_mode["rigid_static"]
        si = ref.get("sync_info", {})
        sw = ref.get("static_window")
        sync_rows.append({
            "trial": trial_name,
            "event_mode": si.get("event_mode"),
            "sync_joint": si.get("sync_joint"),
            "max_xcorr_shift_s": si.get("max_xcorr_shift"),
            "xcorr_shift_s": si.get("xcorr_shift_sec"),
            "xcorr_at_boundary": si.get("xcorr_at_boundary"),
            "z_peak_refine_v_s": si.get("z_peak_refine_v_sec"),
            "z_peak_refine_c_s": si.get("z_peak_refine_c_sec"),
            "static_t0_s": (sw[0] if sw is not None else None),
            "static_t1_s": (sw[1] if sw is not None else None),
            "static_duration_s": ((sw[1] - sw[0]) if sw is not None else None),
            "alignment_mode": ref.get("alignment_mode"),
        })

        # Diagnostics трансформации: s_used, s_diag, n_fit, n_eval — для каждого режима
        for mode, res_m in results_by_mode.items():
            tr = res_m.get("transform", {})
            transform_rows.append({
                "trial": trial_name,
                "align_mode": mode,
                "s_used": tr.get("s_used"),
                "s_diag": tr.get("s_diag"),
                "n_fit_frames": res_m.get("n_fit_frames"),
                "n_eval_frames": res_m.get("n_eval_frames"),
                "alignment_mode": res_m.get("alignment_mode"),
            })

        # Метрики по суставам — собираем wide-таблицу: одна строка на (trial, joint),
        # колонки метрик с суффиксами _legacy / _new
        joints_in_legacy = set(results_by_mode["legacy"]["joint_metrics"].keys())  # type: ignore[index]
        joints_in_new = set(results_by_mode["rigid_static"]["joint_metrics"].keys())  # type: ignore[index]
        all_joints = sorted(joints_in_legacy | joints_in_new)

        for joint in all_joints:
            row: Dict[str, object] = {"trial": trial_name, "joint": joint}
            for mode, suffix in (("legacy", "_legacy"), ("rigid_static", "_new")):
                jm = results_by_mode[mode]["joint_metrics"].get(joint, {})  # type: ignore[index]
                for k, v in jm.items():
                    row[f"{k}{suffix}"] = v
            summary_rows.append(row)

        # Глобальные метрики
        row_g: Dict[str, object] = {"trial": trial_name, "joint": "ALL"}
        for mode, suffix in (("legacy", "_legacy"), ("rigid_static", "_new")):
            for k, v in results_by_mode[mode]["global_metrics"].items():  # type: ignore[index]
                row_g[f"{k}{suffix}"] = v
        summary_rows.append(row_g)

        # Суставные углы + метрики согласия (берём из rigid_static режима — углы scale-invariant,
        # но eval_mask у rigid_static исключает статическое окно, что корректно).
        am = ref.get("angle_metrics", {})
        aw = ref.get("angle_waveforms", {})
        t_arr = ref.get("t")
        for joint_name, m in am.items():
            row_a: Dict[str, object] = {"trial": trial_name, "joint": joint_name}
            row_a.update(m)
            angle_rows.append(row_a)

        # PNG waveform для каждого trial: 3 плота (knee/hip/ankle) × 2 стороны
        joint_groups = [
            ("knee", ("L_knee", "R_knee")),
            ("hip", ("L_hip", "R_hip")),
            ("ankle", ("L_ankle", "R_ankle")),
        ]
        for group_name, joints in joint_groups:
            if not any(j in aw for j in joints):
                continue
            fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
            for ax_i, j in enumerate(joints):
                ax = axes[ax_i] if len(joints) > 1 else axes
                if j in aw and t_arr is not None:
                    v = aw[j]["vicon"]
                    c = aw[j]["cal"]
                    ax.plot(t_arr, v, label="Vicon", linewidth=1.0)
                    ax.plot(t_arr, c, label="Caliscope", linewidth=1.0, linestyle="--")
                    m = am.get(j, {})
                    title = f'{j}: RMSE={m.get("rmse_deg", float("nan")):.1f}°, CMC={m.get("cmc", float("nan")):.2f}, ICC={m.get("icc_2_1", float("nan")):.2f}'
                    ax.set_title(title)
                    ax.set_xlabel("Время, с")
                    ax.set_ylabel("Угол, °")
                    ax.grid(True)
                    ax.legend(fontsize=8)
                else:
                    ax.set_title(f"{j}: нет данных")
                    ax.axis("off")
            fig.suptitle(f"{trial_name}: {group_name}")
            plt.tight_layout()
            out_path = os.path.join(angles_plot_dir, f"{trial_name}_{group_name}.png")
            plt.savefig(out_path, dpi=140)
            plt.close(fig)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(output_summary_path, index=False)
    print(f"Итоговая сводка (legacy vs new) сохранена в {output_summary_path}")

    # Sync-диагностика
    out_dir = os.path.dirname(output_summary_path) or "."
    sync_path = os.path.join(out_dir, "sync_diagnostics.csv")
    pd.DataFrame(sync_rows).to_csv(sync_path, index=False)
    print(f"Sync-диагностика сохранена в {sync_path}")

    # Transform-диагностика
    transform_path = os.path.join(out_dir, "transform_diagnostics.csv")
    pd.DataFrame(transform_rows).to_csv(transform_path, index=False)
    print(f"Transform-диагностика сохранена в {transform_path}")

    # Суставные углы
    angles_path = os.path.join(out_dir, "angles_summary.csv")
    pd.DataFrame(angle_rows).to_csv(angles_path, index=False)
    print(f"Суставные углы и метрики согласия сохранены в {angles_path}")
    print(f"Waveform-графики сохранены в {angles_plot_dir}/")

    return df_sum

def debug_plot_jump(
    vicon_path: str,
    cal_path: str,
    vicon_fps: float = 100.0,
    cal_fps: float = 20.0,
    max_search_time: float = 2.0,
) -> None:
    """
    Визуализирует момент прыжка для одной пары Vicon + Caliscope:
      - вертикальное положение PELVIS (или LHIP) вокруг прыжка
      - модуль скорости вокруг прыжка
    Помогает проверить, корректно ли выбраны индексы прыжка.
    """
    # Загрузка данных
    frames, vicon_pts = load_vicon_points_with_pelvis(vicon_path)
    vicon_time = frames.astype(float) / vicon_fps

    cal_time, cal_pts = load_caliscope_points_with_pelvis(cal_path, fs=cal_fps)

    # Выбираем сустав для синхронизации
    if "PELVIS" in vicon_pts and "PELVIS" in cal_pts:
        sync_joint = "PELVIS"
    elif "LHIP" in vicon_pts and "LHIP" in cal_pts:
        sync_joint = "LHIP"
    else:
        raise ValueError("Нет общей точки PELVIS или LHIP для визуализации прыжка")

    p_v = vicon_pts[sync_joint]
    p_c = cal_pts[sync_joint]

    # Индексы прыжка по текущему алгоритму
    idx_v = detect_jump_index(vicon_time, p_v, max_search_time=max_search_time)
    idx_c = detect_jump_index(cal_time, p_c, max_search_time=max_search_time)

    print(f"[debug_plot_jump] Vicon: jump_idx={idx_v}, time={vicon_time[idx_v]:.3f} s")
    print(f"[debug_plot_jump] Caliscope: jump_idx={idx_c}, time={cal_time[idx_c]:.3f} s")

    # Переводим время так, чтобы прыжок был в 0
    t_v = vicon_time - vicon_time[idx_v]
    t_c = cal_time - cal_time[idx_c]

    # Окно просмотра вокруг прыжка
    win = 1.0  # секунды
    mask_v = (t_v >= -win) & (t_v <= win)
    mask_c = (t_c >= -win) & (t_c <= win)

    # ----- Фигура 1: вертикальная координата вокруг прыжка -----
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    # предполагаем, что вертикальная ось - Z (индекс 2)
    ax1.plot(t_v[mask_v], p_v[mask_v, 2], label="Vicon Z", linewidth=1.0)
    ax1.plot(t_c[mask_c], p_c[mask_c, 2], label="Caliscope Z", linewidth=1.0, linestyle="--")
    ax1.axvline(0.0, color="gray", linestyle=":")
    ax1.set_xlabel("Время относительно прыжка, с")
    ax1.set_ylabel(f"{sync_joint} Z, м")
    ax1.set_title(f"Вертикальное движение {sync_joint} вокруг прыжка")
    ax1.legend()
    ax1.grid(True)

    # ----- Фигура 2: модуль скорости вокруг прыжка -----
    # Скорости для Vicon
    dt_v = np.diff(vicon_time)
    dt_v[dt_v == 0] = np.min(dt_v[dt_v > 0]) if np.any(dt_v > 0) else 1.0
    vel_v = np.diff(p_v, axis=0) / dt_v[:, None]
    speed_v = np.linalg.norm(vel_v, axis=1)
    t_v_mid = 0.5 * (vicon_time[:-1] + vicon_time[1:]) - vicon_time[idx_v]

    # Скорости для Caliscope
    dt_c = np.diff(cal_time)
    dt_c[dt_c == 0] = np.min(dt_c[dt_c > 0]) if np.any(dt_c > 0) else 1.0
    vel_c = np.diff(p_c, axis=0) / dt_c[:, None]
    speed_c = np.linalg.norm(vel_c, axis=1)
    t_c_mid = 0.5 * (cal_time[:-1] + cal_time[1:]) - cal_time[idx_c]

    mask_v2 = (t_v_mid >= -win) & (t_v_mid <= win)
    mask_c2 = (t_c_mid >= -win) & (t_c_mid <= win)

    fig2, ax2 = plt.subplots(figsize=(10, 5))
    ax2.plot(t_v_mid[mask_v2], speed_v[mask_v2], label="Vicon speed", linewidth=1.0)
    ax2.plot(t_c_mid[mask_c2], speed_c[mask_c2], label="Caliscope speed", linewidth=1.0, linestyle="--")
    ax2.axvline(0.0, color="gray", linestyle=":")
    ax2.set_xlabel("Время относительно прыжка, с")
    ax2.set_ylabel(f"Скорость {sync_joint}, м/с")
    ax2.set_title(f"Модуль скорости {sync_joint} вокруг прыжка")
    ax2.legend()
    ax2.grid(True)

    plt.show()

def debug_plot_aligned_joint(
    vicon_path: str,
    cal_path: str,
    joint: str = "RANK",
    vicon_fps: float = 100.0,
    cal_fps: float = 20.0,
    event_mode: str = "speed",   # <--- НОВЫЙ параметр
) -> None:
    """
    Визуализирует выровненные траектории выбранного сустава (по умолчанию RANK):
      - Vicon (после подобия)
      - Caliscope
    по осям X, Y, Z во времени.
    Это помогает понять, нет ли фазового сдвига (разъезда по времени).
    """
    # Те же суставы, что и в основном коде
    joint_names = ["LHIP", "RHIP", "LKNE", "RKNE", "LANK", "RANK", "PELVIS"]

    # Загрузка данных
    frames, vicon_pts = load_vicon_points_with_pelvis(vicon_path)
    vicon_time = frames.astype(float) / vicon_fps
    cal_time, cal_pts = load_caliscope_points_with_pelvis(cal_path, fs=cal_fps)

    # Временное выравнивание и интерполяция
    t_common, vicon_al, cal_al, _sync_info = align_time_and_interpolate(
        vicon_time,
        vicon_pts,
        cal_time,
        cal_pts,
        joint_names,
        event_mode=event_mode,
        z_peak_window=(0.0, 5.0),
    )

    if joint not in vicon_al or joint not in cal_al:
        raise ValueError(f"Сустав {joint} не найден одновременно в Vicon и Caliscope")

    # Подготовка для подобия (как в compute_errors_for_trial)
    joints_used = [j for j in joint_names if j in vicon_al and j in cal_al]
    T = t_common.size

    A_list: List[np.ndarray] = []
    B_list: List[np.ndarray] = []

    mask_all = np.ones(T, dtype=bool)
    for j in joints_used:
        v = vicon_al[j]
        c = cal_al[j]
        mask_joint = (~np.isnan(v).any(axis=1)) & (~np.isnan(c).any(axis=1))
        mask_all &= mask_joint

    if not mask_all.any():
        raise ValueError("Все кадры содержат пропуски, нельзя оценить трансформацию")

    for j in joints_used:
        v = vicon_al[j][mask_all]
        c = cal_al[j][mask_all]
        A_list.append(v)
        B_list.append(c)

    A_all = np.concatenate(A_list, axis=0)
    B_all = np.concatenate(B_list, axis=0)

    s, R, t = compute_similarity_transform(A_all, B_all)

    # Применяем подобие только к выбранному суставу
    v_joint = vicon_al[joint]
    v_joint_tr = apply_similarity_transform(v_joint, s, R, t)
    c_joint = cal_al[joint]

    # Маска без NaN для конкретного сустава
    mask_joint = (~np.isnan(v_joint_tr).any(axis=1)) & (~np.isnan(c_joint).any(axis=1))

    t_plot = t_common[mask_joint]
    v_plot = v_joint_tr[mask_joint]
    c_plot = c_joint[mask_joint]

    # Визуализируем по осям X, Y, Z
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    axis_labels = ["X", "Y", "Z"]
    for i in range(3):
        axes[i].plot(t_plot, v_plot[:, i], label="Vicon (transformed)", linewidth=1.0)
        axes[i].plot(t_plot, c_plot[:, i], label="Caliscope", linewidth=1.0, linestyle="--")
        axes[i].set_ylabel(f"{joint} {axis_labels[i]}, м")
        axes[i].grid(True)
        if i == 0:
            axes[i].set_title(f"Сравнение траекторий {joint} по осям X/Y/Z (после выравнивания)")

    axes[-1].set_xlabel("Время, с")
    axes[0].legend()

    plt.tight_layout()
    plt.show()

def estimate_time_shift_by_xcorr(
    vicon_time: np.ndarray,
    vicon_point: np.ndarray,
    cal_time: np.ndarray,
    cal_point: np.ndarray,
    fs_grid: float = 100.0,
    max_shift: float = 2.0,
) -> float:
    """
    Оценивает глобальный временной сдвиг между Vicon и Caliscope по
    кросс-корреляции модуля скорости выбранной точки (обычно PELVIS).

    Возвращает shift_sec:
      если shift_sec > 0, то Caliscope ЗАДЕРЖИВАЕТСЯ относительно Vicon
      на shift_sec секунд и его нужно сдвинуть НАЗАД:
        t_c_aligned = cal_time - shift_sec
    """
    def compute_speed(time: np.ndarray, point: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = len(time)
        if n < 2:
            raise ValueError("Недостаточно точек для вычисления скорости")

        dt = np.diff(time)
        if np.any(dt == 0):
            non_zero = dt[dt > 0]
            if len(non_zero) == 0:
                dt[dt == 0] = 1.0
            else:
                dt[dt == 0] = np.min(non_zero)

        vel = np.diff(point, axis=0) / dt[:, None]
        speed = np.linalg.norm(vel, axis=1)
        t_mid = 0.5 * (time[:-1] + time[1:])
        return t_mid, speed

    # 1) Скорости для обеих систем
    t_v_speed, s_v = compute_speed(vicon_time, vicon_point)
    t_c_speed, s_c = compute_speed(cal_time, cal_point)

    # 2) Общий интервал
    start = max(t_v_speed[0], t_c_speed[0])
    end = min(t_v_speed[-1], t_c_speed[-1])
    if end - start <= 2.0 / fs_grid:
        raise ValueError("Слишком маленькое пересечение для оценки сдвига")

    t_grid = np.arange(start, end, 1.0 / fs_grid)

    s_vg = np.interp(t_grid, t_v_speed, s_v)
    s_cg = np.interp(t_grid, t_c_speed, s_c)

    # 3) Нормируем сигналы
    s_vg = s_vg - np.mean(s_vg)
    s_cg = s_cg - np.mean(s_cg)
    std_v = np.std(s_vg)
    std_c = np.std(s_cg)
    if std_v > 0:
        s_vg = s_vg / std_v
    if std_c > 0:
        s_cg = s_cg / std_c

    # 4) Кросс-корреляция: correlate( caliscope , vicon )
    corr = np.correlate(s_cg, s_vg, mode="full")
    lags = np.arange(-len(s_vg) + 1, len(s_cg))

    max_lag_samples = int(max_shift * fs_grid)
    mask = (lags >= -max_lag_samples) & (lags <= max_lag_samples)
    if not np.any(mask):
        raise ValueError("Нет лагов в заданном окне max_shift")

    corr_window = corr[mask]
    lags_window = lags[mask]

    best_idx = int(np.argmax(corr_window))
    best_lag = int(lags_window[best_idx])

    shift_sec = best_lag / fs_grid
    print(f"[xcorr] best_lag={best_lag} samples, shift_sec={shift_sec:.4f} s")
    return shift_sec

def plot_z_for_joint_all_trials(
    pairs: List[Tuple[str, str]],
    joint: str,
    vicon_fps: float,
    cal_fps: float,
    event_mode: str,
    output_dir: str,
) -> None:
    """
    Для каждой пары файлов строит график Z-координаты выбранного сустава:
      Vicon (после подобия) vs Caliscope
    и сохраняет в PNG-файлы в output_dir.

    joint: например, "PELVIS" или "RANK".
    """
    os.makedirs(output_dir, exist_ok=True)

    for idx, (vicon_path, cal_path) in enumerate(pairs, start=1):
        print(f"[plot_z] Пара {idx}: {os.path.basename(vicon_path)} vs {os.path.basename(cal_path)}")

        # Берём готовый пайплайн, чтобы не дублировать логику
        result = compute_errors_for_trial(
            vicon_path=vicon_path,
            cal_path=cal_path,
            vicon_fps=vicon_fps,
            cal_fps=cal_fps,
            event_mode=event_mode,
        )

        t = result["t"]
        vicon_transformed = result["vicon_transformed"]
        caliscope = result["caliscope"]

        if joint not in vicon_transformed or joint not in caliscope:
            print(f"  [plot_z] Сустав {joint} отсутствует в этой паре, пропускаю.")
            continue

        v = vicon_transformed[joint]
        c = caliscope[joint]

        # Маска без NaN
        mask = (~np.isnan(v).any(axis=1)) & (~np.isnan(c).any(axis=1))
        if not mask.any():
            print(f"  [plot_z] Все значения для {joint} содержат NaN, пропускаю.")
            continue

        t_plot = t[mask]
        v_plot = v[mask]
        c_plot = c[mask]

        # Строим график Z
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(t_plot, v_plot[:, 2], label="Vicon (transformed) Z", linewidth=1.0)
        ax.plot(t_plot, c_plot[:, 2], label="Caliscope Z", linewidth=1.0, linestyle="--")
        ax.set_xlabel("Время, с")
        ax.set_ylabel(f"{joint} Z, м")
        ax.set_title(f"{joint} Z во времени, пара {idx}")
        ax.grid(True)
        ax.legend()

        fname = f"{joint}_Z_trial_{idx}.png"
        out_path = os.path.join(output_dir, fname)
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close(fig)

        print(f"  [plot_z] Сохранён файл {out_path}")


def detect_heel_strikes_from_ankle_z(
    time: np.ndarray,
    ankle_z: np.ndarray,
    min_interval_s: float = 0.5,
) -> np.ndarray:
    """
    Грубый детектор моментов контакта стопы с опорой по локальным минимумам Z голеностопа.

    time        : (T,) массив времени (t_common)
    ankle_z     : (T,) массив Z-координаты голеностопа
    min_interval_s : минимальный интервал между событиями (сек), чтобы не ловить шум

    Возвращает массив индексов time[], соответствующих контактам.
    """
    T = time.size
    if T < 3:
        return np.array([], dtype=int)

    dz = np.diff(time)
    dt_median = float(np.median(dz[dz > 0])) if np.any(dz > 0) else 0.05
    min_distance_frames = max(1, int(min_interval_s / max(dt_median, 1e-6)))

    z = ankle_z
    events: List[int] = []
    last_idx = -min_distance_frames

    for i in range(1, T - 1):
        if np.isnan(z[i]) or np.isnan(z[i - 1]) or np.isnan(z[i + 1]):
            continue
        if z[i] <= z[i - 1] and z[i] < z[i + 1]:
            if i - last_idx >= min_distance_frames:
                events.append(i)
                last_idx = i

    return np.array(events, dtype=int)

def compute_spatiotemporal_for_trial(result: Dict[str, object]) -> Dict[str, float]:
    """
    Вычисляет пространственно-временные параметры шага для одной пары:
      - средняя длина шага по главной оси движения (Vicon и Caliscope)
      - ошибка по длине шага (абсолютная и относительная)
      - среднее время шага (Vicon и Caliscope)
      - каденс (Vicon и Caliscope) и ошибка по каденсу
    Использует RANK как опорную ногу.
    """
    t = result["t"]
    vicon_transformed: Dict[str, np.ndarray] = result["vicon_transformed"]  # type: ignore
    caliscope: Dict[str, np.ndarray] = result["caliscope"]  # type: ignore

    metrics: Dict[str, float] = {
        "mean_step_length_vicon_m": float("nan"),
        "mean_step_length_caliscope_m": float("nan"),
        "step_length_error_m": float("nan"),
        "step_length_error_rel_percent": float("nan"),
        "mean_step_time_vicon_s": float("nan"),
        "mean_step_time_caliscope_s": float("nan"),
        "cadence_vicon_steps_per_min": float("nan"),
        "cadence_caliscope_steps_per_min": float("nan"),
        "cadence_error_steps_per_min": float("nan"),
    }

    if "RANK" not in vicon_transformed or "RANK" not in caliscope:
        return metrics

    ankle_v = vicon_transformed["RANK"]
    ankle_c = caliscope["RANK"]

    z_v = ankle_v[:, 2]
    z_c = ankle_c[:, 2]

    # События шага по Vicon и Caliscope отдельно
    events_v = detect_heel_strikes_from_ankle_z(t, z_v, min_interval_s=0.5)
    events_c = detect_heel_strikes_from_ankle_z(t, z_c, min_interval_s=0.5)

    if events_v.size < 2 or events_c.size < 2:
        return metrics

    # Ось движения – та, по которой таз смещается сильнее всего
    if "PELVIS" in vicon_transformed:
        pelvis_v = vicon_transformed["PELVIS"]
    else:
        pelvis_v = ankle_v
    pelvis_range = np.ptp(pelvis_v, axis=0)
    forward_axis = int(np.argmax(np.abs(pelvis_range)))

    # --- Vicon: длина и время шага ---
    step_lengths_v: List[float] = []
    step_times_v: List[float] = []
    for k in range(events_v.size - 1):
        i0 = int(events_v[k])
        i1 = int(events_v[k + 1])
        if i1 <= i0:
            continue
        if np.isnan(ankle_v[i0, forward_axis]) or np.isnan(ankle_v[i1, forward_axis]):
            continue
        step_len = float(abs(ankle_v[i1, forward_axis] - ankle_v[i0, forward_axis]))
        step_time = float(t[i1] - t[i0])
        step_lengths_v.append(step_len)
        step_times_v.append(step_time)

    # --- Caliscope: длина и время шага ---
    step_lengths_c: List[float] = []
    step_times_c: List[float] = []
    for k in range(events_c.size - 1):
        i0 = int(events_c[k])
        i1 = int(events_c[k + 1])
        if i1 <= i0:
            continue
        if np.isnan(ankle_c[i0, forward_axis]) or np.isnan(ankle_c[i1, forward_axis]):
            continue
        step_len = float(abs(ankle_c[i1, forward_axis] - ankle_c[i0, forward_axis]))
        step_time = float(t[i1] - t[i0])
        step_lengths_c.append(step_len)
        step_times_c.append(step_time)

    if not step_lengths_v or not step_lengths_c or not step_times_v or not step_times_c:
        return metrics

    mean_step_length_v = float(np.mean(step_lengths_v))
    mean_step_length_c = float(np.mean(step_lengths_c))
    mean_step_time_v = float(np.mean(step_times_v))
    mean_step_time_c = float(np.mean(step_times_c))

    cadence_v = 60.0 / mean_step_time_v if mean_step_time_v > 0.0 else float("nan")
    cadence_c = 60.0 / mean_step_time_c if mean_step_time_c > 0.0 else float("nan")

    length_error = mean_step_length_c - mean_step_length_v
    length_error_rel = 100.0 * length_error / mean_step_length_v if mean_step_length_v > 0.0 else float("nan")
    cadence_error = cadence_c - cadence_v

    metrics["mean_step_length_vicon_m"] = mean_step_length_v
    metrics["mean_step_length_caliscope_m"] = mean_step_length_c
    metrics["step_length_error_m"] = length_error
    metrics["step_length_error_rel_percent"] = length_error_rel
    metrics["mean_step_time_vicon_s"] = mean_step_time_v
    metrics["mean_step_time_caliscope_s"] = mean_step_time_c
    metrics["cadence_vicon_steps_per_min"] = cadence_v
    metrics["cadence_caliscope_steps_per_min"] = cadence_c
    metrics["cadence_error_steps_per_min"] = cadence_error

    return metrics

def process_spatiotemporal_all_pairs(
    pairs: List[Tuple[str, str]],
    vicon_fps: float = 100.0,
    cal_fps: float = 20.0,
    output_summary_path: str = "spatiotemporal_summary.csv",
) -> pd.DataFrame:
    """
    Обрабатывает все пары файлов и сохраняет сводку по пространственно-временным
    параметрам шага в CSV:
      trial,
      mean_step_length_vicon_m, mean_step_length_caliscope_m,
      step_length_error_m, step_length_error_rel_percent,
      mean_step_time_vicon_s, mean_step_time_caliscope_s,
      cadence_vicon_steps_per_min, cadence_caliscope_steps_per_min,
      cadence_error_steps_per_min
    """
    rows: List[Dict[str, object]] = []

    for idx, (vicon_path, cal_path) in enumerate(pairs, start=1):
        print(f"Спат.-врем. параметры, пара {idx}:")
        result = compute_errors_for_trial(
            vicon_path,
            cal_path,
            vicon_fps=vicon_fps,
            cal_fps=cal_fps,
            event_mode="xcorr",
        )
        st_metrics = compute_spatiotemporal_for_trial(result)
        st_metrics_with_trial: Dict[str, object] = {"trial": f"trial_{idx}"}
        st_metrics_with_trial.update(st_metrics)
        rows.append(st_metrics_with_trial)

    df = pd.DataFrame(rows)
    df.to_csv(output_summary_path, index=False)
    print(f"Сводка по пространственно-временным параметрам сохранена в {output_summary_path}")
    return df

# ---------- Точка входа ----------

def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    results_dir = os.path.join(base_dir, "results")

    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    pairs: List[Tuple[str, str]] = [
        (os.path.join(data_dir, "1.xlsx"),  os.path.join(data_dir, "xyz_SIMPLE_HOLISTIC_labelled_1.csv")),
        (os.path.join(data_dir, "2.xlsx"),  os.path.join(data_dir, "xyz_SIMPLE_HOLISTIC_labelled_2.csv")),
        (os.path.join(data_dir, "3.xlsx"),  os.path.join(data_dir, "xyz_SIMPLE_HOLISTIC_labelled_3.csv")),
        (os.path.join(data_dir, "4.xlsx"),  os.path.join(data_dir, "xyz_SIMPLE_HOLISTIC_labelled_4.csv")),
        (os.path.join(data_dir, "5.xlsx"),  os.path.join(data_dir, "xyz_SIMPLE_HOLISTIC_labelled_5.csv")),
        (os.path.join(data_dir, "6.xlsx"),  os.path.join(data_dir, "xyz_SIMPLE_HOLISTIC_labelled_6.csv")),
        (os.path.join(data_dir, "7.xlsx"),  os.path.join(data_dir, "xyz_SIMPLE_HOLISTIC_labelled_7.csv")),
        (os.path.join(data_dir, "8.xlsx"),  os.path.join(data_dir, "xyz_SIMPLE_HOLISTIC_labelled_8.csv")),
        (os.path.join(data_dir, "9.xlsx"),  os.path.join(data_dir, "xyz_SIMPLE_HOLISTIC_labelled_9.csv")),
        (os.path.join(data_dir, "10.xlsx"), os.path.join(data_dir, "xyz_SIMPLE_HOLISTIC_labelled_10.csv")),
    ]

    summary_path = os.path.join(results_dir, "results_summary.csv")
    df_summary = process_all_pairs(
        pairs,
        vicon_fps=100.0,
        cal_fps=20.0,
        output_summary_path=summary_path,
    )
    print(df_summary)

    spatio_path = os.path.join(results_dir, "spatiotemporal_summary.csv")
    df_spatio = process_spatiotemporal_all_pairs(
        pairs,
        vicon_fps=100.0,
        cal_fps=20.0,
        output_summary_path=spatio_path,
    )
    print(df_spatio)

    # Дополнительно: графики Z для PELVIS и RANK по всем парам
    plot_z_for_joint_all_trials(
        pairs=pairs,
        joint="PELVIS",
        vicon_fps=100.0,
        cal_fps=20.0,
        event_mode="xcorr",
        output_dir=os.path.join(results_dir, "z_pelvis"),
    )
    plot_z_for_joint_all_trials(
        pairs=pairs,
        joint="RANK",
        vicon_fps=100.0,
        cal_fps=20.0,
        event_mode="xcorr",
        output_dir=os.path.join(results_dir, "z_rank"),
    )


if __name__ == "__main__":
    main()

    # при желании можно оставить отладку для первой пары
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    vicon_path = os.path.join(data_dir, "1.xlsx")
    cal_path = os.path.join(data_dir, "xyz_SIMPLE_HOLISTIC_labelled_1.csv")

    debug_plot_jump(vicon_path, cal_path, vicon_fps=100.0, cal_fps=20.0)
    debug_plot_aligned_joint(
        vicon_path,
        cal_path,
        joint="RANK",
        vicon_fps=100.0,
        cal_fps=20.0,
        event_mode="xcorr",
    )
