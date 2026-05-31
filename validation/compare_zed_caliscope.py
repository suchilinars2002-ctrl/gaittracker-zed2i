"""
Сравнение качества детекции походки двумя безмаркерными системами:
Caliscope (мультикамера + MediaPipe Holistic, 20 Гц, м) и ZED 2i (RGB-D, BODY_38, ~28 Гц, мм).

Данные: /Users/suchilin_ars/ДИПЛОМ_МАГИСТРАТУРЫ/070426_cameras_comparison
  - caliscope_project/recordings/recording_1..7/SIMPLE_HOLISTIC/xyz_SIMPLE_HOLISTIC_labelled.csv
  - zed/recording_N_YYYYMMDD_HHMMSS.csv

Переиспользует методологию из VvsC.py: синхронизация прыжком, статическое окно,
жёсткое выравнивание (без масштаба), метрики суставных углов, ICC, CMC, Bland-Altman.

ZED здесь играет роль «первой системы», Caliscope — «второй». Взаимное сравнение
(не валидация одной против другой) — Vicon как эталон пока отсутствует.
"""

from __future__ import annotations

import glob
import os
import sys
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Все подписи и шрифт на графиках — по-русски, Times New Roman
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False

# Импорт методологии
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import VvsC  # noqa: E402


# ---------- Пути к данным ----------

BASE = "/Users/suchilin_ars/ДИПЛОМ_МАГИСТРАТУРЫ/070426_cameras_comparison"
CAL_ROOT = os.path.join(BASE, "caliscope_project", "recordings")
ZED_ROOT = os.path.join(BASE, "zed")

# Папка результатов внутри основного проекта
RESULTS_DIR = "/Users/suchilin_ars/ДИПЛОМ_МАГИСТРАТУРЫ/caliscope_vicon_comparison/results_zed_vs_caliscope"
ANGLES_PLOT_DIR = os.path.join(RESULTS_DIR, "суставные_углы")
Z_PELVIS_DIR = os.path.join(RESULTS_DIR, "таз_вертикаль")


# Описания испытуемых (по словам автора работы)
SUBJECT_DESCR: Dict[int, str] = {
    1: "испытуемый №1 (дорожка)",
    2: "испытуемый №1 (дорожка)",
    3: "испытуемый №2 (дорожка)",
    4: "испытуемый №2 (дорожка)",
    5: "испытуемый №3 (дорожка)",
    6: "испытуемый №3 (свободная ходьба)",
    7: "испытуемый №1 (свободная ходьба)",
}


# ---------- Загрузчик ZED ----------

def load_zed_points(csv_path: str) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Читает CSV одной записи ZED (BODY_38) и возвращает:
      time: (N,) время в секундах относительно первого кадра
      points: dict[str -> (N,3)] координаты в метрах, в согласованной с Caliscope системе
                                 (x вправо, y вверх, z от камеры)

    Возвращаемые имена суставов:
      PELVIS, LHIP, RHIP, LKNE, RKNE, LANK, RANK, LSHO, RSHO, NOSE, LTOE, RTOE, LHEE, RHEE
    Плюс _pelvis_R — матрица системы координат таза (N,3,3).

    Примечания:
      - Исходные оси ZED: x вправо, y вниз, z вперёд (от камеры).
        Мы переставляем оси на соглашение «x вправо, y вперёд, z вверх» — то же,
        что и у Vicon/Caliscope. Это нужно, чтобы алгоритмы поиска прыжка и
        статического окна работали по оси z (вертикаль).
      - Если в записи несколько body_id - берётся тот, который встречается чаще всего.
    """
    df = pd.read_csv(csv_path)

    # Фильтр по основному субъекту. Стратегия:
    # 1) если body_id единственный - берём его;
    # 2) если несколько - выбираем тот, у которого в первые 30 с записи амплитуда
    #    вертикального движения таза (-y в исходных ZED-координатах) максимальна.
    #    Это гарантирует, что мы возьмём именно прыгающего субъекта, а не
    #    постороннего наблюдателя в кадре.
    body_ids = list(df["body_id"].unique())
    if len(body_ids) == 1:
        main_body = body_ids[0]
    else:
        t_ref = datetime.fromisoformat(str(df["wall_timestamp"].iloc[0]).replace("Z", ""))
        best_body = body_ids[0]
        best_amp = -1.0
        for bid in body_ids:
            sub = df[df["body_id"] == bid]
            if len(sub) < 20:
                continue
            times = np.array([
                (datetime.fromisoformat(str(ts).replace("Z", "")) - t_ref).total_seconds()
                for ts in sub["wall_timestamp"]
            ])
            mask = times <= 30.0
            if mask.sum() < 10:
                continue
            heights = -sub["pelvis_y"].to_numpy()[mask] / 1000.0
            amp = float(np.nanmax(heights) - np.nanmedian(heights))
            if amp > best_amp:
                best_amp = amp
                best_body = bid
        main_body = best_body
    df = df[df["body_id"] == main_body].reset_index(drop=True)

    # Время относительно первого кадра по wall_timestamp (ISO 8601)
    t0 = datetime.fromisoformat(str(df["wall_timestamp"].iloc[0]).replace("Z", ""))
    times = np.array([
        (datetime.fromisoformat(str(ts).replace("Z", "")) - t0).total_seconds()
        for ts in df["wall_timestamp"]
    ])

    # Имена точек ZED -> унифицированные
    zed_mapping = {
        "pelvis": "PELVIS",
        "left_hip": "LHIP", "right_hip": "RHIP",
        "left_knee": "LKNE", "right_knee": "RKNE",
        "left_ankle": "LANK", "right_ankle": "RANK",
        "left_shoulder": "LSHO", "right_shoulder": "RSHO",
        "nose": "NOSE",
        "left_big_toe": "LTOE", "right_big_toe": "RTOE",
        "left_heel": "LHEE", "right_heel": "RHEE",
    }

    points: Dict[str, np.ndarray] = {}
    for zed_name, uni_name in zed_mapping.items():
        cols = [f"{zed_name}_x", f"{zed_name}_y", f"{zed_name}_z"]
        if all(c in df.columns for c in cols):
            arr_mm = df[cols].to_numpy().astype(float)
            # Перевод в метры и перестановка осей на соглашение «x вправо, y вперёд, z вверх»:
            #   Vicon/Caliscope ось x (вправо) <- ZED x (вправо)
            #   Vicon/Caliscope ось y (вперёд) <- ZED z (вперёд от камеры)
            #   Vicon/Caliscope ось z (вверх)  <- -ZED y (у ZED y направлен вниз)
            x_new = arr_mm[:, 0] / 1000.0
            y_new = arr_mm[:, 2] / 1000.0
            z_new = -arr_mm[:, 1] / 1000.0
            points[uni_name] = np.stack([x_new, y_new, z_new], axis=1)

    # Pelvic CS — через shoulders + nose как опорное направление anterior
    if all(k in points for k in ("LHIP", "RHIP", "LSHO", "RSHO")):
        points["_pelvis_R"] = VvsC.build_caliscope_pelvic_cs(
            points["LHIP"], points["RHIP"], points["LSHO"], points["RSHO"],
            anterior_ref=points.get("NOSE"),
        )

    return times, points


# ---------- Синхронизация по прыжку ----------

def _find_jump_time(
    time: np.ndarray,
    pelvis_xyz: np.ndarray,
    max_time_s: float = 30.0,
) -> float:
    """
    Ищет момент пика вертикали таза (ось Z, индекс 2) в первые max_time_s секунд
    записи. Возвращает время пика в секундах. Предполагает, что по протоколу в
    первые 30 с находится синхро-прыжок, во время которого вертикаль таза
    кратковременно достигает максимума.

    Устойчив к пропускам (NaN) и к тому, что разные системы могут иметь разные
    задержки старта записи до 15-20 с.
    """
    mask = (time <= max_time_s) & ~np.isnan(pelvis_xyz).any(axis=1)
    if mask.sum() < 3:
        return float(time[0])
    z = pelvis_xyz[mask, 2]
    t = time[mask]
    return float(t[int(np.argmax(z))])


# ---------- Определение пар файлов ----------

def find_pairs() -> List[Tuple[int, str, str]]:
    """Возвращает список троек (номер записи, путь к Caliscope CSV, путь к ZED CSV)."""
    pairs: List[Tuple[int, str, str]] = []
    for i in range(1, 8):
        cal = os.path.join(CAL_ROOT, f"recording_{i}", "SIMPLE_HOLISTIC",
                           "xyz_SIMPLE_HOLISTIC_labelled.csv")
        zed_candidates = glob.glob(os.path.join(ZED_ROOT, f"recording_{i}_*.csv"))
        if os.path.isfile(cal) and zed_candidates:
            pairs.append((i, cal, zed_candidates[0]))
    return pairs


# ---------- Метрики для одной пары ----------

def compute_pair_metrics(
    zed_csv: str,
    cal_csv: str,
    joint_names: Optional[List[str]] = None,
    align_mode: str = "rigid_static",
) -> Dict[str, object]:
    """
    Считает метрики согласия Caliscope vs ZED по одной паре записей.

    «Первая система» (соответствует Vicon-у в оригинальном пайплайне) — ZED.
    «Вторая система» — Caliscope.

    Жёсткое выравнивание подбирается на статическом окне (T-поза перед прыжком);
    метрики — на оставшихся кадрах (без утечки данных).
    """
    if joint_names is None:
        joint_names = ["LHIP", "RHIP", "LKNE", "RKNE", "LANK", "RANK", "PELVIS"]

    # Загрузка
    z_time, z_pts = load_zed_points(zed_csv)
    c_time, c_pts = VvsC.load_caliscope_points_with_pelvis(cal_csv, fs=20.0)

    # Синхронизация по прыжку: ищем пик вертикали таза в первых 30 с записи в обеих
    # системах, выравниваем оси так, чтобы эти пики оказались в t=0. Окно 30 с
    # выбрано потому, что по протоколу прыжок всегда в начале, но фактический момент
    # может сместиться до 15-20 с из-за задержки запуска двух систем оператором.
    t_jump_z = _find_jump_time(z_time, z_pts["PELVIS"], max_time_s=30.0)
    t_jump_c = _find_jump_time(c_time, c_pts["PELVIS"], max_time_s=30.0)

    t_z_al = z_time - t_jump_z
    t_c_al = c_time - t_jump_c

    # Общая временная сетка = сетка Caliscope в зоне пересечения
    start_t = max(t_z_al[0], t_c_al[0])
    end_t = min(t_z_al[-1], t_c_al[-1])
    mask_c = (t_c_al >= start_t) & (t_c_al <= end_t)
    t_common = t_c_al[mask_c]
    if t_common.size < 2:
        raise RuntimeError("Нет пересечения по времени между ZED и Caliscope")

    def _interp3(t_src, vals, t_tgt):
        return np.column_stack([
            np.interp(t_tgt, t_src, vals[:, 0]),
            np.interp(t_tgt, t_src, vals[:, 1]),
            np.interp(t_tgt, t_src, vals[:, 2]),
        ])

    z_al: Dict[str, np.ndarray] = {}
    c_al: Dict[str, np.ndarray] = {}
    for name in joint_names:
        if name in z_pts:
            z_al[name] = _interp3(t_z_al, z_pts[name], t_common)
        if name in c_pts:
            c_al[name] = c_pts[name][mask_c]

    sync_info = {
        "t_jump_zed_s": float(t_jump_z),
        "t_jump_cal_s": float(t_jump_c),
        "shift_s": float(t_jump_c - t_jump_z),
        "t_v_aligned": t_z_al,
        "t_c_aligned": t_c_al,
        # поля для совместимости с отчётной логикой
        "event_mode": "jump_peak",
        "sync_joint": "PELVIS",
        "max_xcorr_shift": None,
        "xcorr_shift_sec": None,
        "xcorr_at_boundary": False,
        "z_peak_refine_v_sec": float(t_jump_z),
        "z_peak_refine_c_sec": float(t_jump_c),
    }

    # Статическое окно по PELVIS ZED на выровненной оси
    static_window: Optional[Tuple[float, float]] = None
    alignment_mode = "full_record_fallback"
    if "PELVIS" in z_pts and "t_v_aligned" in sync_info:
        t_v_al_raw = sync_info["t_v_aligned"]  # type: ignore[index]
        static_window = VvsC.find_static_window(
            t_v_al_raw, z_pts["PELVIS"],
            search_range=(-3.0, -0.3),
            std_thresh_m=0.030, vel_thresh_mps=0.05,
            min_duration_s=0.3,
        )
        alignment_mode = VvsC.classify_alignment_mode(static_window)

    joints_used = [j for j in joint_names if j in z_al and j in c_al]
    if not joints_used:
        raise RuntimeError("Нет общих суставов между ZED и Caliscope")

    T = t_common.size

    # Маска всех кадров без NaN
    mask_all = np.ones(T, dtype=bool)
    for j in joints_used:
        mask_joint = (~np.isnan(z_al[j]).any(axis=1)) & (~np.isnan(c_al[j]).any(axis=1))
        mask_all &= mask_joint
    if not mask_all.any():
        raise RuntimeError("Все кадры содержат пропуски")

    # Разделение на fit (статика) и eval (остальное)
    if (align_mode == "rigid_static" and static_window is not None
            and alignment_mode != "full_record_fallback"):
        in_static = (t_common >= static_window[0]) & (t_common <= static_window[1])
        fit_mask = mask_all & in_static
        eval_mask = mask_all & ~in_static
        if fit_mask.sum() < 15:
            fit_mask = mask_all
            eval_mask = mask_all
            alignment_mode = "full_record_fallback"
    else:
        fit_mask = mask_all
        eval_mask = mask_all

    # Сборка точек для Прокруста
    A_fit = np.concatenate([z_al[j][fit_mask] for j in joints_used], axis=0)
    B_fit = np.concatenate([c_al[j][fit_mask] for j in joints_used], axis=0)
    s_diag, _, _ = VvsC.compute_similarity_transform(A_fit, B_fit)
    R_used, t_used = VvsC.compute_rigid_transform(A_fit, B_fit)

    # Применяем rigid к ZED
    z_transformed = {j: VvsC.apply_rigid_transform(z_al[j], R_used, t_used) for j in joints_used}

    # Позиционные метрики
    has_pelvis = "PELVIS" in z_transformed and "PELVIS" in c_al
    joint_metrics: Dict[str, Dict[str, float]] = {}
    all_abs: List[np.ndarray] = []
    all_rel: List[np.ndarray] = []
    for j in joints_used:
        v = z_transformed[j]
        c = c_al[j]
        mask = (~np.isnan(v - c).any(axis=1)) & eval_mask
        if not mask.any():
            continue
        diff = (v - c)[mask]
        dists = np.linalg.norm(diff, axis=1)
        all_abs.append(dists)
        metrics = {
            "n": int(mask.sum()),
            "rmse_m": float(np.sqrt(np.mean(dists ** 2))),
            "mae_m": float(np.mean(np.abs(dists))),
            "max_m": float(np.max(dists)),
            "median_m": float(np.median(dists)),
        }
        if has_pelvis:
            v_rel = z_transformed[j] - z_transformed["PELVIS"]
            c_rel = c_al[j] - c_al["PELVIS"]
            diff_r = (v_rel - c_rel)[mask]
            dists_r = np.linalg.norm(diff_r, axis=1)
            all_rel.append(dists_r)
            metrics["rmse_rel_m"] = float(np.sqrt(np.mean(dists_r ** 2)))
        joint_metrics[j] = metrics

    # Углы и метрики согласия (как в VvsC)
    t_z = sync_info["t_v_aligned"]  # type: ignore[index]
    t_c = sync_info["t_c_aligned"]  # type: ignore[index]

    z_ang = VvsC.compute_joint_angles(z_pts)
    c_ang = VvsC.compute_joint_angles(c_pts)

    angle_metrics: Dict[str, Dict[str, float]] = {}
    angle_waveforms: Dict[str, Dict[str, np.ndarray]] = {}
    for j in set(z_ang) & set(c_ang):
        v_interp = np.interp(t_common, t_z, z_ang[j])
        c_interp = np.interp(t_common, t_c, c_ang[j])
        mask = (~np.isnan(v_interp)) & (~np.isnan(c_interp)) & eval_mask
        if mask.sum() < 3:
            continue
        v_m = v_interp[mask]; c_m = c_interp[mask]
        diff = v_m - c_m
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        icc, icc_ci = VvsC.compute_icc_2_1(v_m, c_m)
        cmc = VvsC.compute_cmc(v_m, c_m)
        ba = VvsC.compute_bland_altman(v_m, c_m)
        angle_metrics[j] = {
            "n": int(mask.sum()),
            "rmse_deg": rmse,
            "mae_deg": float(np.mean(np.abs(diff))),
            "bias_deg": float(np.mean(diff)),
            "icc_2_1": icc,
            "icc_ci_lo": float(icc_ci[0]),
            "icc_ci_hi": float(icc_ci[1]),
            "cmc": cmc,
            "ba_bias_deg": ba["bias"],
            "ba_loa_lo_deg": ba["loa_lo"],
            "ba_loa_hi_deg": ba["loa_hi"],
            "mcginley_class": VvsC.mcginley_class(rmse),
            "zed_mean_deg": float(np.mean(v_m)),
            "cal_mean_deg": float(np.mean(c_m)),
        }
        angle_waveforms[j] = {"zed": v_interp, "cal": c_interp}

    # Глобальные позиционные
    global_metrics = {}
    if all_abs:
        cat = np.concatenate(all_abs)
        global_metrics = {
            "n": int(cat.size),
            "rmse_m": float(np.sqrt(np.mean(cat ** 2))),
            "mae_m": float(np.mean(cat)),
            "max_m": float(np.max(cat)),
            "median_m": float(np.median(cat)),
        }
    if all_rel:
        global_metrics["rmse_rel_m"] = float(np.sqrt(np.mean(np.concatenate(all_rel) ** 2)))

    return {
        "t_common": t_common,
        "zed_transformed": z_transformed,
        "cal_aligned": c_al,
        "joint_metrics": joint_metrics,
        "global_metrics": global_metrics,
        "angle_metrics": angle_metrics,
        "angle_waveforms": angle_waveforms,
        "sync_info": sync_info,
        "static_window": static_window,
        "alignment_mode": alignment_mode,
        "s_diag": float(s_diag),
        "n_fit": int(fit_mask.sum()),
        "n_eval": int(eval_mask.sum()),
    }


# ---------- Графики ----------

RU_ANGLE_NAMES = {
    "L_knee": "Коленный сустав, левая нога",
    "R_knee": "Коленный сустав, правая нога",
    "L_hip": "Тазобедренный сустав, левая нога",
    "R_hip": "Тазобедренный сустав, правая нога",
    "L_ankle": "Голеностоп, левая нога",
    "R_ankle": "Голеностоп, правая нога",
}

RU_GROUP_NAMES = {
    "knee": "Коленный сустав",
    "hip": "Тазобедренный сустав",
    "ankle": "Голеностоп",
}


def plot_angle_waveforms(res: Dict[str, object], rec_idx: int, out_dir: str) -> None:
    """PNG с гониограммами: 3 группы × 2 стороны. Подписи на русском."""
    os.makedirs(out_dir, exist_ok=True)
    aw = res["angle_waveforms"]  # type: ignore[index]
    am = res["angle_metrics"]  # type: ignore[index]
    t_arr = res["t_common"]  # type: ignore[index]
    groups = [("knee", ("L_knee", "R_knee")),
              ("hip", ("L_hip", "R_hip")),
              ("ankle", ("L_ankle", "R_ankle"))]
    for grp_name, joints in groups:
        if not any(j in aw for j in joints):
            continue
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
        for ax_i, j in enumerate(joints):
            ax = axes[ax_i]
            if j in aw:
                v = aw[j]["zed"]
                c = aw[j]["cal"]
                ax.plot(t_arr, v, color="#1f77b4", linewidth=1.3, label="ZED 2i")
                ax.plot(t_arr, c, color="#d62728", linewidth=1.3, linestyle="--", label="Caliscope")
                m = am.get(j, {})
                title = (
                    f"{RU_ANGLE_NAMES[j]}: "
                    f"ошибка {m.get('rmse_deg', float('nan')):.1f}°, "
                    f"сходство формы (КМК) {m.get('cmc', float('nan')):.2f}, "
                    f"согласие (ВКК) {m.get('icc_2_1', float('nan')):.2f}"
                )
                ax.set_title(title, fontsize=11)
                ax.set_xlabel("Время, с", fontsize=11)
                ax.set_ylabel("Угол, градусы", fontsize=11)
                ax.grid(True, alpha=0.3)
                ax.legend(loc="best", fontsize=10)
            else:
                ax.set_title(f"{RU_ANGLE_NAMES.get(j, j)}: нет данных", fontsize=11)
                ax.axis("off")
        fig.suptitle(f"Запись №{rec_idx} - {SUBJECT_DESCR.get(rec_idx, '')}. "
                     f"Сравнение гониограмм: {RU_GROUP_NAMES[grp_name]}", fontsize=12)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        out_path = os.path.join(out_dir, f"запись_{rec_idx}_{grp_name}.png")
        plt.savefig(out_path, dpi=140)
        plt.close(fig)


def plot_pelvis_z(res: Dict[str, object], rec_idx: int, out_dir: str) -> None:
    """Вертикальная траектория таза (ZED transformed vs Caliscope). Только на eval-кадрах."""
    os.makedirs(out_dir, exist_ok=True)
    z_t = res["zed_transformed"]  # type: ignore[index]
    c_a = res["cal_aligned"]  # type: ignore[index]
    t_arr = res["t_common"]  # type: ignore[index]
    if "PELVIS" not in z_t or "PELVIS" not in c_a:
        return
    zz = z_t["PELVIS"][:, 2]  # после перестановки осей в ZED z — это вертикаль
    cz = c_a["PELVIS"][:, 2]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t_arr, zz, color="#1f77b4", linewidth=1.2, label="ZED 2i")
    ax.plot(t_arr, cz, color="#d62728", linewidth=1.2, linestyle="--", label="Caliscope")
    ax.axvline(0.0, color="gray", linewidth=0.6, linestyle=":")
    ax.set_xlabel("Время, с (0 - момент прыжка)", fontsize=11)
    ax.set_ylabel("Вертикальное положение таза, м", fontsize=11)
    ax.set_title(f"Запись №{rec_idx} - {SUBJECT_DESCR.get(rec_idx, '')}. "
                 f"Вертикаль таза после временного и жёсткого выравнивания",
                 fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    plt.tight_layout()
    out_path = os.path.join(out_dir, f"таз_вертикаль_запись_{rec_idx}.png")
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


# ---------- Прогон по всем записям ----------

def run_all() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    pairs = find_pairs()
    print(f"Найдено пар записей: {len(pairs)}")

    summary_rows: List[Dict[str, object]] = []
    angle_rows: List[Dict[str, object]] = []
    sync_rows: List[Dict[str, object]] = []

    for rec_idx, cal_csv, zed_csv in pairs:
        print(f"\n=== Запись {rec_idx}: {SUBJECT_DESCR.get(rec_idx, '')}")
        try:
            res = compute_pair_metrics(zed_csv, cal_csv, align_mode="rigid_static")
        except Exception as exc:
            print(f"  [ошибка] {exc}")
            continue

        trial = f"запись_{rec_idx}"
        am = res["angle_metrics"]  # type: ignore[index]
        jm = res["joint_metrics"]  # type: ignore[index]
        g = res["global_metrics"]  # type: ignore[index]
        si = res["sync_info"]  # type: ignore[index]
        sw = res["static_window"]  # type: ignore[index]

        sync_rows.append({
            "запись": trial,
            "испытуемый": SUBJECT_DESCR.get(rec_idx, ""),
            "сдвиг_ккр_с": si.get("xcorr_shift_sec"),
            "на_границе": si.get("xcorr_at_boundary"),
            "пик_z_zed_с": si.get("z_peak_refine_v_sec"),
            "пик_z_cal_с": si.get("z_peak_refine_c_sec"),
            "статика_длина_с": (sw[1] - sw[0]) if sw is not None else None,
            "режим_выравнивания": res["alignment_mode"],
            "s_диагн": res["s_diag"],
            "n_fit": res["n_fit"],
            "n_eval": res["n_eval"],
        })

        for joint, m in jm.items():
            row = {"запись": trial, "сустав": joint}
            row.update(m)
            summary_rows.append(row)
        if g:
            row_g = {"запись": trial, "сустав": "ВСЕ"}
            row_g.update(g)
            summary_rows.append(row_g)

        for j, m in am.items():
            row = {"запись": trial, "сустав": j}
            row.update(m)
            angle_rows.append(row)

        plot_angle_waveforms(res, rec_idx, ANGLES_PLOT_DIR)
        plot_pelvis_z(res, rec_idx, Z_PELVIS_DIR)

    # Сохраняем таблицы
    pd.DataFrame(summary_rows).to_csv(os.path.join(RESULTS_DIR, "сводка_позиция.csv"),
                                       index=False)
    pd.DataFrame(angle_rows).to_csv(os.path.join(RESULTS_DIR, "сводка_углы.csv"),
                                     index=False)
    pd.DataFrame(sync_rows).to_csv(os.path.join(RESULTS_DIR, "сводка_синхронизация.csv"),
                                    index=False)

    print(f"\nГотово. Результаты в {RESULTS_DIR}/")


if __name__ == "__main__":
    run_all()
