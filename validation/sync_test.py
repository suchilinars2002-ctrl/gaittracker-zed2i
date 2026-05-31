"""
Изолированный тест синхронизации Vicon ↔ ZED.

НЕ pipeline, НЕ html. Только:
  1) Применить несколько методов синхронизации.
  2) Для каждого метода — нарисовать скелеты Vicon и ZED в момент шага
     (с разносом пяток) + таблица позиционных ошибок по суставам.
  3) Сохранить картинки + CSV-таблицы в results/sync_test/.

Конфиг берётся из config.csv. Для тестов изменения времени/выбора кадра — здесь.
"""
from __future__ import annotations
import os, sys, csv, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

CUR = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(CUR)
DATA = os.path.join(PROJ, "070426_cameras_comparison")
OUT  = os.path.join(CUR, "results", "sync_test")
os.makedirs(OUT, exist_ok=True)

sys.path.insert(0, os.path.join(PROJ, "caliscope_vicon_comparison"))
sys.path.insert(0, os.path.join(PROJ, "caliscope_vicon_comparison", "scripts"))

import VvsC
from compare_three_systems import (load_vicon_main, load_vicon_ampl_extras,
    _find_jump_time_robust, JOINTS, JOINT_RU)
from compare_zed_caliscope import load_zed_points
sys.path.insert(0, CUR)
from compare_vicon_zed import (load_vicon_heel_markers, load_vicon_full_skeleton,
    load_zed_full_skeleton, VICON_BONES, ZED_BONES, ZED_FULL_KEYPOINTS,
    JOINTS_FOR_POSITION)

plt.rcParams["axes.unicode_minus"] = False
SYS_COLORS = {"vicon": "#2ca02c", "zed": "#1f77b4"}


def _interp3(t_src, vals, t_tgt):
    return np.column_stack([np.interp(t_tgt, t_src, vals[:, i]) for i in range(3)])


# ============================================================
# Методы синхронизации
# ============================================================

def sync_jump(t_v, pelvis_v, t_z, pelvis_z):
    """Простой sync по прыжку (argmax Z PELVIS)."""
    t_jv = _find_jump_time_robust(t_v, pelvis_v, 0.0, 200.0)
    t_jz = _find_jump_time_robust(t_z, pelvis_z, 0.0, 200.0)
    return t_jv - t_jz, {"t_jump_v": t_jv, "t_jump_z": t_jz}


def sync_xcorr(t_v, pelvis_v, t_z, pelvis_z, max_shift=200.0, fs=50.0):
    """Глобальный xcorr вертикальной скорости таза."""
    def speed_z(t, P):
        dt = np.diff(t); dt[dt<=0] = np.median(dt[dt>0]) if np.any(dt>0) else 0.01
        v = np.diff(P[:,2])/dt
        return np.concatenate([v, [v[-1]]])
    sp_v = speed_z(t_v, pelvis_v); sp_z = speed_z(t_z, pelvis_z)
    full_start = min(t_v[0], t_z[0]); full_end = max(t_v[-1], t_z[-1])
    grid = np.arange(full_start, full_end, 1/fs)
    a = np.interp(grid, t_v, sp_v, left=0, right=0)
    b = np.interp(grid, t_z, sp_z, left=0, right=0)
    a -= a.mean(); b -= b.mean()
    a /= (a.std()+1e-9); b /= (b.std()+1e-9)
    corr = np.correlate(a, b, mode="full")/len(a)
    lags = (np.arange(-len(a)+1, len(b)))/fs
    mask = np.abs(lags) <= max_shift
    cw = corr[mask]; lw = lags[mask]
    bi = int(np.argmax(cw))
    pq = float((cw[bi]-cw.mean())/(cw.std()+1e-9))
    return float(lw[bi]), {"peak_q": pq}


def sync_procrustes_optimized(t_v, v_pts, t_z, z_pts, rough_shift, search_range=3.0):
    """Procrustes-aware grid search вокруг rough_shift."""
    def evaluate(shift_try):
        t_z_try = t_z + shift_try
        s_t = max(t_v[0], t_z_try[0]); e_t = min(t_v[-1], t_z_try[-1])
        if e_t-s_t < 8: return float('inf')
        tc = np.arange(s_t, e_t, 1/20.0)
        v_int = {j: _interp3(t_v, v_pts[j], tc) for j in JOINTS if j in v_pts}
        z_int = {j: _interp3(t_z_try, z_pts[j], tc) for j in JOINTS if j in z_pts}
        static = (tc >= s_t) & (tc <= s_t+2)
        ju = [j for j in JOINTS if j in v_int and j in z_int]
        if not ju: return float('inf')
        A = np.concatenate([z_int[j][static] for j in ju])
        B = np.concatenate([v_int[j][static] for j in ju])
        m = ~(np.isnan(A).any(axis=1)|np.isnan(B).any(axis=1))
        A=A[m]; B=B[m]
        if len(A)<5: return float('inf')
        Rr, tr = VvsC.compute_rigid_transform(A, B)
        eval_m = tc > s_t+4
        errs = []
        for j in ju:
            pv = v_int[j][eval_m]
            pz = VvsC.apply_rigid_transform(z_int[j], Rr, tr)[eval_m]
            d = pv - pz
            vv = ~np.isnan(d).any(axis=1)
            if vv.sum()<5: continue
            errs.append(np.linalg.norm(d[vv], axis=1).mean())
        return float(np.mean(errs)) if errs else float('inf')

    best = rough_shift; be = evaluate(rough_shift)
    for s in np.arange(rough_shift-search_range, rough_shift+search_range, 0.05):
        e = evaluate(s)
        if e < be: be = e; best = s
    for s in np.arange(best-0.20, best+0.20, 0.01):
        e = evaluate(s)
        if e < be: be = e; best = s
    return float(best), {"avg_err_m": float(be)}


# ============================================================
# Совмещение и таблица ошибок
# ============================================================

def apply_sync_and_metrics(t_v, v_pts, full_vicon, t_z, z_pts, full_zed_raw, shift):
    """Применить shift, найти Procrustes на статике, вернуть метрики ошибок и преобразованные данные."""
    t_z_al = t_z + shift
    s_t = max(t_v[0], t_z_al[0]); e_t = min(t_v[-1], t_z_al[-1])
    if e_t-s_t < 8: return None
    t_common = np.arange(s_t, e_t, 1/20.0)
    al = {"vicon": {}, "zed": {}}
    for j in JOINTS + ["LASI","RASI","LPSI","RPSI","LHEE","RHEE","LTOE","RTOE","LSHO","RSHO"]:
        if j in v_pts: al["vicon"][j] = _interp3(t_v, v_pts[j], t_common)
        if j in z_pts: al["zed"][j] = _interp3(t_z_al, z_pts[j], t_common)

    # ZED full skeleton, тоже интерполируем (для рисования)
    full_vicon_t = {nm: _interp3(t_v, arr, t_common) for nm, arr in full_vicon.items()}
    full_zed_t = {}
    # full_zed_raw уже с применённым shift через t_zed_full + shift
    # т.к. на входе сюда передаётся уже сдвинутый
    for nm, (t_arr, arr) in full_zed_raw.items():
        full_zed_t[nm] = _interp3(t_arr + shift, arr, t_common)

    # static window
    static = (t_common >= s_t) & (t_common <= s_t+2)
    ju = [j for j in JOINTS if j in al["vicon"] and j in al["zed"]]
    A = np.concatenate([al["zed"][j][static] for j in ju])
    B = np.concatenate([al["vicon"][j][static] for j in ju])
    m = ~(np.isnan(A).any(axis=1)|np.isnan(B).any(axis=1))
    A=A[m]; B=B[m]
    if len(A) < 5: return None
    s_diag, _, _ = VvsC.compute_similarity_transform(A, B)
    R_, t_ = VvsC.compute_rigid_transform(A, B)
    T_z = {j: VvsC.apply_rigid_transform(al["zed"][j], R_, t_) for j in al["zed"]}
    T_full_zed = {nm: VvsC.apply_rigid_transform(arr, R_, t_) for nm, arr in full_zed_t.items()}

    # eval mask: исключаем static ±2с
    eval_m = (t_common > s_t+4)

    # Таблица ошибок по суставам
    table = {}
    all_dists = []
    for j in JOINTS_FOR_POSITION:
        if j not in al["vicon"] or j not in T_z: continue
        d = al["vicon"][j][eval_m] - T_z[j][eval_m]
        vv = ~np.isnan(d).any(axis=1)
        if vv.sum() < 5: continue
        dists = np.linalg.norm(d[vv], axis=1) * 1000
        all_dists.append(dists)
        table[j] = {
            "rmse_mm": float(np.sqrt(np.mean(dists**2))),
            "mae_mm": float(np.mean(dists)),
            "median_mm": float(np.median(dists)),
            "p95_mm": float(np.percentile(dists, 95)),
            "n": int(len(dists)),
        }
    global_err = {}
    if all_dists:
        cat = np.concatenate(all_dists)
        global_err = {
            "rmse_mm": float(np.sqrt(np.mean(cat**2))),
            "median_mm": float(np.median(cat)),
            "p95_mm": float(np.percentile(cat, 95)),
        }

    return {
        "t_common": t_common,
        "vicon": al["vicon"],
        "zed_transformed": T_z,
        "vicon_full": full_vicon_t,
        "zed_full_transformed": T_full_zed,
        "s_diag": float(s_diag),
        "table": table,
        "global_err": global_err,
        "static_window": (float(s_t), float(s_t+2)),
    }


# ============================================================
# Скелетная картинка
# ============================================================

def find_step_frame(result):
    """Кадр шага = max |LHEE_z - RHEE_z| у Vicon (исключая статику)."""
    t = result["t_common"]
    sw = result["static_window"]
    if "LHEE" in result["vicon_full"] and "RHEE" in result["vicon_full"]:
        d = np.abs(result["vicon_full"]["LHEE"][:,2] - result["vicon_full"]["RHEE"][:,2])
        # исключаем static + edges
        mask = (t > sw[1]+2) & (np.arange(len(t)) > 30) & (np.arange(len(t)) < len(t)-30)
        d = np.where(mask, d, -1)
        idx = int(np.argmax(d))
        return idx
    return int(len(t)//2)


def find_zed_frame_matching_vicon(result, vicon_frame_idx, win_s=1.0):
    """Ищем ZED-кадр в окне ±win_s от Vicon-кадра, где разнос пяток ZED
    наиболее похож на разнос пяток Vicon. Это снимает локальную рассинхронизацию.
    Возвращает (zed_frame_idx, info)."""
    t = result["t_common"]
    fv = result["vicon_full"]
    fz = result["zed_full_transformed"]
    if "LHEE" not in fv or "RHEE" not in fv: return vicon_frame_idx, {}
    if "left_heel" not in fz or "right_heel" not in fz: return vicon_frame_idx, {}
    # Целевой разнос (Vicon)
    target = fv["LHEE"][vicon_frame_idx, 2] - fv["RHEE"][vicon_frame_idx, 2]
    if np.isnan(target): return vicon_frame_idx, {}
    # Окно поиска
    fs = 1.0/np.median(np.diff(t))
    half = int(win_s * fs)
    lo = max(0, vicon_frame_idx - half); hi = min(len(t), vicon_frame_idx + half + 1)
    best_idx = vicon_frame_idx
    best_score = float('inf')
    for i in range(lo, hi):
        d_z = fz["left_heel"][i, 2] - fz["right_heel"][i, 2]
        if np.isnan(d_z): continue
        # хотим тот же знак (та же нога впереди) и близкую амплитуду
        if np.sign(target) * np.sign(d_z) < 0: continue
        score = abs(abs(d_z) - abs(target))
        if score < best_score:
            best_score = score; best_idx = i
    shift_ms = (t[best_idx] - t[vicon_frame_idx]) * 1000
    return best_idx, {"shift_ms": float(shift_ms),
                       "target_mm": float(target*1000),
                       "zed_mm": float((fz["left_heel"][best_idx,2]-fz["right_heel"][best_idx,2])*1000)}


def draw_skeletons(result, frame_idx, title, out_path):
    """Четыре субплота: Vicon-сырой | Vicon-jointcenters | ZED | наложение пар.
    Для ZED подбирается ОТДЕЛЬНЫЙ кадр через find_zed_frame_matching_vicon (локальная
    подгонка по разносу пяток, ±1с), чтобы поза совпала с Vicon-кадром."""
    zed_frame_idx, zed_info = find_zed_frame_matching_vicon(result, frame_idx, win_s=1.0)
    if zed_info:
        print(f"    ZED-кадр подогнан: сдвиг {zed_info['shift_ms']:+.0f}мс, "
              f"разнос пяток Vicon={zed_info['target_mm']:+.0f}мм / ZED={zed_info['zed_mm']:+.0f}мм")
    fig = plt.figure(figsize=(28, 9))
    bones_lower = [
        ("LHIP","RHIP"),("LHIP","LKNE"),("LKNE","LANK"),
        ("RHIP","RKNE"),("RKNE","RANK"),
        ("PELVIS","LHIP"),("PELVIS","RHIP"),
        ("LANK","LHEE"),("LHEE","LTOE"),
        ("RANK","RHEE"),("RHEE","RTOE"),
    ]

    # Какие маркеры подписываем (только ключевые, чтобы не было каши)
    VICON_KEY_LABELS = {"LFHD","RFHD","C7","CLAV","LSHO","RSHO",
                        "LASI","RASI","LKNE","RKNE","LANK","RANK",
                        "LHEE","RHEE","LTOE","RTOE","LELB","RELB","LWRA","RWRA"}
    ZED_KEY_LABELS = {"nose","neck","pelvis","left_shoulder","right_shoulder",
                      "left_hip","right_hip","left_knee","right_knee",
                      "left_ankle","right_ankle","left_heel","right_heel",
                      "left_big_toe","right_big_toe","left_elbow","right_elbow",
                      "left_wrist","right_wrist"}

    def _setup(ax, xs, ys, zs):
        if not xs: return
        cx, cy = np.mean(xs), np.mean(ys)
        rng = max(max(xs)-min(xs), max(ys)-min(ys))/2 + 0.4
        ax.set_xlim(cx-rng, cx+rng)
        ax.set_ylim(cy-rng, cy+rng)
        ax.set_zlim(0, 2.0)
        xx, yy = np.meshgrid(np.linspace(cx-rng, cx+rng, 2),
                             np.linspace(cy-rng, cy+rng, 2))
        ax.plot_surface(xx, yy, np.zeros_like(xx), alpha=0.10, color="#94a3b8")
        # 3/4-ракурс: видно и сбоку, и спереди — естественная 3D-поза
        ax.view_init(elev=15, azim=-45)
        ax.set_xlabel("X, м", fontsize=8)
        ax.set_ylabel("Y, м", fontsize=8)
        ax.set_zlabel("Z (вертикаль), м", fontsize=8)

    # === 1. Vicon — все сырые маркеры на коже
    ax1 = fig.add_subplot(1, 4, 1, projection="3d")
    pts_v = result["vicon_full"]
    xs, ys, zs = [], [], []
    for nm, arr in pts_v.items():
        v = arr[frame_idx]
        if np.isnan(v).any(): continue
        ax1.scatter([v[0]],[v[1]],[v[2]], color=SYS_COLORS["vicon"], s=30,
                    edgecolors="white", linewidth=0.5)
        if nm in VICON_KEY_LABELS:
            ax1.text(v[0]+0.02, v[1]+0.02, v[2]+0.02, nm, fontsize=6, color="#14532d")
        xs.append(v[0]); ys.append(v[1]); zs.append(v[2])
    for a, b in VICON_BONES:
        if a in pts_v and b in pts_v:
            pa = pts_v[a][frame_idx]; pb = pts_v[b][frame_idx]
            if np.isnan(pa).any() or np.isnan(pb).any(): continue
            ax1.plot([pa[0],pb[0]],[pa[1],pb[1]],[pa[2],pb[2]],
                     color=SYS_COLORS["vicon"], lw=2.2)
    _setup(ax1, xs, ys, zs)
    ax1.set_title(f"Vicon: все маркеры на коже\n({len(pts_v)} маркеров)", fontsize=11)

    # === 2. Vicon → центры суставов (Joint Centers)
    # Сопоставимо с моделью ZED: одна точка на сустав
    ax_jc = fig.add_subplot(1, 4, 2, projection="3d")
    jc_pts = {}  # подбираем из доступных данных Vicon
    # PELVIS, LHIP, RHIP, LKNE, RKNE, LANK, RANK уже в result["vicon"]
    for j in ["PELVIS", "LHIP", "RHIP", "LKNE", "RKNE", "LANK", "RANK", "LSHO", "RSHO"]:
        if j in result["vicon"]:
            jc_pts[j] = result["vicon"][j][frame_idx]
    # Голову и шею аппроксимируем из сырых маркеров
    fv = result["vicon_full"]
    def _avg(*names, frame=frame_idx):
        arrs = []
        for nm in names:
            if nm in fv:
                p = fv[nm][frame]
                if not np.isnan(p).any(): arrs.append(p)
        return np.mean(arrs, axis=0) if arrs else None
    head_c = _avg("LFHD", "RFHD", "LBHD", "RBHD")
    if head_c is not None: jc_pts["HEAD"] = head_c
    neck_c = _avg("C7", "CLAV")
    if neck_c is not None: jc_pts["NECK"] = neck_c
    # Локти, запястья — из основной модели (если есть LEJC/REJC/LWJC/RWJC), иначе из сырых
    elb_l = _avg("LELB")
    if elb_l is not None: jc_pts["LELB"] = elb_l
    elb_r = _avg("RELB")
    if elb_r is not None: jc_pts["RELB"] = elb_r
    wri_l = _avg("LWRA", "LWRB")
    if wri_l is not None: jc_pts["LWRA"] = wri_l
    wri_r = _avg("RWRA", "RWRB")
    if wri_r is not None: jc_pts["RWRA"] = wri_r
    # Голеностоп: центр между ANK и MED
    lank_c = _avg("LANK", "LMED")
    if lank_c is not None and "LANK" in jc_pts:
        # переопределяем LANK как центр между латеральной и медиальной лодыжкой
        jc_pts["LANK"] = lank_c
    rank_c = _avg("RANK", "RMED")
    if rank_c is not None and "RANK" in jc_pts:
        jc_pts["RANK"] = rank_c
    # Пятки и носки — берём как есть (это краевые точки стопы)
    for foot in ("LHEE","RHEE","LTOE","RTOE"):
        if foot in fv:
            v = fv[foot][frame_idx]
            if not np.isnan(v).any(): jc_pts[foot] = v

    # Связи для упрощённого скелета (как BODY_38)
    JC_BONES = [
        ("HEAD","NECK"), ("NECK","LSHO"), ("NECK","RSHO"),
        ("LSHO","LELB"), ("LELB","LWRA"),
        ("RSHO","RELB"), ("RELB","RWRA"),
        ("NECK","PELVIS"),
        ("PELVIS","LHIP"), ("PELVIS","RHIP"),
        ("LHIP","LKNE"), ("LKNE","LANK"),
        ("RHIP","RKNE"), ("RKNE","RANK"),
        ("LANK","LHEE"), ("LHEE","LTOE"), ("LANK","LTOE"),
        ("RANK","RHEE"), ("RHEE","RTOE"), ("RANK","RTOE"),
    ]
    xs, ys, zs = [], [], []
    for nm, v in jc_pts.items():
        ax_jc.scatter([v[0]],[v[1]],[v[2]], color=SYS_COLORS["vicon"], s=60,
                      edgecolors="white", linewidth=0.8)
        ax_jc.text(v[0]+0.02, v[1]+0.02, v[2]+0.02, nm, fontsize=7, color="#14532d")
        xs.append(v[0]); ys.append(v[1]); zs.append(v[2])
    for a, b in JC_BONES:
        if a in jc_pts and b in jc_pts:
            pa = jc_pts[a]; pb = jc_pts[b]
            ax_jc.plot([pa[0],pb[0]],[pa[1],pb[1]],[pa[2],pb[2]],
                       color=SYS_COLORS["vicon"], lw=2.8)
    _setup(ax_jc, xs, ys, zs)
    ax_jc.set_title(f"Vicon → центры суставов\n(после Plug-in-Gait, {len(jc_pts)} точек,\nсопоставимо с ZED)", fontsize=11)

    # === 3. ZED — берём отдельный кадр для совпадения позы с Vicon
    ax2 = fig.add_subplot(1, 4, 3, projection="3d")
    pts_z = result["zed_full_transformed"]
    xs, ys, zs = [], [], []
    for nm, arr in pts_z.items():
        v = arr[zed_frame_idx]
        if np.isnan(v).any(): continue
        ax2.scatter([v[0]],[v[1]],[v[2]], color=SYS_COLORS["zed"], s=30,
                    edgecolors="white", linewidth=0.5)
        if nm in ZED_KEY_LABELS:
            ax2.text(v[0]+0.02, v[1]+0.02, v[2]+0.02, nm, fontsize=6, color="#0c4a6e")
        xs.append(v[0]); ys.append(v[1]); zs.append(v[2])
    for a, b in ZED_BONES:
        if a in pts_z and b in pts_z:
            pa = pts_z[a][zed_frame_idx]; pb = pts_z[b][zed_frame_idx]
            if np.isnan(pa).any() or np.isnan(pb).any(): continue
            ax2.plot([pa[0],pb[0]],[pa[1],pb[1]],[pa[2],pb[2]],
                     color=SYS_COLORS["zed"], lw=2.2)
    _setup(ax2, xs, ys, zs)
    zed_dt = result["t_common"][zed_frame_idx] - result["t_common"][frame_idx]
    ax2.set_title(f"ZED 2i: BODY_38 ({len(pts_z)} точек)\n"
                  f"локальная подгонка кадра: {zed_dt*1000:+.0f}мс", fontsize=11)

    # === 4. Наложение 7 пар + стопа + ошибки
    ax3 = fig.add_subplot(1, 4, 4, projection="3d")
    vicon_lower = {}
    for j in JOINTS_FOR_POSITION:
        if j in result["vicon"]:
            vicon_lower[j] = result["vicon"][j][frame_idx]
    for foot in ("LHEE","RHEE","LTOE","RTOE"):
        if foot in result["vicon_full"]:
            vicon_lower[foot] = result["vicon_full"][foot][frame_idx]
    zed_lower = {}
    for j in JOINTS_FOR_POSITION:
        if j in result["zed_transformed"]:
            zed_lower[j] = result["zed_transformed"][j][zed_frame_idx]
    z_map = {"left_heel":"LHEE","right_heel":"RHEE",
             "left_big_toe":"LTOE","right_big_toe":"RTOE"}
    for zn, uni in z_map.items():
        if zn in result["zed_full_transformed"]:
            zed_lower[uni] = result["zed_full_transformed"][zn][zed_frame_idx]

    xs, ys, zs = [], [], []
    for sysname, pts, color, ls in (("vicon", vicon_lower, SYS_COLORS["vicon"], "-"),
                                      ("zed", zed_lower, SYS_COLORS["zed"], "--")):
        for j, v in pts.items():
            if np.isnan(v).any(): continue
            ax3.scatter([v[0]],[v[1]],[v[2]], color=color, s=70,
                        edgecolors="white", linewidth=0.8)
            xs.append(v[0]); ys.append(v[1]); zs.append(v[2])
        for a, b in bones_lower:
            if a in pts and b in pts:
                pa = pts[a]; pb = pts[b]
                if np.isnan(pa).any() or np.isnan(pb).any(): continue
                ax3.plot([pa[0],pb[0]],[pa[1],pb[1]],[pa[2],pb[2]],
                         color=color, lw=2.0 if sysname=="vicon" else 1.6, linestyle=ls)
    # подписи ошибок
    for j in JOINTS_FOR_POSITION:
        if j not in vicon_lower or j not in zed_lower: continue
        pv = vicon_lower[j]; pz = zed_lower[j]
        if np.isnan(pv).any() or np.isnan(pz).any(): continue
        err_mm = float(np.linalg.norm(pv-pz)*1000)
        ax3.plot([pv[0],pz[0]],[pv[1],pz[1]],[pv[2],pz[2]], color="#94a3b8", lw=0.9)
        mid = 0.5*(pv+pz)
        ax3.text(mid[0], mid[1], mid[2]+0.02,
                 f"{JOINT_RU.get(j, j)}\n{err_mm:.0f} мм",
                 fontsize=8, color="#1e293b",
                 bbox=dict(boxstyle="round,pad=0.18", fc="#fef3c7", ec="#d97706", lw=0.5))
    _setup(ax3, xs, ys, zs)
    ax3.set_title("Сопоставление пар (Vicon — ZED)", fontsize=11)

    plt.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout(rect=(0,0,1,0.96))
    plt.savefig(out_path, dpi=140, bbox_inches="tight"); plt.close(fig)


# ============================================================
# Главный цикл
# ============================================================

def run():
    config = pd.read_csv(os.path.join(CUR, "config.csv"))
    summary_rows = []
    table_rows = []

    for _, row in config.iterrows():
        pair_id = row["id"]
        print(f"\n{'='*70}\n=== {pair_id}: {row['subject_name']}\n{'='*70}")
        try:
            t_v, v_pts, _ = load_vicon_main(os.path.join(DATA, row["vicon_main_path"]))
            R, ex = load_vicon_ampl_extras(os.path.join(DATA, row["vicon_ampl_path"]), len(t_v))
            for k, vv in ex.items(): v_pts[k] = vv
            if "_PELVIS_RAW" in v_pts: v_pts["PELVIS"] = v_pts["_PELVIS_RAW"]
            heels = load_vicon_heel_markers(os.path.join(DATA, row["vicon_ampl_path"]), len(t_v))
            for k, vv in heels.items(): v_pts[k] = vv
            full_vicon = load_vicon_full_skeleton(os.path.join(DATA, row["vicon_ampl_path"]), len(t_v))

            t_z, z_pts = load_zed_points(os.path.join(DATA, row["zed_path"]))
            t_zfull, full_zed_raw = load_zed_full_skeleton(os.path.join(DATA, row["zed_path"]))
            # Готовим (t_arr, arr) для функции apply_sync_and_metrics
            full_zed_raw_pairs = {nm: (t_zfull, arr) for nm, arr in full_zed_raw.items()}

            # ===== ВАРИАНТЫ СИНХРОНИЗАЦИИ =====
            methods = []
            sh1, info1 = sync_jump(t_v, v_pts["PELVIS"], t_z, z_pts["PELVIS"])
            methods.append(("A_jump", sh1, info1))

            sh2, info2 = sync_xcorr(t_v, v_pts["PELVIS"], t_z, z_pts["PELVIS"])
            methods.append(("B_xcorr", sh2, info2))

            sh3, info3 = sync_procrustes_optimized(t_v, v_pts, t_z, z_pts, sh1)
            methods.append(("C_jump+procrustes", sh3, info3))

            # ===== Для каждого метода — оцениваем и рисуем =====
            for name, shift_s, info in methods:
                print(f"\n  [{name}] shift = {shift_s:+.3f} c  info={info}")
                result = apply_sync_and_metrics(
                    t_v, v_pts, full_vicon, t_z, z_pts, full_zed_raw_pairs, shift_s)
                if result is None:
                    print(f"    -- результат не получен")
                    continue
                ge = result["global_err"]
                print(f"    s_diag={result['s_diag']:.3f}  RMSE_global={ge.get('rmse_mm',0):.0f}мм  "
                      f"median={ge.get('median_mm',0):.0f}  p95={ge.get('p95_mm',0):.0f}")
                # Таблица по суставам
                for j, m in result["table"].items():
                    table_rows.append({"pair": pair_id, "method": name, "joint": j,
                                       "rmse_mm": f"{m['rmse_mm']:.1f}",
                                       "mae_mm": f"{m['mae_mm']:.1f}",
                                       "median_mm": f"{m['median_mm']:.1f}",
                                       "p95_mm": f"{m['p95_mm']:.1f}",
                                       "n": m['n']})
                summary_rows.append({"pair": pair_id, "method": name,
                                     "shift_s": f"{shift_s:+.3f}",
                                     "s_diag": f"{result['s_diag']:.4f}",
                                     "rmse_global_mm": f"{ge.get('rmse_mm', 0):.1f}",
                                     "median_global_mm": f"{ge.get('median_mm', 0):.1f}",
                                     "p95_global_mm": f"{ge.get('p95_mm', 0):.1f}"})

                # Кадр шага и картинка
                fidx = find_step_frame(result)
                heel_diff = abs(result["vicon_full"]["LHEE"][fidx,2] -
                                result["vicon_full"]["RHEE"][fidx,2])*1000 \
                    if "LHEE" in result["vicon_full"] else 0
                title = (f"{pair_id} | метод: {name} | shift={shift_s:+.3f}c | "
                         f"RMSE_global={ge.get('rmse_mm',0):.0f}мм | "
                         f"кадр t={result['t_common'][fidx]:.1f}c (разнос пяток {heel_diff:.0f}мм)")
                out_png = os.path.join(OUT, f"{pair_id}_{name}.png")
                draw_skeletons(result, fidx, title, out_png)
                print(f"    → {out_png}")

        except Exception as e:
            print(f"  Ошибка: {e}")
            import traceback; traceback.print_exc()

    # CSV таблицы
    if summary_rows:
        with open(os.path.join(OUT, "summary.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader(); w.writerows(summary_rows)
    if table_rows:
        with open(os.path.join(OUT, "per_joint.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
            w.writeheader(); w.writerows(table_rows)
    print(f"\n=== Готово. Результаты в {OUT}")
    print(f"  summary.csv (по записям × методам)")
    print(f"  per_joint.csv (по суставам)")
    print(f"  rec_*_*.png  (скелеты)")


if __name__ == "__main__":
    run()
