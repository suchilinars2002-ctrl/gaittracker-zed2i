"""
Sliding-window Procrustes для снижения ошибки на длинных записях.

Идея: глобальный Procrustes на статике в начале — компромисс. Если ZED-SLAM
дрейфит со временем или body_fitting масштаб гуляет — глобальная трансформация
к концу записи уже не оптимальна. Скользящее окно решает это.

Алгоритмы:
  A) RIGID GLOBAL — наш текущий: один rigid Procrustes на статике 2с в начале.
  B) SIMILARITY GLOBAL — то же, но с масштабом (компенсирует s_diag = 0.92).
  C) RIGID SLIDING — каждые 15с своя rigid-трансформация (R, t), подбирается
     на локальном окне 2с в начале сегмента.
  D) SIMILARITY SLIDING — то же, но с масштабом.

Метрика: средняя позиционная ошибка на eval (исключая статические окна).
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, "/Users/suchilin_ars/ДИПЛОМ_МАГИСТРАТУРЫ/caliscope_vicon_comparison")
sys.path.insert(0, "/Users/suchilin_ars/ДИПЛОМ_МАГИСТРАТУРЫ/caliscope_vicon_comparison/scripts")
import VvsC
from compare_three_systems import (load_vicon_main, load_vicon_ampl_extras,
    _find_jump_time_robust, JOINTS)
from compare_zed_caliscope import load_zed_points

DATA = "/Users/suchilin_ars/ДИПЛОМ_МАГИСТРАТУРЫ/070426_cameras_comparison"

def _interp3(t_src, vals, t_tgt):
    return np.column_stack([np.interp(t_tgt, t_src, vals[:,i]) for i in range(3)])

def _apply_similarity(P, s, R, t):
    return s * (P @ R.T) + t

def evaluate(t_v, v_pts, t_z, z_pts, shift, mode, window_s=15.0, static_in_window_s=2.0,
             joints_for_eval=None):
    """Вернёт avg.err в мм и per-joint metrics."""
    if joints_for_eval is None:
        joints_for_eval = ["LHIP","RHIP","LKNE","RKNE","LANK","RANK","PELVIS"]
    t_z_al = t_z + shift
    s_t = max(t_v[0], t_z_al[0]); e_t = min(t_v[-1], t_z_al[-1])
    if e_t - s_t < 10: return None
    tc = np.arange(s_t, e_t, 1/20.0)
    v_int = {j: _interp3(t_v, v_pts[j], tc) for j in JOINTS if j in v_pts}
    z_int = {j: _interp3(t_z_al, z_pts[j], tc) for j in JOINTS if j in z_pts}
    ju = [j for j in joints_for_eval if j in v_int and j in z_int]
    if not ju: return None

    # Глобальная статика: первые 2с overlap
    static_global = (tc >= s_t) & (tc <= s_t + 2.0)

    z_transformed = {j: np.full_like(v_int[j], np.nan) for j in ju}
    eval_mask = np.zeros(len(tc), dtype=bool)
    s_used = []  # масштабные коэффициенты

    if mode in ("A_rigid_global", "B_sim_global"):
        # Один Procrustes на static_global
        A = np.concatenate([z_int[j][static_global] for j in ju])
        B = np.concatenate([v_int[j][static_global] for j in ju])
        m = ~(np.isnan(A).any(axis=1) | np.isnan(B).any(axis=1))
        A=A[m]; B=B[m]
        if len(A) < 5: return None
        if mode == "A_rigid_global":
            R_, t_ = VvsC.compute_rigid_transform(A, B); s_ = 1.0
        else:
            s_, R_, t_ = VvsC.compute_similarity_transform(A, B)
        s_used.append(s_)
        for j in ju:
            z_transformed[j] = _apply_similarity(z_int[j], s_, R_, t_)
        # eval: всё кроме static
        eval_mask = ~static_global

    elif mode in ("C_rigid_sliding", "D_sim_sliding"):
        # Скользящие окна по window_s
        for win_start in np.arange(s_t, e_t, window_s):
            win_end = min(win_start + window_s, e_t)
            static_local = (tc >= win_start) & (tc <= win_start + static_in_window_s)
            eval_local = (tc >= win_start + static_in_window_s + 0.5) & (tc <= win_end)
            if static_local.sum() < 10: continue
            A = np.concatenate([z_int[j][static_local] for j in ju])
            B = np.concatenate([v_int[j][static_local] for j in ju])
            m = ~(np.isnan(A).any(axis=1) | np.isnan(B).any(axis=1))
            A=A[m]; B=B[m]
            if len(A) < 5: continue
            if mode == "C_rigid_sliding":
                R_, t_ = VvsC.compute_rigid_transform(A, B); s_ = 1.0
            else:
                s_, R_, t_ = VvsC.compute_similarity_transform(A, B)
            s_used.append(s_)
            for j in ju:
                z_transformed[j][eval_local] = _apply_similarity(z_int[j][eval_local], s_, R_, t_)
            eval_mask |= eval_local
    else:
        raise ValueError(f"Неизвестный режим: {mode}")

    # Метрики
    per_joint = {}
    all_dists = []
    for j in ju:
        d = v_int[j][eval_mask] - z_transformed[j][eval_mask]
        m = ~np.isnan(d).any(axis=1)
        if m.sum() < 5: continue
        dists = np.linalg.norm(d[m], axis=1) * 1000
        all_dists.append(dists)
        per_joint[j] = {"rmse_mm": float(np.sqrt(np.mean(dists**2))),
                         "median_mm": float(np.median(dists)),
                         "p95_mm": float(np.percentile(dists, 95))}
    global_err = {}
    if all_dists:
        cat = np.concatenate(all_dists)
        global_err = {"rmse_mm": float(np.sqrt(np.mean(cat**2))),
                       "median_mm": float(np.median(cat)),
                       "p95_mm": float(np.percentile(cat, 95))}
    return {"per_joint": per_joint, "global": global_err,
             "s_mean": float(np.mean(s_used)) if s_used else 1.0,
             "n_windows": len(s_used)}


def run_one(tag, vmain, vampl, zcsv):
    print("\n" + "="*70)
    print(f"=== {tag}")
    print("="*70)
    t_v, v_pts, _ = load_vicon_main(f"{DATA}/{vmain}")
    R, ex = load_vicon_ampl_extras(f"{DATA}/{vampl}", len(t_v))
    for k, vv in ex.items(): v_pts[k] = vv
    if "_PELVIS_RAW" in v_pts: v_pts["PELVIS"] = v_pts["_PELVIS_RAW"]
    t_z, z_pts = load_zed_points(f"{DATA}/{zcsv}")
    # Используем оптимальный shift (как в pipeline)
    t_jv = _find_jump_time_robust(t_v, v_pts["PELVIS"], 0, 200)
    t_jz = _find_jump_time_robust(t_z, z_pts["PELVIS"], 0, 200)
    shift = t_jv - t_jz
    print(f"Прыжок shift = {shift:+.3f}с")

    # 7 пар + только hip/knee/pelvis
    JOINTS_FULL = ["LHIP","RHIP","LKNE","RKNE","LANK","RANK","PELVIS"]
    JOINTS_NO_ANK = ["LHIP","RHIP","LKNE","RKNE","PELVIS"]

    for joints_label, joints in [("ВСЕ 7 суставов", JOINTS_FULL),
                                   ("без голеностопов (5 суставов)", JOINTS_NO_ANK)]:
        print(f"\n--- {joints_label}: {joints} ---")
        print(f"{'Метод':30s} | {'RMSE_global, мм':>16s} | {'Median':>7s} | {'p95':>6s} | s_diag | окон")
        for mode in ["A_rigid_global","B_sim_global","C_rigid_sliding","D_sim_sliding"]:
            r = evaluate(t_v, v_pts, t_z, z_pts, shift, mode,
                         window_s=15.0, joints_for_eval=joints)
            if r is None: continue
            ge = r["global"]
            print(f"  {mode:28s} | {ge.get('rmse_mm',0):>14.1f}   | "
                  f"{ge.get('median_mm',0):>6.1f} | {ge.get('p95_mm',0):>5.1f} | "
                  f"{r['s_mean']:>6.3f} | {r['n_windows']:>4d}")
    return


if __name__ == "__main__":
    cases = [
        ("rec_1 N_1/T2_1", "vicon_multi/N_1_T2_1_Ang.xlsx", "vicon_multi/N_1_T2_1_XYZ.xlsx", "zed/recording_1_20260407_112229.csv"),
        ("rec_2 N_1/T2_2", "vicon_multi/N_1_T2_2_Ang.xlsx", "vicon_multi/N_1_T2_2_XYZ.xlsx", "zed/recording_2_20260407_113117.csv"),
        ("rec_4 N_2/T2_2", "vicon_multi/N_2_T2_2_Ang.xlsx", "vicon_multi/N_2_T2_2_XYZ.xlsx", "zed/recording_4_20260407_130408.csv"),
        ("rec_5 N_3/T2_3", "vicon_multi/N_3_T2_3_Ang.xlsx", "vicon_multi/N_3_T2_3_XYZ.xlsx", "zed/recording_5_20260407_152453.csv"),
    ]
    for case in cases:
        try: run_one(*case)
        except Exception as e:
            print(f"Ошибка {case[0]}: {e}")
            import traceback; traceback.print_exc()
