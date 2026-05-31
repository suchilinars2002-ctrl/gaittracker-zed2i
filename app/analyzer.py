import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, savgol_filter
from scipy.ndimage import maximum_filter1d
from scipy.interpolate import interp1d


class GaitAnalyzer:
    """Анализ кинематики нижних конечностей по данным depth-камеры."""

    JOINTS = ['Pelvis', 'Hip_Left', 'Hip_Right', 'Knee_Left', 'Knee_Right',
              'Ankle_Left', 'Ankle_Right']

    def __init__(self, filepath, cutoff=6.0, order=4):
        self.name = os.path.splitext(os.path.basename(filepath))[0]
        self.raw_df = pd.read_csv(filepath)
        self._normalize_columns()
        self.cutoff = cutoff
        self.order = order
        self.coord_cols = [c for c in self.raw_df.columns
                           if c.endswith(('_X_mm', '_Y_mm', '_Z_mm'))]
        self._preprocess()

    def _normalize_columns(self):
        """Маппинг колонок: Orbbec SDK, ZED SDK, custom форматы."""
        df = self.raw_df
        rename = {}

        if 'wall_timestamp' in df.columns and 'timestamp' not in df.columns:
            rename['wall_timestamp'] = 'timestamp'

        # joint_map: все варианты написания → единый стандарт
        jm = {
            'pelvis': 'Pelvis',
            # Orbbec: side after joint
            'hip_left': 'Hip_Left', 'hip_right': 'Hip_Right',
            'knee_left': 'Knee_Left', 'knee_right': 'Knee_Right',
            'ankle_left': 'Ankle_Left', 'ankle_right': 'Ankle_Right',
            # ZED: side before joint
            'left_hip': 'Hip_Left', 'right_hip': 'Hip_Right',
            'left_knee': 'Knee_Left', 'right_knee': 'Knee_Right',
            'left_ankle': 'Ankle_Left', 'right_ankle': 'Ankle_Right',
            'left_heel': 'Heel_Left', 'right_heel': 'Heel_Right',
            'left_big_toe': 'BigToe_Left', 'right_big_toe': 'BigToe_Right',
        }

        for col in df.columns:
            for sfx in ('_x', '_y', '_z'):
                if col.endswith(sfx):
                    joint = col[:-len(sfx)]
                    if joint in jm:
                        rename[col] = f'{jm[joint]}_{sfx[-1].upper()}_mm'

        if rename:
            self.raw_df = df.rename(columns=rename)

    def _preprocess(self):
        df = self.raw_df.copy()

        # фильтр по основному body_id
        if 'body_id' in df.columns:
            main_id = df['body_id'].mode().iloc[0]
            df = df[df['body_id'] == main_id].reset_index(drop=True)

        # авто-детекция оси Y: если ankle_Y < pelvis_Y → Y вверх → инвертировать
        py = 'Pelvis_Y_mm'
        ay = 'Ankle_Left_Y_mm'
        if py in df.columns and ay in df.columns:
            if df[ay].mean() < df[py].mean():
                for c in [c for c in df.columns if c.endswith('_Y_mm')]:
                    df[c] = -df[c]

        ts = pd.to_datetime(df['timestamp'])
        t = (ts - ts.iloc[0]).dt.total_seconds().values.astype(float)

        # квантованные таймстемпы (секундная точность) → равномерное распределение
        if len(np.unique(np.round(t, 6))) < len(t) * 0.8:
            total = max(t[-1], len(t) / 30.0)
            t = np.linspace(0, total, len(t))
        else:
            for i in range(1, len(t)):
                if t[i] <= t[i - 1]:
                    t[i] = t[i - 1] + 1e-4

        self.t_raw = t
        raw = df[self.coord_cols].values.astype(float)

        # интерполяция пропусков (NaN)
        for i in range(raw.shape[1]):
            nans = np.isnan(raw[:, i])
            if nans.any() and not nans.all():
                raw[nans, i] = np.interp(
                    np.flatnonzero(nans), np.flatnonzero(~nans), raw[~nans, i])

        # медианный шаг → частота дискретизации
        dts = np.diff(t)
        self.median_dt = np.median(dts[dts > 1e-6])
        self.fs = 1.0 / self.median_dt

        # ресемплинг на равномерную сетку
        self.t = np.arange(t[0], t[-1], self.median_dt)
        interp_data = np.zeros((len(self.t), len(self.coord_cols)))
        for i in range(len(self.coord_cols)):
            f = interp1d(t, raw[:, i], kind='linear', fill_value='extrapolate')
            interp_data[:, i] = f(self.t)

        self.coords_unfilt = interp_data.copy()

        # фильтр Баттерворта НЧ
        nyq = self.fs / 2.0
        if self.cutoff < nyq and len(self.t) > 15:
            b, a = butter(self.order, self.cutoff / nyq, btype='low')
            for i in range(interp_data.shape[1]):
                interp_data[:, i] = filtfilt(b, a, interp_data[:, i])

        self.coords = interp_data
        self.duration = self.t[-1] - self.t[0]
        self.n_frames = len(self.t)

    def _jt(self, name):
        """(N, 3) координаты [X, Y, Z] мм после фильтрации."""
        idx = [self.coord_cols.index(f'{name}_{a}_mm') for a in ['X', 'Y', 'Z']]
        return self.coords[:, idx]

    def _jt_raw(self, name):
        """(N, 3) координаты до фильтрации."""
        idx = [self.coord_cols.index(f'{name}_{a}_mm') for a in ['X', 'Y', 'Z']]
        return self.coords_unfilt[:, idx]

    # ---- Углы колена ----

    def knee_angles_3d(self):
        """3D-угол в коленном суставе через скалярное произведение.
        Полное разгибание ~ 180°, сгибание уменьшает угол."""
        out = {}
        for side in ['Left', 'Right']:
            v1 = self._jt(f'Hip_{side}') - self._jt(f'Knee_{side}')
            v2 = self._jt(f'Ankle_{side}') - self._jt(f'Knee_{side}')
            cos = np.sum(v1 * v2, axis=1) / (
                np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
            out[side] = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        return out

    def knee_angles_sagittal(self):
        """2D-угол колена в сагиттальной плоскости (Z-Y)."""
        out = {}
        for side in ['Left', 'Right']:
            v1 = (self._jt(f'Hip_{side}') - self._jt(f'Knee_{side}'))[:, [2, 1]]
            v2 = (self._jt(f'Ankle_{side}') - self._jt(f'Knee_{side}'))[:, [2, 1]]
            cos = np.sum(v1 * v2, axis=1) / (
                np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
            out[side] = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        return out

    # ---- Голеностоп ----

    def ankle_data(self):
        """Траектории и высота голеностопов. Высота = local_ground - ankle_Y."""
        out = {}
        for side in ['Left', 'Right']:
            c = self._jt(f'Ankle_{side}')
            out[side] = {'X': c[:, 0], 'Y': c[:, 1], 'Z': c[:, 2]}
        # скользящий максимум Y как локальная оценка пола (2-секундное окно)
        win = max(int(2.0 / self.median_dt), 3)
        for side in ['Left', 'Right']:
            ground_local = maximum_filter1d(out[side]['Y'], size=win)
            out[side]['height'] = ground_local - out[side]['Y']
        return out

    # ---- Детекция шагов ----

    def detect_steps(self, min_step_time=0.3, prominence_pct=0.15):
        """Heel-strike аналоги: пики детрендированного Y голеностопа,
        верифицированные минимумами скорости в окне +/-100 мс."""
        out = {}
        min_dist = max(int(min_step_time / self.median_dt), 1)

        for side in ['Left', 'Right']:
            # heel (если есть) точнее ankle для детекции контакта с полом
            heel_col = f'Heel_{side}_X_mm'
            if heel_col in self.coord_cols:
                foot = self._jt(f'Heel_{side}')
            else:
                foot = self._jt(f'Ankle_{side}')
            ankle = self._jt(f'Ankle_{side}')
            y = foot[:, 1]

            # детрендирование Y (убираем Z-зависимый дрейф камерных координат)
            win = int(self.fs * 3) | 1
            win = min(win, len(y) if len(y) % 2 == 1 else len(y) - 1)
            win = max(win, 5)
            y_det = y - savgol_filter(y, window_length=win, polyorder=2)

            # скорость голеностопа (мм/с)
            vel = np.zeros(len(ankle))
            vel[1:] = np.sqrt(np.sum(np.diff(ankle, axis=0)**2, axis=1)) / self.median_dt
            vel[0] = vel[1]

            # пики детрендированного Y (контакт с полом)
            prom = np.ptp(y_det) * prominence_pct
            peaks_y, _ = find_peaks(y_det, distance=min_dist, prominence=max(prom, 1.0))

            # минимумы скорости
            vel_mins, _ = find_peaks(-vel, distance=max(min_dist // 2, 1))

            # верификация: пик Y подтверждён близким минимумом скорости
            window = max(int(0.1 / self.median_dt), 3)
            verified = []
            for p in peaks_y:
                if len(vel_mins) == 0 or np.min(np.abs(vel_mins - p)) <= window:
                    verified.append(p)
            strikes = np.array(verified) if len(verified) >= 2 else peaks_y

            out[side] = {
                'strikes': strikes,
                'times': self.t[strikes] if len(strikes) > 0 else np.array([]),
                'velocity': vel
            }
        return out

    # ---- Пространственно-временные параметры ----

    def spatiotemporal(self):
        """Длина шага (XZ), время цикла, каденс, скорость."""
        steps = self.detect_steps()
        params = {}

        for side in ['Left', 'Right']:
            idx = steps[side]['strikes']
            if len(idx) < 2:
                params[side] = dict(n_steps=len(idx), cycle_times=np.array([]),
                                    step_lengths=np.array([]), cadence=np.nan, speed=np.nan)
                continue

            ankle = self._jt(f'Ankle_{side}')
            ct = np.diff(self.t[idx])
            sl = np.sqrt((ankle[idx[1:], 0] - ankle[idx[:-1], 0])**2 +
                         (ankle[idx[1:], 2] - ankle[idx[:-1], 2])**2)

            params[side] = {
                'n_steps': len(idx),
                'cycle_times': ct,
                'step_lengths': sl,
                'cadence': 60.0 / np.mean(ct) if np.mean(ct) > 0 else np.nan,
                'speed': np.nanmean(sl / ct)
            }

        # суммарный путь таза в горизонтальной плоскости (XZ)
        pelvis = self._jt('Pelvis')
        diffs_xz = np.diff(pelvis[:, [0, 2]], axis=0)
        total_path = np.sum(np.sqrt(np.sum(diffs_xz**2, axis=1)))
        params['pelvis_speed'] = total_path / self.duration if self.duration > 0 else np.nan

        return params

    # ---- Качество трекинга ----

    def quality(self):
        """RMS разницы (до/после фильтрации), аномалии (>3sigma скорости таза), пропуски."""
        diff = self.coords_unfilt - self.coords
        rms_cols = np.sqrt(np.mean(diff**2, axis=0))
        overall_rms = np.mean(rms_cols)

        # аномальные скачки таза
        pelvis_raw = self._jt_raw('Pelvis')
        vel = np.sqrt(np.sum(np.diff(pelvis_raw, axis=0)**2, axis=1))
        thr = np.mean(vel) + 3 * np.std(vel)
        anom_pct = 100.0 * np.sum(vel > thr) / max(len(vel), 1)

        nan_pct = 100.0 * self.raw_df[self.coord_cols].isna().any(axis=1).sum() / len(self.raw_df)

        # RMS по суставам (динамически по доступным)
        rms_joints = {}
        available = set()
        for c in self.coord_cols:
            for sfx in ('_X_mm', '_Y_mm', '_Z_mm'):
                if c.endswith(sfx):
                    available.add(c[:-len(sfx)])
        for jt in available:
            cols = [f'{jt}_{a}_mm' for a in ['X', 'Y', 'Z']]
            if all(c in self.coord_cols for c in cols):
                idxs = [self.coord_cols.index(c) for c in cols]
                rms_joints[jt] = float(np.mean(rms_cols[idxs]))

        return {
            'rms_mm': overall_rms,
            'rms_joints': rms_joints,
            'anomaly_pct': anom_pct,
            'nan_pct': nan_pct,
            'fps': self.fs,
            'duration': self.duration,
            'n_raw': len(self.raw_df),
            'n_resampled': self.n_frames
        }

    # ---- Сводка ----

    def summary(self):
        """Все метрики в одном dict для итоговой таблицы."""
        a3 = self.knee_angles_3d()
        a2 = self.knee_angles_sagittal()
        st = self.spatiotemporal()
        q = self.quality()

        m = {
            'Файл': self.name,
            'Длительность, с': round(q['duration'], 1),
            'FPS': round(q['fps'], 1),
            'Кадров': q['n_resampled']
        }

        for side in ['Left', 'Right']:
            s = 'L' if side == 'Left' else 'R'
            m[f'Колено 3D макс ({s}), °'] = round(float(np.max(a3[side])), 1)
            m[f'Колено 3D мин ({s}), °'] = round(float(np.min(a3[side])), 1)
            m[f'Колено 3D ROM ({s}), °'] = round(float(np.ptp(a3[side])), 1)
            m[f'Колено 2D макс ({s}), °'] = round(float(np.max(a2[side])), 1)
            m[f'Колено 2D мин ({s}), °'] = round(float(np.min(a2[side])), 1)

            p = st[side]
            if p['n_steps'] >= 2:
                ct, sl = p['cycle_times'], p['step_lengths']
                m[f'Шагов ({s})'] = p['n_steps']
                m[f'Цикл ({s}), с'] = f'{np.mean(ct):.2f} ± {np.std(ct):.2f}'
                m[f'Длина шага ({s}), мм'] = f'{np.mean(sl):.0f} ± {np.std(sl):.0f}'
                m[f'Каденс ({s}), шаг/мин'] = round(p['cadence'], 1)
            else:
                m[f'Шагов ({s})'] = p['n_steps']
                m[f'Цикл ({s}), с'] = '—'
                m[f'Длина шага ({s}), мм'] = '—'
                m[f'Каденс ({s}), шаг/мин'] = '—'

        m['Скорость таза, мм/с'] = round(st['pelvis_speed'], 1)
        m['RMS шума, мм'] = round(q['rms_mm'], 2)
        m['Аномалии, %'] = round(q['anomaly_pct'], 1)
        m['Пропуски, %'] = round(q['nan_pct'], 1)

        return m
