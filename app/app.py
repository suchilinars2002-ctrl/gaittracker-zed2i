"""
ZED 2i GaitTracker — Body Tracking + Gait Analysis
====================================================
Два окна: панель управления (CustomTkinter) + видео (cv2.imshow).
BODY_38 (38 суставов), HUMAN_BODY_ACCURATE, ~23 FPS.

Запуск:
    python C:\\Users\\User\\zed_body_tracking\\app.py
"""
import os
import sys
import gc
import csv
import threading
import numpy as np
from datetime import datetime

import cv2
import customtkinter as ctk
from tkinter import filedialog, messagebox

APP_DIR = os.path.dirname(os.path.abspath(__file__))
RECORDINGS_DIR = os.path.join(APP_DIR, "recordings")
REPORTS_DIR = os.path.join(APP_DIR, "reports")
os.makedirs(RECORDINGS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

JOINT_NAMES_38 = [
    "pelvis", "spine_1", "spine_2", "spine_3",
    "neck", "nose", "left_eye", "right_eye",
    "left_ear", "right_ear",
    "left_clavicle", "right_clavicle",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_big_toe", "right_big_toe",
    "left_small_toe", "right_small_toe",
    "left_heel", "right_heel",
    "left_hand_thumb", "right_hand_thumb",
    "left_hand_index", "right_hand_index",
    "left_hand_middle", "right_hand_middle",
    "left_hand_pinky", "right_hand_pinky",
]

BODY_COLORS = [(47, 255, 173), (255, 100, 50), (50, 100, 255),
               (255, 255, 50), (255, 50, 255)]


def _csv_header():
    h = ["wall_timestamp", "device_timestamp_usec", "body_id"]
    for name in JOINT_NAMES_38:
        h.extend([f"{name}_x", f"{name}_y", f"{name}_z", f"{name}_conf"])
    return h


# ════════════════════════════════════════════════════════════════════
#  Body tracking thread (cv2.imshow — full speed, no PIL overhead)
# ════════════════════════════════════════════════════════════════════

def run_tracking(csv_path, on_done=None):
    """Run body tracking in a separate thread. Returns result dict via on_done callback."""
    import pyzed.sl as sl

    zed = sl.Camera()
    init = sl.InitParameters()
    init.camera_resolution = sl.RESOLUTION.HD720
    init.camera_fps = 30
    init.coordinate_units = sl.UNIT.MILLIMETER
    init.depth_mode = sl.DEPTH_MODE.NEURAL
    init.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP

    err = zed.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        if on_done:
            on_done({'error': f'Camera error: {err}', 'csv_path': None, 'csv_rows': 0})
        return

    zed.enable_positional_tracking(sl.PositionalTrackingParameters())

    bp = sl.BodyTrackingParameters()
    bp.enable_tracking = True
    bp.enable_body_fitting = True
    bp.detection_model = sl.BODY_TRACKING_MODEL.HUMAN_BODY_ACCURATE
    bp.body_format = sl.BODY_FORMAT.BODY_38

    err = zed.enable_body_tracking(bp)
    if err != sl.ERROR_CODE.SUCCESS:
        zed.close()
        if on_done:
            on_done({'error': f'Body tracking error: {err}', 'csv_path': None, 'csv_rows': 0})
        return

    body_runtime = sl.BodyTrackingRuntimeParameters()
    body_runtime.detection_confidence_threshold = 40
    image = sl.Mat()
    bodies = sl.Bodies()
    bones = sl.BODY_38_BONES

    ci = zed.get_camera_information()
    cw = ci.camera_configuration.resolution.width
    ch = ci.camera_configuration.resolution.height
    scale = [1.0, 1.0]

    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(_csv_header())
    csv_rows = 0
    recording = True
    frame_count = 0

    # Video recording (same name, .avi)
    video_path = os.path.splitext(csv_path)[0] + '.avi'
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    video_writer = cv2.VideoWriter(video_path, fourcc, 23, (cw, ch))

    cv2.namedWindow('ZED Body Tracking', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('ZED Body Tracking', 1280, 720)

    try:
        while True:
            if zed.grab() == sl.ERROR_CODE.SUCCESS:
                zed.retrieve_image(image, sl.VIEW.LEFT, sl.MEM.CPU)
                zed.retrieve_bodies(bodies, body_runtime)

                frame = np.ascontiguousarray(image.get_data()[:, :, :3])
                h, w = frame.shape[:2]

                for body in bodies.body_list:
                    if body.tracking_state != sl.OBJECT_TRACKING_STATE.OK:
                        continue
                    if len(body.keypoint_2d) == 0:
                        continue
                    color = BODY_COLORS[body.id % len(BODY_COLORS)]
                    for bone in bones:
                        kp_a = body.keypoint_2d[bone[0].value]
                        kp_b = body.keypoint_2d[bone[1].value]
                        pt_a = (int(kp_a[0] * scale[0]), int(kp_a[1] * scale[1]))
                        pt_b = (int(kp_b[0] * scale[0]), int(kp_b[1] * scale[1]))
                        if (0 < pt_a[0] < w and 0 < pt_a[1] < h and
                            0 < pt_b[0] < w and 0 < pt_b[1] < h):
                            cv2.line(frame, pt_a, pt_b, color, 2, cv2.LINE_AA)
                    for kp in body.keypoint_2d:
                        pt = (int(kp[0] * scale[0]), int(kp[1] * scale[1]))
                        if 0 < pt[0] < w and 0 < pt[1] < h:
                            cv2.circle(frame, pt, 4, color, -1)

                # CSV
                if recording:
                    wall_ts = datetime.now().isoformat(timespec="milliseconds")
                    dev_ts = zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_microseconds()
                    for body in bodies.body_list:
                        if body.tracking_state != sl.OBJECT_TRACKING_STATE.OK:
                            continue
                        kp3d = body.keypoint
                        if len(kp3d) == 0:
                            continue
                        try:
                            kp_conf = body.keypoint_confidence
                        except Exception:
                            kp_conf = None
                        row = [wall_ts, dev_ts, body.id]
                        for j in range(38):
                            if j < len(kp3d):
                                x, y, z = float(kp3d[j][0]), float(kp3d[j][1]), float(kp3d[j][2])
                                if np.isnan(x): x = 0.0
                                if np.isnan(y): y = 0.0
                                if np.isnan(z): z = 0.0
                                conf = 0
                                if kp_conf is not None and j < len(kp_conf):
                                    c = kp_conf[j]
                                    conf = 0 if (isinstance(c, float) and np.isnan(c)) else int(c)
                                row.extend([f"{x:.1f}", f"{y:.1f}", f"{z:.1f}", conf])
                            else:
                                row.extend(["0.0", "0.0", "0.0", 0])
                        csv_writer.writerow(row)
                        csv_rows += 1
                        if csv_rows % 50 == 0:
                            csv_file.flush()

                # OSD
                nb = len(bodies.body_list)
                if recording:
                    if (frame_count // 10) % 2 == 0:
                        cv2.circle(frame, (20, 20), 8, (0, 0, 255), -1)
                    cv2.putText(frame, f"REC {csv_rows}", (35, 27),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.putText(frame, f"Bodies: {nb}", (w - 160, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                cv2.imshow('ZED Body Tracking', frame)

                # Write video frame (with skeleton overlay)
                if video_writer is not None:
                    video_writer.write(frame)

                del frame
                frame_count += 1
                if frame_count % 90 == 0:
                    gc.collect()

                key = cv2.waitKey(1) & 0xFF
                if key == 27 or key == ord('q'):
                    break

    except KeyboardInterrupt:
        pass
    finally:
        if csv_file:
            csv_file.flush()
            csv_file.close()
        if video_writer is not None:
            video_writer.release()
        cv2.destroyAllWindows()
        image.free(sl.MEM.CPU)
        zed.disable_body_tracking()
        zed.disable_positional_tracking()
        zed.close()
        gc.collect()

    result = {
        'frames': frame_count,
        'csv_path': csv_path if csv_rows > 0 else None,
        'csv_rows': csv_rows,
        'video_path': video_path,
    }
    if on_done:
        on_done(result)
    return result


def is_camera_available():
    try:
        import pyzed.sl as sl
        devs = sl.Camera().get_device_list()
        return len(devs) > 0
    except Exception:
        return False


# ════════════════════════════════════════════════════════════════════
#  GUI Panel (CustomTkinter)
# ════════════════════════════════════════════════════════════════════

class ZedGaitTracker(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("ZED GaitTracker")
        self.geometry("420x620")
        self.resizable(False, False)
        self._tracking_active = False
        self._build_ui()
        self._check_camera_async()

    def _build_ui(self):
        # Header
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", padx=20, pady=(15, 5))
        ctk.CTkLabel(hdr, text="ZED GaitTracker",
                     font=ctk.CTkFont(size=22, weight="bold")).pack(side="left")

        # Camera status
        cam_f = ctk.CTkFrame(self, fg_color="transparent")
        cam_f.pack(fill="x", padx=20, pady=(5, 10))
        self.cam_dot = ctk.CTkLabel(cam_f, text="\u25cb", width=14, text_color="#e74c3c")
        self.cam_dot.pack(side="left", padx=(0, 6))
        self.cam_label = ctk.CTkLabel(cam_f, text="Проверка...", font=ctk.CTkFont(size=12))
        self.cam_label.pack(side="left")
        ctk.CTkButton(cam_f, text="Обновить", width=80, height=28,
                      command=self._check_camera_async).pack(side="right")

        # Tabs
        self.tabs = ctk.CTkTabview(self, width=380, height=460)
        self.tabs.pack(padx=20, pady=(0, 15), fill="both", expand=True)
        self.tab_rec = self.tabs.add("Запись")
        self.tab_analysis = self.tabs.add("Обработка")
        self._build_rec_tab()
        self._build_analysis_tab()

    def _build_rec_tab(self):
        tab = self.tab_rec

        ctk.CTkLabel(tab, text="Пациент:", font=ctk.CTkFont(size=13)).pack(
            anchor="w", padx=10, pady=(10, 2))
        self.patient_entry = ctk.CTkEntry(tab, placeholder_text="Иванов_ИИ", width=340)
        self.patient_entry.pack(padx=10)

        self.btn_start = ctk.CTkButton(
            tab, text="Запустить трекинг",
            fg_color="#2d8cf0", hover_color="#1a6fc4",
            height=40, font=ctk.CTkFont(size=14, weight="bold"),
            command=self._on_start)
        self.btn_start.pack(fill="x", padx=10, pady=(20, 5))

        self.btn_stop = ctk.CTkButton(
            tab, text="Остановить трекинг",
            fg_color="#e74c3c", hover_color="#c0392b",
            height=36, state="disabled", command=self._on_stop)
        self.btn_stop.pack(fill="x", padx=10, pady=(0, 5))

        self.rec_status = ctk.CTkLabel(tab, text="", font=ctk.CTkFont(size=12),
                                        text_color="#888")
        self.rec_status.pack(anchor="w", padx=10, pady=(10, 2))
        self.rec_file = ctk.CTkLabel(tab, text="", font=ctk.CTkFont(size=11),
                                      text_color="#666", wraplength=340)
        self.rec_file.pack(anchor="w", padx=10)

        info = ("Как использовать:\n"
                "1. Нажмите «Запустить трекинг» — откроется окно видео\n"
                "2. Нажмите R в окне видео для начала/остановки записи\n"
                "3. Нажмите Q или ESC для закрытия окна видео\n"
                "4. CSV сохраняется в папку recordings/")
        ctk.CTkLabel(tab, text=info, font=ctk.CTkFont(size=11),
                     text_color="#777", justify="left").pack(
            anchor="w", padx=10, pady=(15, 0))

    def _build_analysis_tab(self):
        tab = self.tab_analysis

        ctk.CTkLabel(tab, text="Выберите CSV для анализа:",
                     font=ctk.CTkFont(size=13)).pack(anchor="w", padx=10, pady=(15, 5))

        ff = ctk.CTkFrame(tab, fg_color="transparent")
        ff.pack(fill="x", padx=10)
        self.csv_var = ctk.StringVar(value="")
        ctk.CTkLabel(ff, textvariable=self.csv_var, font=ctk.CTkFont(size=11),
                     text_color="#aaa", wraplength=250).pack(side="left", fill="x", expand=True)
        ctk.CTkButton(ff, text="Обзор", width=80, height=30,
                      command=self._browse).pack(side="right")

        self.btn_analyze = ctk.CTkButton(
            tab, text="Запустить анализ",
            fg_color="#27ae60", hover_color="#1e8449",
            height=40, font=ctk.CTkFont(size=14, weight="bold"),
            state="disabled", command=self._on_analyze)
        self.btn_analyze.pack(padx=10, pady=(20, 5), fill="x")

        self.progress = ctk.CTkProgressBar(tab, width=340)
        self.progress.pack(padx=10, pady=(5, 5))
        self.progress.set(0)

        self.analysis_label = ctk.CTkLabel(tab, text="", font=ctk.CTkFont(size=12),
                                            text_color="#888")
        self.analysis_label.pack(anchor="w", padx=10)

        self.btn_report = ctk.CTkButton(tab, text="Открыть HTML-отчёт", height=36,
                                         state="disabled", command=self._open_report)
        self.btn_report.pack(padx=10, pady=(15, 5), fill="x")
        self._last_report = None

    # ── Camera ──────────────────────────────────────────────────────

    def _check_camera_async(self):
        def _check():
            ok = is_camera_available()
            self.after(0, lambda: self._set_cam(ok))
        threading.Thread(target=_check, daemon=True).start()

    def _set_cam(self, ok):
        if ok:
            self.cam_dot.configure(text="\u25cf", text_color="#2ecc71")
            self.cam_label.configure(text="ZED 2i подключена", text_color="#2ecc71")
            self.btn_start.configure(state="normal")
        else:
            self.cam_dot.configure(text="\u25cb", text_color="#e74c3c")
            self.cam_label.configure(text="Камера не найдена", text_color="#e74c3c")
            self.btn_start.configure(state="disabled")

    # ── Tracking ────────────────────────────────────────────────────

    def _on_start(self):
        if self._tracking_active:
            return
        patient = self.patient_entry.get().strip() or "patient"
        safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in patient)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(RECORDINGS_DIR, f"{safe}_{ts}.csv")

        self._tracking_active = True
        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.rec_status.configure(text="Трекинг активен. R — запись, Q/ESC — выход.",
                                   text_color="#2ecc71")

        def _done(result):
            self.after(0, lambda: self._tracking_done(result))

        self._thread = threading.Thread(
            target=run_tracking, args=(csv_path,), kwargs={'on_done': _done}, daemon=True)
        self._thread.start()

    def _on_stop(self):
        self.rec_status.configure(text="Нажмите Q или ESC в окне видео.",
                                   text_color="#f39c12")

    def _tracking_done(self, result):
        self._tracking_active = False
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")

        if result.get('error'):
            self.rec_status.configure(text=f"Ошибка: {result['error']}", text_color="#e74c3c")
        elif result.get('csv_path'):
            self.rec_status.configure(
                text=f"Готово. {result['csv_rows']} строк + видео.", text_color="#2ecc71")
            self.rec_file.configure(text=f"CSV: {result['csv_path']}\nAVI: {result.get('video_path','')}")
            self.csv_var.set(result['csv_path'])
            self.btn_analyze.configure(state="normal")
        else:
            self.rec_status.configure(text="Трекинг завершён (без записи).", text_color="#888")
        self._check_camera_async()

    # ── Analysis ────────────────────────────────────────────────────

    def _browse(self):
        path = filedialog.askopenfilename(
            initialdir=RECORDINGS_DIR, filetypes=[("CSV", "*.csv"), ("All", "*.*")])
        if path:
            self.csv_var.set(path)
            self.btn_analyze.configure(state="normal")

    def _on_analyze(self):
        csv_path = self.csv_var.get()
        if not csv_path or not os.path.isfile(csv_path):
            messagebox.showerror("Ошибка", "Выберите CSV файл.")
            return
        base = os.path.splitext(os.path.basename(csv_path))[0]
        html_path = os.path.join(REPORTS_DIR, f"{base}_report.html")

        self.btn_analyze.configure(state="disabled")
        self.progress.set(0.1)
        self.analysis_label.configure(text="Анализ...", text_color="#f39c12")

        def _work():
            try:
                self.after(0, lambda: self.progress.set(0.3))
                from report import generate_report
                generate_report(csv_path, html_path)
                self.after(0, lambda: self._analysis_done(html_path))
            except Exception as e:
                self.after(0, lambda: self._analysis_error(str(e)))

        threading.Thread(target=_work, daemon=True).start()

    def _analysis_done(self, path):
        self._last_report = path
        self.progress.set(1.0)
        self.btn_analyze.configure(state="normal")
        self.btn_report.configure(state="normal")
        self.analysis_label.configure(text=f"Готово: {os.path.basename(path)}",
                                       text_color="#2ecc71")

    def _analysis_error(self, msg):
        self.progress.set(0)
        self.btn_analyze.configure(state="normal")
        self.analysis_label.configure(text=f"Ошибка: {msg}", text_color="#e74c3c")

    def _open_report(self):
        if self._last_report and os.path.isfile(self._last_report):
            os.startfile(self._last_report)


if __name__ == "__main__":
    app = ZedGaitTracker()
    app.mainloop()
