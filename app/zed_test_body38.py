"""
ZED 2i — Body Tracking (BODY_38, ACCURATE) + CSV Recording
Кнопки REC / STOP / EXIT на экране. Q/ESC для выхода.
"""
import cv2
import gc
import os
import csv
from datetime import datetime
import pyzed.sl as sl
import numpy as np

OUTPUT_DIR = r"C:\Users\User\zed_body_tracking\recordings"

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


def make_csv_header():
    h = ["wall_timestamp", "device_timestamp_usec", "body_id"]
    for name in JOINT_NAMES_38:
        h.extend([f"{name}_x", f"{name}_y", f"{name}_z", f"{name}_conf"])
    return h


class Button:
    def __init__(self, x, y, w, h, label, color_normal, color_hover):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.label = label
        self.color_normal = color_normal
        self.color_hover = color_hover
        self.hovered = False

    def contains(self, px, py):
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h

    def draw(self, img, enabled=True):
        color = self.color_hover if self.hovered else self.color_normal
        if not enabled:
            color = (100, 100, 100)
        cv2.rectangle(img, (self.x, self.y), (self.x + self.w, self.y + self.h), color, -1)
        cv2.rectangle(img, (self.x, self.y), (self.x + self.w, self.y + self.h), (255, 255, 255), 1)
        ts = cv2.getTextSize(self.label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        tx = self.x + (self.w - ts[0]) // 2
        ty = self.y + (self.h + ts[1]) // 2
        cv2.putText(img, self.label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


class AppState:
    def __init__(self):
        self.recording = False
        self.running = True
        self.mouse_x = 0
        self.mouse_y = 0
        self.click = False
        self.csv_file = None
        self.csv_writer = None
        self.csv_path = None
        self.csv_rows = 0


def mouse_callback(event, x, y, flags, state):
    state.mouse_x = x
    state.mouse_y = y
    if event == cv2.EVENT_LBUTTONDOWN:
        state.click = True


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    state = AppState()

    btn_rec = Button(10, 10, 80, 35, "REC", (0, 0, 180), (0, 0, 255))
    btn_stop = Button(100, 10, 80, 35, "STOP", (0, 120, 0), (0, 180, 0))
    btn_exit = Button(190, 10, 80, 35, "EXIT", (120, 0, 0), (180, 0, 0))

    zed = sl.Camera()

    init_params = sl.InitParameters()
    init_params.camera_resolution = sl.RESOLUTION.HD720
    init_params.camera_fps = 30
    init_params.coordinate_units = sl.UNIT.MILLIMETER
    init_params.depth_mode = sl.DEPTH_MODE.NEURAL
    init_params.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP

    err = zed.open(init_params)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"Ошибка камеры: {err}")
        return

    print("Камера открыта")

    zed.enable_positional_tracking(sl.PositionalTrackingParameters())

    body_param = sl.BodyTrackingParameters()
    body_param.enable_tracking = True
    body_param.enable_body_fitting = True
    body_param.detection_model = sl.BODY_TRACKING_MODEL.HUMAN_BODY_ACCURATE
    body_param.body_format = sl.BODY_FORMAT.BODY_38

    err = zed.enable_body_tracking(body_param)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"Ошибка body tracking: {err}")
        zed.close()
        return

    print("Body tracking: BODY_38, ACCURATE")

    body_runtime = sl.BodyTrackingRuntimeParameters()
    body_runtime.detection_confidence_threshold = 40

    image = sl.Mat()
    bodies = sl.Bodies()
    bones = sl.BODY_38_BONES

    cam_info = zed.get_camera_information()
    cam_w = cam_info.camera_configuration.resolution.width
    cam_h = cam_info.camera_configuration.resolution.height
    display_w, display_h = 1280, 720
    display_res = sl.Resolution(display_w, display_h)
    scale = [display_w / cam_w, display_h / cam_h]

    colors = [(47, 255, 173), (255, 100, 50), (50, 100, 255), (255, 255, 50), (255, 50, 255)]

    window_name = "ZED Body Tracking (38)"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback, state)

    frame_count = 0
    print(f"Запущено. Кнопки: REC/STOP/EXIT. Q/ESC для выхода.")
    print(f"CSV сохраняются в: {OUTPUT_DIR}")

    try:
        while state.running:
            if zed.grab() == sl.ERROR_CODE.SUCCESS:
                zed.retrieve_image(image, sl.VIEW.LEFT, sl.MEM.CPU, display_res)
                zed.retrieve_bodies(bodies, body_runtime)

                frame = np.ascontiguousarray(image.get_data()[:, :, :3])

                # Рисуем скелеты
                for body in bodies.body_list:
                    if body.tracking_state != sl.OBJECT_TRACKING_STATE.OK:
                        continue
                    if len(body.keypoint_2d) == 0:
                        continue

                    color = colors[body.id % len(colors)]

                    for bone in bones:
                        kp_a = body.keypoint_2d[bone[0].value]
                        kp_b = body.keypoint_2d[bone[1].value]
                        pt_a = (int(kp_a[0] * scale[0]), int(kp_a[1] * scale[1]))
                        pt_b = (int(kp_b[0] * scale[0]), int(kp_b[1] * scale[1]))
                        if (0 < pt_a[0] < display_w and 0 < pt_a[1] < display_h and
                            0 < pt_b[0] < display_w and 0 < pt_b[1] < display_h):
                            cv2.line(frame, pt_a, pt_b, color, 2, cv2.LINE_AA)

                    for kp in body.keypoint_2d:
                        pt = (int(kp[0] * scale[0]), int(kp[1] * scale[1]))
                        if 0 < pt[0] < display_w and 0 < pt[1] < display_h:
                            cv2.circle(frame, pt, 4, color, -1)

                # CSV запись
                if state.recording:
                    wall_ts = datetime.now().isoformat(timespec="milliseconds")
                    device_ts = zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_microseconds()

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

                        row = [wall_ts, device_ts, body.id]
                        for j in range(38):
                            if j < len(kp3d):
                                x, y, z = kp3d[j][0], kp3d[j][1], kp3d[j][2]
                                # NaN check
                                if np.isnan(x): x = 0.0
                                if np.isnan(y): y = 0.0
                                if np.isnan(z): z = 0.0
                                conf = 0
                                if kp_conf is not None and j < len(kp_conf):
                                    c = kp_conf[j]
                                    conf = 0 if np.isnan(c) else int(c)
                                row.extend([f"{x:.1f}", f"{y:.1f}", f"{z:.1f}", conf])
                            else:
                                row.extend(["0.0", "0.0", "0.0", 0])
                        state.csv_writer.writerow(row)
                        state.csv_rows += 1

                        if state.csv_rows % 50 == 0:
                            state.csv_file.flush()

                # Hover кнопок
                btn_rec.hovered = btn_rec.contains(state.mouse_x, state.mouse_y)
                btn_stop.hovered = btn_stop.contains(state.mouse_x, state.mouse_y)
                btn_exit.hovered = btn_exit.contains(state.mouse_x, state.mouse_y)

                # Клики
                if state.click:
                    if btn_rec.contains(state.mouse_x, state.mouse_y) and not state.recording:
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                        state.csv_path = os.path.join(OUTPUT_DIR, f"zed38_{ts}.csv")
                        state.csv_file = open(state.csv_path, "w", newline="", encoding="utf-8")
                        state.csv_writer = csv.writer(state.csv_file)
                        state.csv_writer.writerow(make_csv_header())
                        state.csv_rows = 0
                        state.recording = True
                        print(f"[REC] {state.csv_path}")

                    elif btn_stop.contains(state.mouse_x, state.mouse_y) and state.recording:
                        state.csv_file.flush()
                        state.csv_file.close()
                        state.csv_file = None
                        state.csv_writer = None
                        state.recording = False
                        print(f"[STOP] {state.csv_rows} строк -> {state.csv_path}")

                    elif btn_exit.contains(state.mouse_x, state.mouse_y):
                        state.running = False

                    state.click = False

                # Кнопки
                btn_rec.draw(frame, enabled=not state.recording)
                btn_stop.draw(frame, enabled=state.recording)
                btn_exit.draw(frame)

                # Индикатор записи
                if state.recording:
                    if (frame_count // 10) % 2 == 0:
                        cv2.circle(frame, (290, 27), 8, (0, 0, 255), -1)
                    cv2.putText(frame, f"REC {state.csv_rows}", (305, 32),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                # Инфо
                cv2.putText(frame, f"Bodies: {len(bodies.body_list)}",
                            (display_w - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                cv2.imshow(window_name, frame)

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
        if state.csv_file:
            state.csv_file.flush()
            state.csv_file.close()
            print(f"[SAVE] {state.csv_rows} строк -> {state.csv_path}")

        cv2.destroyAllWindows()
        image.free(sl.MEM.CPU)
        zed.disable_body_tracking()
        zed.disable_positional_tracking()
        zed.close()
        gc.collect()
        print(f"Завершено. {frame_count} кадров.")


if __name__ == "__main__":
    main()
