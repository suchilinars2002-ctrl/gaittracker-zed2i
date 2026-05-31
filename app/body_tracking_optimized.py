"""
Body Tracking with Recording Support
ZED SDK Python Sample

On-screen buttons:
    [REC]  - Start recording
    [STOP] - Stop recording
    [EXIT] - Close application
"""
import cv2
import sys
import gc
import os
from datetime import datetime
import pyzed.sl as sl
import numpy as np

sys.path.insert(0, r"C:\Program Files (x86)\ZED SDK\samples\body tracking\body tracking\python")

# Output folder for recordings
OUTPUT_DIR = r"C:\Users\User\zed_body_tracking\recordings"

# Color palette for body IDs
ID_COLORS = [
    (232, 176, 59),
    (175, 208, 25),
    (102, 205, 105),
    (185, 0, 255),
    (99, 107, 252)
]

# Button definitions (x, y, width, height)
BUTTON_REC = (10, 10, 80, 35)
BUTTON_STOP = (100, 10, 80, 35)
BUTTON_EXIT = (190, 10, 80, 35)


class Button:
    def __init__(self, x, y, w, h, label, color_normal, color_hover):
        self.x = x
        self.y = y
        self.w = w
        self.h = h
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
        text_size = cv2.getTextSize(self.label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        text_x = self.x + (self.w - text_size[0]) // 2
        text_y = self.y + (self.h + text_size[1]) // 2
        cv2.putText(img, self.label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


class AppState:
    def __init__(self):
        self.recording = False
        self.running = True
        self.video_writer = None
        self.mouse_x = 0
        self.mouse_y = 0
        self.click = False


def get_color(idx):
    if idx < 0:
        return (236, 184, 36)
    return ID_COLORS[idx % len(ID_COLORS)]


def render_skeleton(image, body, scale, bones):
    """Draw skeleton on image"""
    color = get_color(body.id)

    for bone in bones:
        kp_a = body.keypoint_2d[bone[0].value]
        kp_b = body.keypoint_2d[bone[1].value]

        pt_a = (int(kp_a[0] * scale[0]), int(kp_a[1] * scale[1]))
        pt_b = (int(kp_b[0] * scale[0]), int(kp_b[1] * scale[1]))

        if (0 < pt_a[0] < image.shape[1] and 0 < pt_a[1] < image.shape[0] and
            0 < pt_b[0] < image.shape[1] and 0 < pt_b[1] < image.shape[0]):
            cv2.line(image, pt_a, pt_b, color, 2, cv2.LINE_AA)

    for kp in body.keypoint_2d:
        pt = (int(kp[0] * scale[0]), int(kp[1] * scale[1]))
        if 0 < pt[0] < image.shape[1] and 0 < pt[1] < image.shape[0]:
            cv2.circle(image, pt, 4, color, -1)


def mouse_callback(event, x, y, flags, state):
    state.mouse_x = x
    state.mouse_y = y
    if event == cv2.EVENT_LBUTTONDOWN:
        state.click = True


def main():
    print("=" * 60)
    print("ZED Body Tracking with Recording")
    print("=" * 60)

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Initialize state
    state = AppState()

    # Create buttons
    btn_rec = Button(10, 10, 80, 35, "REC", (0, 0, 180), (0, 0, 255))
    btn_stop = Button(100, 10, 80, 35, "STOP", (0, 120, 0), (0, 180, 0))
    btn_exit = Button(190, 10, 80, 35, "EXIT", (120, 0, 0), (180, 0, 0))

    zed = sl.Camera()

    # HD720 for balance between quality and memory
    init_params = sl.InitParameters()
    init_params.camera_resolution = sl.RESOLUTION.HD720
    init_params.camera_fps = 30
    init_params.coordinate_units = sl.UNIT.METER
    init_params.depth_mode = sl.DEPTH_MODE.NEURAL
    init_params.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP

    err = zed.open(init_params)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"Camera open failed: {err}")
        return

    print("Camera opened successfully")

    positional_tracking_parameters = sl.PositionalTrackingParameters()
    zed.enable_positional_tracking(positional_tracking_parameters)

    body_param = sl.BodyTrackingParameters()
    body_param.enable_tracking = True
    body_param.enable_body_fitting = True
    body_param.detection_model = sl.BODY_TRACKING_MODEL.HUMAN_BODY_FAST
    body_param.body_format = sl.BODY_FORMAT.BODY_18

    print("Enabling body tracking...")
    err = zed.enable_body_tracking(body_param)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"Body tracking failed: {err}")
        zed.close()
        return

    print("Body tracking enabled")

    body_runtime_param = sl.BodyTrackingRuntimeParameters()
    body_runtime_param.detection_confidence_threshold = 40

    camera_info = zed.get_camera_information()
    cam_w = camera_info.camera_configuration.resolution.width
    cam_h = camera_info.camera_configuration.resolution.height

    # Display at 720p
    display_w = 1280
    display_h = 720
    display_resolution = sl.Resolution(display_w, display_h)
    image_scale = [display_w / cam_w, display_h / cam_h]

    # Pre-allocate ZED matrices
    image = sl.Mat()
    bodies = sl.Bodies()

    frame_count = 0
    bones = sl.BODY_18_BONES

    # Setup window
    window_name = "ZED Body Tracking"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback, state)

    print("Starting... Window will appear now.")
    print(f"Recordings will be saved to: {OUTPUT_DIR}")

    try:
        while state.running:
            if zed.grab() == sl.ERROR_CODE.SUCCESS:
                # Get image
                zed.retrieve_image(image, sl.VIEW.LEFT, sl.MEM.CPU, display_resolution)
                zed.retrieve_bodies(bodies, body_runtime_param)

                # Get frame
                image_data = image.get_data()
                display_frame = np.ascontiguousarray(image_data[:, :, :3])

                # Render skeletons
                for body in bodies.body_list:
                    if body.tracking_state == sl.OBJECT_TRACKING_STATE.OK:
                        if len(body.keypoint_2d) > 0:
                            render_skeleton(display_frame, body, image_scale, bones)

                # Update button hover states
                btn_rec.hovered = btn_rec.contains(state.mouse_x, state.mouse_y)
                btn_stop.hovered = btn_stop.contains(state.mouse_x, state.mouse_y)
                btn_exit.hovered = btn_exit.contains(state.mouse_x, state.mouse_y)

                # Handle button clicks
                if state.click:
                    if btn_rec.contains(state.mouse_x, state.mouse_y) and not state.recording:
                        # Start recording
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        video_path = os.path.join(OUTPUT_DIR, f"tracking_{timestamp}.avi")
                        fourcc = cv2.VideoWriter_fourcc(*'XVID')
                        state.video_writer = cv2.VideoWriter(video_path, fourcc, 30, (display_w, display_h))
                        state.recording = True
                        print(f"Recording started: {video_path}")

                    elif btn_stop.contains(state.mouse_x, state.mouse_y) and state.recording:
                        # Stop recording
                        if state.video_writer:
                            state.video_writer.release()
                            state.video_writer = None
                        state.recording = False
                        print("Recording stopped")

                    elif btn_exit.contains(state.mouse_x, state.mouse_y):
                        # Exit
                        state.running = False

                    state.click = False

                # Write frame if recording
                if state.recording and state.video_writer:
                    state.video_writer.write(display_frame)

                # Draw UI elements
                btn_rec.draw(display_frame, enabled=not state.recording)
                btn_stop.draw(display_frame, enabled=state.recording)
                btn_exit.draw(display_frame)

                # Show recording indicator
                if state.recording:
                    cv2.circle(display_frame, (300, 27), 8, (0, 0, 255), -1)
                    cv2.putText(display_frame, "RECORDING", (315, 32),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                # Show body count
                cv2.putText(display_frame, f"Bodies: {len(bodies.body_list)}",
                           (display_w - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                cv2.imshow(window_name, display_frame)

                # Cleanup
                del display_frame
                del image_data

                # Periodic garbage collection
                frame_count += 1
                if frame_count % 90 == 0:
                    gc.collect()

                # Handle keyboard (ESC or Q to quit)
                key = cv2.waitKey(1) & 0xFF
                if key == 27 or key == ord('q'):
                    state.running = False

    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        # Stop recording if active
        if state.video_writer:
            state.video_writer.release()
            print("Recording saved")

        # Cleanup
        cv2.destroyAllWindows()
        image.free(sl.MEM.CPU)
        zed.disable_body_tracking()
        zed.disable_positional_tracking()
        zed.close()
        gc.collect()
        print("Application closed.")


if __name__ == "__main__":
    main()
