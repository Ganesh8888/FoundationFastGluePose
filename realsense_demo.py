import pyrealsense2 as rs
import numpy as np
import cv2
import time

def main():
    W, H, FPS = 640, 480, 30

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)

    profile = pipeline.start(config)

    # Align depth to color (important for pose + nice visualization)
    align = rs.align(rs.stream.color)

    # Depth scale (z16 -> meters)
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()
    print(f"[INFO] Depth scale: {depth_scale} meters per unit")

    # Optional: print intrinsics once
    # We'll fetch intrinsics from aligned depth frame later (same pixel grid as color)
    last_print = 0.0

    try:
        while True:
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)

            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()

            spatial = rs.spatial_filter()
            temporal = rs.temporal_filter()
            hole_filling = rs.hole_filling_filter()

            # inside loop, before converting depth to numpy:
            depth_frame = spatial.process(depth_frame)
            depth_frame = temporal.process(depth_frame)
            depth_frame = hole_filling.process(depth_frame)
            
            if not depth_frame or not color_frame:
                continue

            color = np.asanyarray(color_frame.get_data())              # HxWx3 uint8 BGR
            depth_z16 = np.asanyarray(depth_frame.get_data())          # HxW uint16

            # Metrics
            invalid_frac = float(np.mean(depth_z16 == 0.0))
            now = time.time()
            if now - last_print > 2.0:
                intr = depth_frame.profile.as_video_stream_profile().intrinsics
                
                print(
                    f"[INFO] Intrinsics: fx={intr.fx:.2f}, fy={intr.fy:.2f}, "
                    f"cx={intr.ppx:.2f}, cy={intr.ppy:.2f} | invalid depth: {invalid_frac*100:.2f}%"
                )
                last_print = now

            # Convert to meters for display scaling (optional)
            depth_m = depth_z16.astype(np.float32) * depth_scale



            # For visualization: clip depth to a range and colorize
            # (Adjust max_depth_m depending on your scene)
            max_depth_m = 2.0
            depth_vis = np.clip(depth_m / max_depth_m, 0.0, 1.0)
            depth_vis = (depth_vis * 255).astype(np.uint8)
            depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)

            # Show invalid depth pixels in black clearly (optional)
            depth_color[depth_z16 == 0] = (0, 0, 0)

            # Stack view
            vis = np.hstack([color, depth_color])
            cv2.putText(
                vis,
                f"Invalid depth: {invalid_frac*100:.2f}%",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("RealSense: Color | Depth (aligned)", vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):  # ESC or q
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

