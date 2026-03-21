from datareader import YcbineoatReader, RealSenseStreamReader
import cv2
import numpy as np

reader = RealSenseStreamReader(width=640, height=480, fps=30, enable_filters=True, zfar=2.0, shorter_side=480)

try:
    while True:
        color = reader.get_color(0)
        depth = reader.get_depth(0)

        invalid = reader.get_invalid_depth_percent()
        #print(f"Invalid depth: {invalid:.2f}%")

        # depth visualization
        depth_vis = np.clip(depth / 2.0, 0, 1)
        depth_vis = (depth_vis * 255).astype(np.uint8)
        depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
        depth_vis[depth == 0] = (0, 0, 0)

        vis = np.hstack([color, depth_vis])
        cv2.imshow("RealSenseReader: color | depth", vis)

        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord("q")):
            break
finally:
    reader.stop()
    cv2.destroyAllWindows()