import ctypes
import os
import time
import math
import cv2
import numpy as np

# 1. 載入編譯好的純 C++ 卡爾曼濾波器 DLL
dll_path = os.path.abspath("../cpp_core/kalman_core.dll")
if not os.path.exists(dll_path):
    raise FileNotFoundError(f"找不到 C++ 核心庫: {dll_path}，請先執行 g++ 編譯指令！")

kf_lib = ctypes.CDLL(dll_path)
kf_lib.kf_step.argtypes = [
    ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_double,
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double)
]

class BallisticPhysicsSimulator:
    """生成受重力加速度影響的拋物線飛行球體畫面，並設置中央黑色遮蔽牆測試盲測預測能力"""
    def __init__(self, width=960, height=540):
        self.w = width
        self.h = height
        self.g = 680.0  # 真實重力加速度 (px/s^2)
        self.reset_throw()

    def reset_throw(self):
        self.x = 70.0
        self.y = 430.0
        self.vx = np.random.uniform(310.0, 360.0)
        self.vy = np.random.uniform(-560.0, -500.0)

    def step_frame(self, dt):
        # 物理位置更新
        self.x += self.vx * dt
        self.y += self.vy * dt + 0.5 * self.g * dt * dt
        self.vy += self.g * dt

        # 觸地反彈或飛出右邊界則重新發球
        if self.y > self.h - 40:
            self.y = self.h - 40
            self.vy = -self.vy * 0.78
        if self.x > self.w - 40:
            self.reset_throw()
            return None, (0, 0), False

        # 繪製背景網格
        frame = np.full((self.h, self.w, 3), (28, 30, 36), dtype=np.uint8)
        for gx in range(0, self.w, 60):
            cv2.line(frame, (gx, 0), (gx, self.h), (42, 45, 52), 1)
        for gy in range(0, self.h, 60):
            cv2.line(frame, (0, gy), (self.w, gy), (42, 45, 52), 1)

        # 繪製藍色球體 (加入輕微高斯感測雜訊模擬真實攝影機抖動)
        noisy_x = int(self.x + np.random.normal(0, 2.2))
        noisy_y = int(self.y + np.random.normal(0, 2.2))
        cv2.circle(frame, (noisy_x, noisy_y), 22, (235, 130, 30), -1)
        cv2.circle(frame, (noisy_x - 6, noisy_y - 6), 6, (255, 200, 140), -1)

        # 繪製中央物理遮蔽牆 (Occlusion Zone: X = 420 ~ 630)，遮擋攝影機視線！
        occ_x1, occ_x2 = 420, 630
        is_occluded = (occ_x1 <= self.x <= occ_x2)
        cv2.rectangle(frame, (occ_x1, 60), (occ_x2, self.h - 30), (18, 18, 22), -1)
        cv2.rectangle(frame, (occ_x1, 60), (occ_x2, self.h - 30), (90, 90, 105), 2)
        cv2.putText(frame, "OCCLUSION ZONE", (occ_x1 + 25, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (140, 140, 160), 2)
        cv2.putText(frame, "(Camera Blind Spot)", (occ_x1 + 22, 128),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (110, 110, 130), 1)

        return frame, (self.x, self.y), is_occluded

def detect_blue_ball_opencv(frame):
    """OpenCV 4.x 影像處理管線: 高斯模糊 -> HSV 色彩空間 -> 形態學開運算 -> 輪廓圓度篩選"""
    blurred = cv2.GaussianBlur(frame, (5, 5), 2.0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # 藍色球體 HSV 閾值範圍
    lower_blue = np.array([95, 110, 80])
    upper_blue = np.array([130, 255, 255])
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_box = None
    max_area = 0

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        aspect = min(w, h) / max(w, h) if max(w, h) > 0 else 0
        if aspect > 0.72 and area >= 350 and area > max_area:
            max_area = area
            best_box = (x, y, w, h)

    return best_box, mask

def main():
    sim = BallisticPhysicsSimulator()
    use_webcam = False
    cap = None

    lin_x, lin_y = ctypes.c_double(0.0), ctypes.c_double(0.0)
    bal_x, bal_y = ctypes.c_double(0.0), ctypes.c_double(0.0)
    bal_g = ctypes.c_double(0.0)

    trail_gt, trail_lin, trail_bal = [], [], []
    occ_errors_lin, occ_errors_bal = [], []
    cpp_times_us = []

    dt = 1.0 / 60.0  # 固定 60 FPS 物理時間步長
    print("==================================================================")
    print("  Kalman-Ballistic-Tracker (C++ DLL + OpenCV 4.x 雙模型軌跡追蹤)  ")
    print("==================================================================")
    print("操作說明: 按 [C] 切換模擬拋物線 / 實體攝影機 | 按 [Q] 結束並輸出量化報告\n")

    while True:
        if not use_webcam:
            frame, (gt_x, gt_y), is_occluded = sim.step_frame(dt)
            if frame is None:
                kf_lib.kf_reset_all()
                trail_gt.clear()
                trail_lin.clear()
                trail_bal.clear()
                continue
        else:
            ret, frame = cap.read()
            if not ret:
                break
            gt_x, gt_y, is_occluded = None, None, False

        # 1. OpenCV 視覺偵測
        bbox, mask = detect_blue_ball_opencv(frame)
        has_meas = 1 if bbox is not None else 0
        zx = (bbox[0] + bbox[2] / 2.0) if has_meas else 0.0
        zy = (bbox[1] + bbox[3] / 2.0) if has_meas else 0.0

        # 2. 呼叫純 C++ 卡爾曼核心進行雙模型同步預測與更新 (計時微秒級延遲)
        t0 = time.perf_counter()
        kf_lib.kf_step(dt, has_meas, zx, zy,
                       ctypes.byref(lin_x), ctypes.byref(lin_y),
                       ctypes.byref(bal_x), ctypes.byref(bal_y), ctypes.byref(bal_g))
        t1 = time.perf_counter()
        cpp_times_us.append((t1 - t0) * 1e6)

        # 記錄軌跡與遮蔽盲區誤差
        if not use_webcam:
            trail_gt.append((int(gt_x), int(gt_y)))
            if is_occluded:
                err_l = math.hypot(lin_x.value - gt_x, lin_y.value - gt_y)
                err_b = math.hypot(bal_x.value - gt_x, bal_y.value - gt_y)
                occ_errors_lin.append(err_l)
                occ_errors_bal.append(err_b)

        trail_lin.append((int(lin_x.value), int(lin_y.value)))
        trail_bal.append((int(bal_x.value), int(bal_y.value)))
        if len(trail_bal) > 45:
            trail_bal.pop(0)
            trail_lin.pop(0)
            if trail_gt: trail_gt.pop(0)

        # 3. 視覺化繪製
        # 繪製實際偵測綠框 (Detected)
        if has_meas:
            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[0]+bbox[2], bbox[1]+bbox[3]), (0, 230, 0), 2)

        # 繪製模型 A 黃色虛線軌跡與預測框 (傳統 6D 等速模型 - 會在重力下飄高)
        for pt in trail_lin[-20:]:
            cv2.circle(frame, pt, 2, (0, 215, 255), -1)
        lx, ly = int(lin_x.value), int(lin_y.value)
        cv2.rectangle(frame, (lx - 22, ly - 22), (lx + 22, ly + 22), (0, 215, 255), 2)

        # 繪製模型 B 紅色實線軌跡與預測框 (升級版重力拋物線卡爾曼 - 盲區精準鎖定)
        for pt in trail_bal[-25:]:
            cv2.circle(frame, pt, 3, (50, 60, 255), -1)
        bx, by = int(bal_x.value), int(bal_y.value)
        cv2.rectangle(frame, (bx - 24, by - 24), (bx + 24, by + 24), (50, 60, 255), 2)
        cv2.circle(frame, (bx, by), 4, (50, 60, 255), -1)

        # 4. 左上角即時工程儀表板 (HUD)
        avg_us = np.mean(cpp_times_us[-100:])
        cv2.rectangle(frame, (12, 12), (405, 148), (15, 17, 22), -1)
        cv2.rectangle(frame, (12, 12), (405, 148), (80, 90, 110), 1)
        cv2.putText(frame, f"C++ Kalman Core Latency: {avg_us:.2f} us", (22, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 180), 2)
        cv2.putText(frame, f"Learned Gravity (g): {bal_g.value:.1f} px/s^2", (22, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 230), 1)
        cv2.putText(frame, "[Green] OpenCV HSV Detection", (22, 88),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 0), 1)
        cv2.putText(frame, "[Yellow] Baseline Linear KF (v=const)", (22, 112),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 215, 255), 1)
        cv2.putText(frame, "[Red] Ballistic Gravity KF (a=g)", (22, 136),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (70, 80, 255), 2)

        cv2.imshow("Kalman-Ballistic-Tracker (C++ Core + OpenCV)", frame)

        key = cv2.waitKey(16) & 0xFF
        if key == ord('q') or key == ord('Q'):
            break
        elif key == ord('c') or key == ord('C'):
            use_webcam = not use_webcam
            kf_lib.kf_reset_all()
            if use_webcam:
                cap = cv2.VideoCapture(0)
            elif cap is not None:
                cap.release()

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()

    # 5. 輸出量化對比實驗報告
    if occ_errors_lin and occ_errors_bal:
        rmse_lin = math.sqrt(np.mean(np.square(occ_errors_lin)))
        rmse_bal = math.sqrt(np.mean(np.square(occ_errors_bal)))
        improve = ((rmse_lin - rmse_bal) / rmse_lin) * 100.0
        print("==================================================================")
        print("  遮蔽盲區 (Occlusion Zone) 軌跡預測誤差量化對比 (RMSE)            ")
        print("==================================================================")
        print(f"  * 遮蔽盲區測試總幀數         : {len(occ_errors_bal)} frames")
        print(f"  * C++ 卡爾曼雙模型平均延遲   : {np.mean(cpp_times_us):.2f} us")
        print(f"  * 模型 A (傳統等速直線 KF)   : {rmse_lin:.2f} pixels (誤差較大)")
        print(f"  * 模型 B (重力加速度物理 KF) : {rmse_bal:.2f} pixels (誤差大幅降低 {improve:.1f}%)")
        print("==================================================================")

if __name__ == "__main__":
    main()