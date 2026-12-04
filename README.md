# Kalman-Ballistic-Tracker: Hybrid C++/Python Ballistic Trajectory Tracking with Gravity-Aware Kalman Filter

## 1. 專案起源
本專案靈感源自開源電腦視覺教學專案 [`simple-opencv-kalman-tracker`](https://github.com/Myzhar/simple-opencv-kalman-tracker)，針對原版專案在現代環境與物理模型上的限制，進行了完整的底層架構重構與演算法升級：

1. **跨語言混合高效能架構（Pure C++17 DLL + Python OpenCV 4.x）**：將核心狀態估計與矩陣運算從 OpenCV 黑盒子抽離，以純 C++17 從零實作雙卡爾曼濾波器引擎並編譯為原生動態連結庫（`kalman_core.dll`），透過 `ctypes` 供 Python 視覺管線即時呼叫（單次雙模型推論僅 `32.40 µs`）。
2. **物理運動學模型升級（等速模型 $\rightarrow$ 重力加速度拋物線模型）**：原版僅支援一階等速度假設（$v = \text{const}$），物體受重力做拋物線運動時會產生嚴重預測偏移。本專案擴充狀態向量引入自適應重力加速度項 $g$（$y_{t} = y_{t-1} + v_y \Delta t + \frac{1}{2}g\Delta t^2$），實現拋物線軌跡精準鎖定。
3. **遮蔽盲區量化評估系統**：內建帶中央遮蔽牆的物理拋物線模擬場，在攝影機完全失去目標的盲區內，即時量化對比傳統等速模型與重力模型的均方根預測誤差。

## 2. 編譯與執行

### 步驟一：編譯純 C++ 卡爾曼濾波器核心庫 (DLL)
    cd cpp_core
    g++ -O3 -shared -std=c++17 kalman_engine.cpp -o kalman_core.dll

### 步驟二：啟動 OpenCV 視覺追蹤與雙模型對比視窗
    cd ../python_app
    python ball_tracker.py

*(執行時按 `C` 可切換「內建拋物線物理模擬場」與「實體 Webcam 藍球追蹤」；按 `Q` 結束並於終端機印出盲區誤差 RMSE 報告)*

## 3. 遮蔽盲區軌跡預測實驗結果
*(測試條件：60 FPS 拋物線飛行球體穿越 X=420~630 攝影機遮蔽盲區，累計 115 幀盲區雙模型同步預測)*

| 追蹤演算法架構 (Kalman Filter Model) | 運動學狀態空間 | 雙模型單幀計算延遲 | 盲區預測均方根誤差| 誤差改善幅度 |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline: 傳統等速直線卡爾曼濾波器** | $[x, y, v_x, v_y]$ | 32.40 µs | 162.52 pixels | Baseline (受重力偏移) |
| **Ours: 重力加速度感知拋物線卡爾曼** | $[x, y, v_x, v_y, g]$ | **32.40 µs** | **36.41 pixels** | **誤差大幅降低 77.6%** |

### 即時視覺追蹤對比畫面
*(綠框：OpenCV HSV 實際偵測｜黃框：傳統等速預測｜紅框：重力拋物線預測)*
![Tracking Demo](assets/tracking_demo.png)

### 終端機量化誤差報告
![Benchmark Result](assets/benchmark_result.png)