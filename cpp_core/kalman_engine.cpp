#include <cmath>
#include <cstring>
#include <algorithm>

#ifdef _WIN32
  #define EXPORT __declspec(dllexport)
#else
  #define EXPORT
#endif

// =========================================================================
// 純 C++17 輕量級 5x5 矩陣運算與 5 維卡爾曼濾波器 (x, y, vx, vy, g)
// =========================================================================
class BallisticKalmanFilter {
private:
    static constexpr int N = 5; // 狀態維度: [x, y, vx, vy, g]
    static constexpr int M = 2; // 觀測維度: [z_x, z_y]

    double x[N];        // 狀態向量
    double P[N][N];     // 狀態誤差共變異數矩陣
    double Q[N][N];     // 過程雜訊共變異數矩陣
    double R[M][M];     // 量測雜訊共變異數矩陣
    bool initialized;
    bool use_gravity;   // true: 7/5維重力拋物線模型; false: 傳統等速直線模型

    void mat_mul_5x5(const double A[N][N], const double B[N][N], double C[N][N]) {
        double tmp[N][N] = {0};
        for (int i = 0; i < N; ++i)
            for (int k = 0; k < N; ++k)
                for (int j = 0; j < N; ++j)
                    tmp[i][j] += A[i][k] * B[k][j];
        std::memcpy(C, tmp, sizeof(tmp));
    }

    void mat_mul_5x5_T(const double A[N][N], const double B[N][N], double C[N][N]) {
        double tmp[N][N] = {0};
        for (int i = 0; i < N; ++i)
            for (int k = 0; k < N; ++k)
                for (int j = 0; j < N; ++j)
                    tmp[i][j] += A[i][k] * B[j][k];
        std::memcpy(C, tmp, sizeof(tmp));
    }

public:
    BallisticKalmanFilter(bool enable_gravity = true)
        : initialized(false), use_gravity(enable_gravity) {
        std::memset(x, 0, sizeof(x));
        std::memset(P, 0, sizeof(P));
        std::memset(Q, 0, sizeof(Q));
        std::memset(R, 0, sizeof(R));

        // 初始化過程雜訊 Q 與量測雜訊 R
        Q[0][0] = 0.5;   // x 位置雜訊
        Q[1][1] = 0.5;   // y 位置雜訊
        Q[2][2] = 4.0;   // vx 速度雜訊
        Q[3][3] = 4.0;   // vy 速度雜訊
        Q[4][4] = enable_gravity ? 15.0 : 0.0; // 重力加速度 g 自適應學習雜訊

        R[0][0] = 9.0;   // 攝影機/HSV 偵測中心 X 誤差變異數 (約 3 px 標準差)
        R[1][1] = 9.0;   // 攝影機/HSV 偵測中心 Y 誤差變異數
    }

    void reset() {
        initialized = false;
        std::memset(x, 0, sizeof(x));
    }

    bool is_initialized() const { return initialized; }

    // 步驟 1: 時間更新 (Predict Step) - 根據牛頓運動學推進狀態
    void predict(double dt) {
        if (!initialized) return;

        // 狀態轉移矩陣 F (含二階重力項 0.5 * g * dt^2)
        double F[N][N] = {0};
        for (int i = 0; i < N; ++i) F[i][i] = 1.0;
        F[0][2] = dt;
        F[1][3] = dt;
        if (use_gravity) {
            F[1][4] = 0.5 * dt * dt;
            F[3][4] = dt;
        }

        // x_pred = F * x
        double x_pred[N] = {0};
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                x_pred[i] += F[i][j] * x[j];
        std::memcpy(x, x_pred, sizeof(x));

        // P_pred = F * P * F^T + Q
        double FP[N][N];
        mat_mul_5x5(F, P, FP);
        mat_mul_5x5_T(FP, F, P);
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                P[i][j] += Q[i][j];
    }

    // 步驟 2: 量測更新 (Correct Step) - 融合 OpenCV 實際偵測座標
    void update(double zx, double zy) {
        if (!initialized) {
            x[0] = zx;
            x[1] = zy;
            x[2] = 0.0;
            x[3] = 0.0;
            x[4] = use_gravity ? 500.0 : 0.0; // 初始重力先驗估計 (px/s^2)

            std::memset(P, 0, sizeof(P));
            P[0][0] = 10.0;
            P[1][1] = 10.0;
            P[2][2] = 500.0;
            P[3][3] = 500.0;
            P[4][4] = use_gravity ? 200.0 : 0.0;
            initialized = true;
            return;
        }

        // 觀測矩陣 H = [1 0 0 0 0; 0 1 0 0 0]，創新殘差 y = z - H*x
        double y0 = zx - x[0];
        double y1 = zy - x[1];

        // 殘差共變異數 S = H * P * H^T + R (2x2 矩陣)
        double s00 = P[0][0] + R[0][0];
        double s01 = P[0][1] + R[0][1];
        double s10 = P[1][0] + R[1][0];
        double s11 = P[1][1] + R[1][1];

        // 計算 2x2 逆矩陣 S^-1
        double det = s00 * s11 - s01 * s10;
        if (std::abs(det) < 1e-9) return;
        double inv_det = 1.0 / det;
        double invS00 =  s11 * inv_det;
        double invS01 = -s01 * inv_det;
        double invS10 = -s10 * inv_det;
        double invS11 =  s00 * inv_det;

        // 卡爾曼增益 K = P * H^T * S^-1 (5x2 矩陣)
        double K[N][M];
        for (int i = 0; i < N; ++i) {
            K[i][0] = P[i][0] * invS00 + P[i][1] * invS10;
            K[i][1] = P[i][0] * invS01 + P[i][1] * invS11;
        }

        // 更新狀態估計 x = x + K * y
        for (int i = 0; i < N; ++i) {
            x[i] += K[i][0] * y0 + K[i][1] * y1;
        }
        if (!use_gravity) x[4] = 0.0;

        // 更新共變異數 P = (I - K * H) * P
        double I_KH[N][N] = {0};
        for (int i = 0; i < N; ++i) I_KH[i][i] = 1.0;
        for (int i = 0; i < N; ++i) {
            I_KH[i][0] -= K[i][0];
            I_KH[i][1] -= K[i][1];
        }
        double newP[N][N];
        mat_mul_5x5(I_KH, P, newP);
        std::memcpy(P, newP, sizeof(newP));
    }

    void get_state(double& out_x, double& out_y, double& out_vx, double& out_vy, double& out_g) const {
        out_x = x[0];
        out_y = x[1];
        out_vx = x[2];
        out_vy = x[3];
        out_g = x[4];
    }
};

// 全域雙追蹤器實例 (對比實驗用)
static BallisticKalmanFilter kf_linear(false);   // 模型 A: 傳統等速直線卡爾曼
static BallisticKalmanFilter kf_ballistic(true); // 模型 B: 重力加速度拋物線卡爾曼

extern "C" {
    EXPORT void kf_reset_all() {
        kf_linear.reset();
        kf_ballistic.reset();
    }

    EXPORT void kf_step(double dt, int has_measurement, double zx, double zy,
                        double* out_lin_x, double* out_lin_y,
                        double* out_bal_x, double* out_bal_y, double* out_bal_g) {
        kf_linear.predict(dt);
        kf_ballistic.predict(dt);

        if (has_measurement) {
            kf_linear.update(zx, zy);
            kf_ballistic.update(zx, zy);
        }

        double vx, vy, g;
        kf_linear.get_state(*out_lin_x, *out_lin_y, vx, vy, g);
        kf_ballistic.get_state(*out_bal_x, *out_bal_y, vx, vy, *out_bal_g);
    }
}