# Extended Kalman Filter (EKF) Multi-Sensor Fusion Tracker

A real-time state estimation and sensor fusion engine built with **Python**, **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit** that fuses noisy, intermittent **GPS measurements** with drifting **IMU/odometry** using analytical Jacobians, online gyroscope-bias estimation, and **Mahalanobis ($\chi^2$) outlier gating**.

🚀 **Live Demo:** [Try the EKF Sensor Fusion Tracker Here](https://oscar-ekf-sensor-fusion.streamlit.app/)

## Modular EKF State Estimation Architecture
```mermaid
flowchart LR
    A["Simulated CTRV Trajectory<br/>Noisy GPS + Drifting IMU"] --> B["EKF Prediction Step<br/>Analytical Jacobian F & Covariance P"]
    B --> C["Mahalanobis χ² Gate<br/>Multipath Outlier Rejection"]
    C --> D["Kalman Measurement Update<br/>State [x, y, θ, b_ω] Correction"]
    D --> E["Real-Time Diagnostics<br/>RMSE, 95% Ellipses & Bias Tracking"]
```

## Project Structure
* `src/sensor_simulator.py` — Generates a 2D nonlinear Constant Turn Rate and Velocity (CTRV) trajectory with configurable GPS Gaussian noise, dropouts, multipath outliers, and cumulative IMU gyroscope bias drift.
* `src/ekf_fusion_engine.py` — Implements a 4-state Extended Kalman Filter (`[x, y, θ, b_ω]`) with linearized analytical Jacobians, Mahalanobis ($\chi^2$) innovation gating to reject corrupted GPS fixes, and RMSE benchmarking against raw GPS and pure dead-reckoning.
* `app.py` — Interactive Streamlit telemetry console featuring sliders for GPS noise, IMU drift, dropout/outlier rates, and $\chi^2$ gate threshold, rendering 2D trajectories with 95% covariance ellipses, error curves, online gyro-bias convergence, and Mahalanobis distances.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Online Gyroscope Bias Estimation:** Models gyro drift directly inside the augmented state vector so the filter self-calibrates even across sustained GPS dropouts.
* **Mahalanobis ($\chi^2$) Outlier Gating:** Computes the innovation distance $d^2 = y^T S^{-1} y$ before every measurement update to discard multipath GPS spikes without destabilizing the trajectory.
* **Uncertainty Visualization:** Projects 95% positional confidence ellipses directly from the 2×2 sub-block of the EKF state covariance matrix $P_k$.

<img width="932" height="385" alt="image" src="https://github.com/user-attachments/assets/ec26d704-fba3-4c21-a6b3-6eed5cb0abf2" />
