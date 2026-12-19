import numpy as np
import pandas as pd


class ExtendedKalmanFilter2D:
  """Filtro de Kalman Extendido (EKF) 2D con estado [x, y, theta, bias_omega] y compuerta Mahalanobis."""

  def __init__(self, gps_noise_std: float = 3.2, mahalanobis_threshold: float = 9.21):
    # Estado: x, y, heading theta, sesgo estimado del giroscopio b_w
    self.x = np.zeros(4, dtype=float)
    self.P = np.diag([4.0, 4.0, 0.2, 0.02])
    self.Q = np.diag([0.15, 0.15, 0.015, 0.0008])
    self.R = np.diag([gps_noise_std**2, gps_noise_std**2])
    self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    # Chi-cuadrado con 2 grados de libertad: 9.21 ~ 99% confianza, 5.99 ~ 95%
    self.maha_thresh = float(mahalanobis_threshold)

  def predict(self, v_meas: float, omega_meas: float, dt: float) -> None:
    """Paso de predicción cinemática con Jacobiano analítico F = df/dx."""
    x, y, th, bw = self.x
    w_corr = omega_meas - bw

    if abs(w_corr) > 1e-4:
      x_next = x + (v_meas / w_corr) * (np.sin(th + w_corr * dt) - np.sin(th))
      y_next = y + (v_meas / w_corr) * (-np.cos(th + w_corr * dt) + np.cos(th))
    else:
      x_next = x + v_meas * np.cos(th) * dt
      y_next = y + v_meas * np.sin(th) * dt

    th_next = th + w_corr * dt
    self.x = np.array([x_next, y_next, th_next, bw], dtype=float)

    # Jacobiano linealizado F alrededor del estado actual
    F = np.eye(4, dtype=float)
    F[0, 2] = -v_meas * np.sin(th) * dt
    F[1, 2] = v_meas * np.cos(th) * dt
    F[2, 3] = -dt

    self.P = F @ self.P @ F.T + self.Q

  def update(self, z_gps: np.ndarray) -> tuple[bool, float]:
    """Actualización GPS con compuerta de rechazo de outliers por distancia de Mahalanobis."""
    y_innov = z_gps - (self.H @ self.x)
    S = self.H @ self.P @ self.H.T + self.R
    S_inv = np.linalg.inv(S)

    maha_sq = float(y_innov.T @ S_inv @ y_innov)
    if maha_sq > self.maha_thresh:
      # Medición rechazada (outlier multipath)
      return False, maha_sq

    K = self.P @ self.H.T @ S_inv
    self.x = self.x + (K @ y_innov)
    I_mat = np.eye(4)
    self.P = (I_mat - K @ self.H) @ self.P
    return True, maha_sq


def run_ekf_fusion(
    df: pd.DataFrame,
    dt: float = 0.25,
    gps_noise_std: float = 3.2,
    mahalanobis_threshold: float = 9.21,
) -> dict:
  """Ejecuta EKF sobre toda la secuencia y retorna métricas RMSE y elipses de covarianza."""
  ekf = ExtendedKalmanFilter2D(
      gps_noise_std=gps_noise_std,
      mahalanobis_threshold=mahalanobis_threshold,
  )
  n = len(df)
  est_x = np.zeros(n)
  est_y = np.zeros(n)
  est_bias = np.zeros(n)
  pos_covs = []
  maha_scores = np.full(n, np.nan)
  accepted_flags = np.zeros(n, dtype=bool)
  rejected_outliers = 0
  total_gps_obs = 0

  for k in range(n):
    if k > 0:
      ekf.predict(df["imu_v"].iloc[k - 1], df["imu_omega"].iloc[k - 1], dt)

    gx = df["gps_x"].iloc[k]
    gy = df["gps_y"].iloc[k]
    if np.isfinite(gx) and np.isfinite(gy):
      total_gps_obs += 1
      accepted, d2 = ekf.update(np.array([gx, gy]))
      maha_scores[k] = d2
      accepted_flags[k] = accepted
      if not accepted:
        rejected_outliers += 1

    est_x[k] = ekf.x[0]
    est_y[k] = ekf.x[1]
    est_bias[k] = ekf.x[3]
    pos_covs.append(ekf.P[:2, :2].copy())

  out_df = df.copy()
  out_df["ekf_x"] = est_x
  out_df["ekf_y"] = est_y
  out_df["est_gyro_bias"] = est_bias
  out_df["maha_d2"] = maha_scores
  out_df["gps_accepted"] = accepted_flags

  out_df["ekf_err"] = np.hypot(out_df["ekf_x"] - out_df["true_x"], out_df["ekf_y"] - out_df["true_y"])
  out_df["dr_err"] = np.hypot(out_df["dr_x"] - out_df["true_x"], out_df["dr_y"] - out_df["true_y"])
  out_df["gps_err"] = np.hypot(out_df["gps_x"] - out_df["true_x"], out_df["gps_y"] - out_df["true_y"])

  ekf_rmse = float(np.sqrt(np.mean(out_df["ekf_err"] ** 2)))
  dr_rmse = float(np.sqrt(np.mean(out_df["dr_err"] ** 2)))
  gps_valid = out_df["gps_err"].dropna()
  gps_rmse = float(np.sqrt(np.mean(gps_valid**2))) if len(gps_valid) else np.nan

  return {
      "ekf_rmse": round(ekf_rmse, 3),
      "dr_rmse": round(dr_rmse, 3),
      "gps_rmse": round(gps_rmse, 3),
      "rmse_reduction_vs_gps_pct": round((1.0 - ekf_rmse / max(1e-6, gps_rmse)) * 100.0, 1),
      "rejected_outliers": int(rejected_outliers),
      "total_gps_obs": int(total_gps_obs),
      "final_estimated_bias": round(float(est_bias[-1]), 4),
      "pos_covs": pos_covs,
      "df": out_df,
  }
