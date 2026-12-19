import numpy as np
import pandas as pd


def generate_sensor_fusion_trajectory(
    n_steps: int = 260,
    dt: float = 0.25,
    gps_noise_std: float = 3.2,
    imu_yaw_drift: float = 0.015,
    gps_dropout_rate: float = 0.22,
    outlier_rate: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
  """Simula una trayectoria 2D no lineal (modelo CTRV) con GPS intermitente/outliers e IMU con deriva."""
  rng = np.random.default_rng(seed)

  # Estado real: [x, y, v, theta]
  true_x = np.zeros(n_steps)
  true_y = np.zeros(n_steps)
  true_v = np.zeros(n_steps)
  true_theta = np.zeros(n_steps)

  # Perfil suave de velocidad y velocidad angular (curvas tipo circuito urbano / autónomo)
  t_arr = np.arange(n_steps) * dt
  cmd_v = 11.5 + 3.2 * np.sin(0.14 * t_arr)
  cmd_omega = 0.28 * np.sin(0.22 * t_arr) + 0.16 * np.cos(0.09 * t_arr)

  for k in range(1, n_steps):
    v = cmd_v[k - 1]
    w = cmd_omega[k - 1]
    th = true_theta[k - 1]

    if abs(w) > 1e-4:
      true_x[k] = true_x[k - 1] + (v / w) * (np.sin(th + w * dt) - np.sin(th))
      true_y[k] = true_y[k - 1] + (v / w) * (-np.cos(th + w * dt) + np.cos(th))
    else:
      true_x[k] = true_x[k - 1] + v * np.cos(th) * dt
      true_y[k] = true_y[k - 1] + v * np.sin(th) * dt

    true_theta[k] = th + w * dt
    true_v[k] = v

  # Lecturas IMU / Odometría: velocidad ruidosa + giroscopio con sesgo acumulativo (drift)
  imu_v = cmd_v + rng.normal(0.0, 0.45, size=n_steps)
  imu_omega = cmd_omega + imu_yaw_drift + rng.normal(0.0, 0.035, size=n_steps)

  # Trayectoria pura de Dead Reckoning (sin GPS) para demostrar la deriva acumulativa
  dr_x = np.zeros(n_steps)
  dr_y = np.zeros(n_steps)
  dr_theta = np.zeros(n_steps)
  for k in range(1, n_steps):
    v_m = imu_v[k - 1]
    w_m = imu_omega[k - 1]
    th_m = dr_theta[k - 1]
    if abs(w_m) > 1e-4:
      dr_x[k] = dr_x[k - 1] + (v_m / w_m) * (np.sin(th_m + w_m * dt) - np.sin(th_m))
      dr_y[k] = dr_y[k - 1] + (v_m / w_m) * (-np.cos(th_m + w_m * dt) + np.cos(th_m))
    else:
      dr_x[k] = dr_x[k - 1] + v_m * np.cos(th_m) * dt
      dr_y[k] = dr_y[k - 1] + v_m * np.sin(th_m) * dt
    dr_theta[k] = th_m + w_m * dt

  # Lecturas GPS: ruido gaussiano + dropouts + picos atípicos (multipath outliers)
  gps_x = true_x + rng.normal(0.0, gps_noise_std, size=n_steps)
  gps_y = true_y + rng.normal(0.0, gps_noise_std, size=n_steps)

  dropout_mask = rng.random(n_steps) < gps_dropout_rate
  dropout_mask[:3] = False  # Garantizar inicialización limpia

  outlier_mask = (rng.random(n_steps) < outlier_rate) & (~dropout_mask)
  outlier_mask[:5] = False
  gps_x[outlier_mask] += rng.choice([-1.0, 1.0], size=np.sum(outlier_mask)) * rng.uniform(
      14.0, 26.0, size=np.sum(outlier_mask)
  )
  gps_y[outlier_mask] += rng.choice([-1.0, 1.0], size=np.sum(outlier_mask)) * rng.uniform(
      14.0, 26.0, size=np.sum(outlier_mask)
  )

  gps_x[dropout_mask] = np.nan
  gps_y[dropout_mask] = np.nan

  return pd.DataFrame({
      "t": t_arr,
      "true_x": true_x,
      "true_y": true_y,
      "true_v": true_v,
      "true_theta": true_theta,
      "imu_v": imu_v,
      "imu_omega": imu_omega,
      "dr_x": dr_x,
      "dr_y": dr_y,
      "gps_x": gps_x,
      "gps_y": gps_y,
      "is_dropout": dropout_mask,
      "is_outlier": outlier_mask,
  })
