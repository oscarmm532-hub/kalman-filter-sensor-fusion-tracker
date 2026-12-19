import os
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from ekf_fusion_engine import run_ekf_fusion
from sensor_simulator import generate_sensor_fusion_trajectory

st.set_page_config(
    page_title="EKF Multi-Sensor Fusion Tracker", page_icon="🛰️", layout="wide"
)

st.title("🛰️ Extended Kalman Filter (EKF) Multi-Sensor Fusion Tracker")
st.markdown(
    "Real-time state estimation engine built with **Python**, **NumPy**, **Pandas**,"
    " **Matplotlib**, and **Streamlit** fusing noisy **GPS fixes** with drifting **IMU/odometry**"
    " via analytical Jacobians, gyro-bias estimation, and **Mahalanobis ($\\chi^2$) outlier gating**."
)

with st.sidebar:
  st.header("Sensor Noise & EKF Controls")
  gps_std = st.slider("GPS Measurement Noise σ (m)", 1.0, 6.0, 3.2, 0.2)
  imu_drift = st.slider("IMU Gyro Bias Drift (rad/s)", 0.0, 0.04, 0.015, 0.005)
  dropout_rate = st.slider("GPS Dropout Rate (%)", 0, 50, 22, 2) / 100.0
  outlier_rate = st.slider("GPS Multipath Outlier Rate (%)", 0, 15, 5, 1) / 100.0
  maha_thresh = st.slider("Mahalanobis χ² Gate Threshold", 4.0, 18.0, 9.21, 0.5)

df_raw = generate_sensor_fusion_trajectory(
    n_steps=260,
    dt=0.25,
    gps_noise_std=gps_std,
    imu_yaw_drift=imu_drift,
    gps_dropout_rate=dropout_rate,
    outlier_rate=outlier_rate,
    seed=42,
)
res = run_ekf_fusion(
    df_raw, dt=0.25, gps_noise_std=gps_std, mahalanobis_threshold=maha_thresh
)
out_df = res["df"]

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "EKF Fused RMSE (m)",
    f"{res['ekf_rmse']:.2f} m",
    delta=f"-{res['rmse_reduction_vs_gps_pct']:.1f}% vs Raw GPS",
)
m2.metric("Raw GPS RMSE (m)", f"{res['gps_rmse']:.2f} m")
m3.metric("IMU Dead-Reckoning RMSE", f"{res['dr_rmse']:.2f} m")
m4.metric(
    "Outliers Rejected (χ² Gate)",
    f"{res['rejected_outliers']} / {res['total_gps_obs']}",
    delta=f"Est. Bias: {res['final_estimated_bias']:+.4f} rad/s",
)

col_traj, col_err = st.columns([1.2, 1.0])

with col_traj:
  st.subheader("1. 2D Fused Trajectory & 95% Covariance Ellipses")
  fig1, ax1 = plt.subplots(figsize=(6.8, 4.6), dpi=150)
  ax1.plot(out_df["true_x"], out_df["true_y"], color="#111827", linewidth=2.2, label="Ground Truth")
  ax1.plot(
      out_df["dr_x"],
      out_df["dr_y"],
      color="#f59e0b",
      linestyle="--",
      linewidth=1.5,
      alpha=0.85,
      label="IMU Dead-Reckoning (Drifting)",
  )
  accepted = out_df[out_df["gps_accepted"]]
  rejected = out_df[out_df["maha_d2"].notna() & (~out_df["gps_accepted"])]
  ax1.scatter(accepted["gps_x"], accepted["gps_y"], s=14, color="#3b82f6", alpha=0.45, label="Accepted GPS")
  if len(rejected):
    ax1.scatter(
        rejected["gps_x"],
        rejected["gps_y"],
        s=36,
        marker="x",
        color="#dc2626",
        label="Rejected Outliers (χ²)",
    )
  ax1.plot(out_df["ekf_x"], out_df["ekf_y"], color="#10b981", linewidth=2.3, label="EKF Fused Estimate")

  # Elipses de covarianza al 95% (chi2 = 5.991) cada 30 pasos
  for idx in range(15, len(out_df), 30):
    cov = res["pos_covs"][idx]
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2.0 * np.sqrt(5.991 * np.maximum(vals, 1e-6))
    ell = Ellipse(
        xy=(out_df["ekf_x"].iloc[idx], out_df["ekf_y"].iloc[idx]),
        width=width,
        height=height,
        angle=theta,
        edgecolor="#059669",
        facecolor="#10b981",
        alpha=0.14,
        linewidth=1.0,
    )
    ax1.add_patch(ell)

  ax1.set_xlabel("X Position (m)")
  ax1.set_ylabel("Y Position (m)")
  ax1.set_title("GPS + IMU Sensor Fusion with Uncertainty Ellipses", fontsize=10.5, fontweight="bold")
  ax1.grid(True, linestyle="--", alpha=0.35)
  ax1.axis("equal")
  ax1.legend(fontsize=7.8, loc="best")
  plt.tight_layout()
  st.pyplot(fig1)

with col_err:
  st.subheader("2. Localization Error Over Time (m)")
  fig2, ax2 = plt.subplots(figsize=(6.0, 4.6), dpi=150)
  ax2.plot(out_df["t"], out_df["dr_err"], color="#f59e0b", alpha=0.85, linewidth=1.6, label="IMU Dead-Reckoning")
  ax2.scatter(
      out_df["t"], out_df["gps_err"], s=12, color="#3b82f6", alpha=0.45, label="Raw GPS Error"
  )
  ax2.plot(out_df["t"], out_df["ekf_err"], color="#10b981", linewidth=2.2, label="EKF Fused Error")
  ax2.set_xlabel("Time (s)")
  ax2.set_ylabel("Euclidean Position Error (m)")
  ax2.set_title("Drift Suppression & Outlier Resilience", fontsize=10.5, fontweight="bold")
  ax2.grid(True, linestyle="--", alpha=0.35)
  ax2.legend(fontsize=8.3, loc="upper left")
  plt.tight_layout()
  st.pyplot(fig2)

st.divider()

col_bias, col_maha = st.columns([1.0, 1.0])

with col_bias:
  st.subheader("3. Online Gyroscope Bias Estimation")
  fig3, ax3 = plt.subplots(figsize=(6.0, 3.3), dpi=150)
  ax3.plot(out_df["t"], out_df["est_gyro_bias"], color="#7c3aed", linewidth=2.1, label="Estimated Bias b̂_ω")
  ax3.axhline(imu_drift, color="#111827", linestyle="--", linewidth=1.5, label=f"True Drift ({imu_drift:.3f} rad/s)")
  ax3.set_xlabel("Time (s)")
  ax3.set_ylabel("Bias (rad/s)")
  ax3.grid(True, linestyle="--", alpha=0.35)
  ax3.legend(fontsize=8.3)
  plt.tight_layout()
  st.pyplot(fig3)

with col_maha:
  st.subheader("4. Mahalanobis Innovation Distance (d²)")
  obs_maha = out_df.dropna(subset=["maha_d2"])
  fig4, ax4 = plt.subplots(figsize=(6.0, 3.3), dpi=150)
  ax4.scatter(
      obs_maha["t"],
      np.minimum(obs_maha["maha_d2"], maha_thresh * 3.0),
      c=np.where(obs_maha["gps_accepted"], "#10b981", "#dc2626"),
      s=18,
      alpha=0.75,
  )
  ax4.axhline(
      maha_thresh,
      color="#dc2626",
      linestyle="--",
      linewidth=1.6,
      label=f"Rejection Gate χ² = {maha_thresh:.2f}",
  )
  ax4.set_xlabel("Time (s)")
  ax4.set_ylabel("Mahalanobis d² (capped)")
  ax4.grid(True, linestyle="--", alpha=0.35)
  ax4.legend(fontsize=8.3)
  plt.tight_layout()
  st.pyplot(fig4)
