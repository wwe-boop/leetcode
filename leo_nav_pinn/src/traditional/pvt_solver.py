"""
简化的GNSS位置解算（WLS）
支持接收机钟差估计与Sagnac改正（简化）。
"""

from typing import Tuple, Optional
import numpy as np

C_LIGHT = 299792458.0
OMEGA_E = 7.2921159e-5


def sagnac_correction(r_sat: np.ndarray, r_user: np.ndarray) -> float:
    """简化Sagnac改正（米）

    Args:
        r_sat: 卫星ECEF位置 [3]
        r_user: 用户ECEF位置 [3]
    Returns:
        sagnac: 标量（米）
    """
    return (OMEGA_E / C_LIGHT) * (r_sat[0] * r_user[1] - r_sat[1] * r_user[0])


def solve_wls(pseudoranges: np.ndarray,
              sat_positions: np.ndarray,
              init_pos: np.ndarray,
              max_iter: int = 10,
              tol: float = 1e-4,
              damping: float = 1e-2,
              use_sagnac: bool = False,
              step_clip_m: float = 1000.0) -> Tuple[np.ndarray, float, int]:
    """加权最小二乘解算用户位置与钟差

    Args:
        pseudoranges: 伪距观测 [N]
        sat_positions: 卫星ECEF位置 [N, 3]
        init_pos: 初始猜测位置 [3]
        max_iter: 最大迭代次数
        tol: 收敛阈值（米）
    Returns:
        (est_pos[3], clock_bias_m, iterations)
    """
    x = init_pos.astype(float).copy()
    cb = 0.0  # 钟差（以米表示）

    N = sat_positions.shape[0]
    if N < 4:
        return x, cb, 0

    W = np.eye(N)  # 简单等权；可按仰角/SNR加权

    for it in range(max_iter):
        H = np.zeros((N, 4))
        v = np.zeros(N)

        for i in range(N):
            rsi = sat_positions[i]
            rho_geom = np.linalg.norm(rsi - x)
            if rho_geom < 1e-6:
                return x, cb, it
            # 模型伪距：几何 + 钟差 (+ 可选Sagnac)
            sag = sagnac_correction(rsi, x) if use_sagnac else 0.0
            rho_model = rho_geom + cb + sag

            # 残差
            v[i] = pseudoranges[i] - rho_model

            # 设计矩阵
            # h(x) = ||r_sat - x|| + cb -> ∂h/∂x = (x - r_sat)/ρ
            los = (x - rsi) / rho_geom
            H[i, 0:3] = los
            H[i, 3] = 1.0

        # 正规方程
        # dx = (H^T W H)^-1 H^T W v
        try:
            Nmat = H.T @ W @ H
            # Levenberg-Marquardt 阻尼
            Nmat += np.eye(4) * damping
            rhs = H.T @ W @ v
            dx = np.linalg.solve(Nmat, rhs)
        except np.linalg.LinAlgError:
            # 奇异，退化
            break

        # 步长裁剪，防止发散
        step_pos = dx[0:3]
        step_norm = np.linalg.norm(step_pos)
        if step_norm > step_clip_m and step_norm > 0:
            step_pos = step_pos * (step_clip_m / step_norm)
        x += step_pos
        cb += float(np.clip(dx[3], -step_clip_m, step_clip_m))

        if np.linalg.norm(dx[0:3]) < tol and abs(dx[3]) < tol:
            return x, cb, it + 1

    return x, cb, max_iter
