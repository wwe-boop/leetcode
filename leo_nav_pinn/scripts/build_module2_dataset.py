"""
Build Module 2 (Continuity/Outage Compensation) training dataset.

This script constructs sequences with:
- IMU stream (acc, gyro)
- INS-only PVA propagated from IMU (predict-only, no GNSS updates)
- Reference PVA (ground truth from generator)
- Targets: delta PVA = reference − INS-only (pos, vel, small-angle attitude)
- Outage masks and auxiliary features (e.g., PDOP)

Outputs
- Packed per-sample arrays (stacked across trajectories) in NPZ
- Optional windowed dataset (for sequence models) in NPZ

Notes
- Uses ImprovedDataGenerator to synthesize trajectories (ECEF meters, 1Hz GNSS/IMU here).
- Assumes body ≈ navigation alignment; gravity handled as in generator (acc includes +9.81 on z),
  so a_n = acc + [0,0,-9.81].
"""

from __future__ import annotations

import sys
from pathlib import Path
import argparse
import json
import numpy as np

# Make `src` importable when running from this file location
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def _load_improved_generator_by_path() -> object | None:
    """Try to import ImprovedDataGenerator directly from its file to avoid
    triggering utils/__init__.py (which requires torch). Returns class or None.
    """
    try:
        import importlib.util
        mod_path = project_root / 'src' / 'utils' / 'improved_data_generator.py'
        spec = importlib.util.spec_from_file_location('improved_data_generator', str(mod_path))
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # type: ignore[attr-defined]
        return getattr(module, 'ImprovedDataGenerator', None)
    except Exception:
        return None


ImprovedDataGenerator = _load_improved_generator_by_path()


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q) + 1e-12
    return q / n


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float64)


def quat_from_omega_dt(omega: np.ndarray, dt: float) -> np.ndarray:
    """Integrate angular rate over dt to get delta quaternion."""
    norm_w = float(np.linalg.norm(omega))
    if norm_w < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    half = 0.5 * norm_w * dt
    s, c = np.sin(half), np.cos(half)
    axis = omega / norm_w
    return np.array([c, *(s * axis)], dtype=np.float64)


def quat_to_dcm(q: np.ndarray) -> np.ndarray:
    q = quat_normalize(q)
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def propagate_ins_only(time: np.ndarray,
                       imu: np.ndarray,           # [T,6] acc (m/s^2), gyro (rad/s)
                       x0_pos: np.ndarray,        # [3]
                       x0_vel: np.ndarray,        # [3]
                       q0: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict-only INS propagation in ECEF/navigation frame.

    Assumptions:
    - Body ≈ navigation alignment (generator uses identity attitudes),
      but we still integrate quaternion from gyro to accumulate drift.
    - Accel includes +9.81 on z (generator); thus a_n = acc + [0,0,-9.81].
    """
    T = time.shape[0]
    pos = np.zeros((T, 3), dtype=np.float64)
    vel = np.zeros((T, 3), dtype=np.float64)
    quat = np.zeros((T, 4), dtype=np.float64)

    pos[0] = x0_pos.astype(np.float64)
    vel[0] = x0_vel.astype(np.float64)
    quat[0] = quat_normalize(q0 if q0 is not None else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))

    g = np.array([0.0, 0.0, -9.81], dtype=np.float64)

    for t in range(1, T):
        dt = float(max(1e-6, time[t] - time[t-1]))
        acc_m = imu[t, 0:3].astype(np.float64)
        gyro = imu[t, 3:6].astype(np.float64)

        # Orientation update
        dq = quat_from_omega_dt(gyro, dt)
        q_prev = quat[t-1]
        q_new = quat_multiply(q_prev, dq)
        q_new = quat_normalize(q_new)

        # Acceleration in navigation: a_n = C_b^n * f_b + g
        # With body≈nav, we still honor the quaternion for drift
        Cbn = quat_to_dcm(q_new)
        a_n = Cbn @ acc_m + g
        a_n = np.clip(a_n, -50.0, 50.0)

        v_new = vel[t-1] + a_n * dt
        v_new = np.clip(v_new, -1000.0, 1000.0)
        p_new = pos[t-1] + vel[t-1] * dt + 0.5 * a_n * (dt ** 2)

        pos[t] = p_new
        vel[t] = v_new
        quat[t] = q_new

    return pos, vel, quat


def quaternion_error_small_angle(q_true: np.ndarray, q_est: np.ndarray) -> np.ndarray:
    """Return small-angle attitude error vector from q_est to q_true.
    Uses q_err = q_true ⊗ conj(q_est); for small angles, 2*vector part ~ angle.
    """
    w, x, y, z = q_est
    q_conj = np.array([w, -x, -y, -z], dtype=np.float64)
    q_err = quat_multiply(q_true, q_conj)
    q_err = quat_normalize(q_err)
    # Small-angle approx: error vector ~ 2 * v
    return 2.0 * q_err[1:4]


def build_outage_mask(time: np.ndarray,
                      min_outages: int = 1,
                      max_outages: int = 2,
                      min_dur: float = 30.0,
                      max_dur: float = 60.0,
                      seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    T = time.shape[0]
    mask = np.ones((T,), dtype=bool)  # True = available; False = outage
    if T <= 2:
        return mask

    n_out = int(rng.integers(min_outages, max_outages + 1))
    t0 = float(time[0])
    tN = float(time[-1])
    for _ in range(n_out):
        dur = float(rng.uniform(min_dur, max_dur))
        # pick start ensuring segment fits
        start = float(rng.uniform(t0, max(t0, tN - dur)))
        end = start + dur
        # apply
        mask = mask & ~((time >= start) & (time <= end)) == False  # keep structure
        # Actually set False for outage range
        mask[(time >= start) & (time <= end)] = False
    return mask


def compute_pdop_per_time(user_pos: np.ndarray, sat_pos_seq: np.ndarray) -> np.ndarray:
    """Compute PDOP per timestep using linearized geometry at true user position.
    user_pos: [T,3], sat_pos_seq: [T,S,3]
    """
    T, S, _ = sat_pos_seq.shape
    pdop = np.zeros((T,), dtype=np.float32)
    for t in range(T):
        s = sat_pos_seq[t]
        x = user_pos[t]
        ranges = np.linalg.norm(s - x[None, :], axis=1) + 1e-9
        u = (x[None, :] - s) / ranges[:, None]  # LOS from sat to user
        H = np.hstack([u, np.ones((S, 1))])
        try:
            Q = np.linalg.inv(H.T @ H)
            pdop[t] = float(np.sqrt(np.trace(Q[0:3, 0:3])))
        except np.linalg.LinAlgError:
            pdop[t] = 100.0
    # Clamp to reasonable range
    return np.clip(pdop, 0.1, 100.0)


def window_stack(arrs: list[np.ndarray], window: int, stride: int) -> list[np.ndarray]:
    """Stack 1D-time arrays into windows with given stride.
    arrs: list of [T,...] arrays -> returns list of [Nw, W, ...]
    """
    T = arrs[0].shape[0]
    idx = list(range(0, max(1, T - window + 1), stride))
    out_list = []
    for a in arrs:
        chunks = [a[i:i+window] for i in idx if i+window <= T]
        if not chunks:
            # fall back to single chunk with padding if needed
            pad = window - T
            if pad > 0:
                pad_shape = (pad,) + a.shape[1:]
                pad_vals = np.repeat(a[-1:...], pad, axis=0)
                chunks = [np.concatenate([a, pad_vals], axis=0)]
            else:
                chunks = [a[:window]]
        out_list.append(np.stack(chunks, axis=0))
    return out_list


def main():
    parser = argparse.ArgumentParser(description="Build Module 2 training dataset")
    parser.add_argument('--out_dir', type=str, default='data/module2', help='Output directory')
    parser.add_argument('--num_per_scale', type=int, default=8, help='Trajectories per scale')
    parser.add_argument('--scales', type=int, nargs='+', default=[200, 1000, 3000], help='Spatial scales (m)')
    parser.add_argument('--duration', type=int, default=180, help='Duration per trajectory (s)')
    parser.add_argument('--min_outages', type=int, default=1)
    parser.add_argument('--max_outages', type=int, default=2)
    parser.add_argument('--outage_min', type=float, default=20.0)
    parser.add_argument('--outage_max', type=float, default=60.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--window', type=int, default=0, help='If >0, also dump windowed dataset with this length')
    parser.add_argument('--stride', type=int, default=8)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Generate base trajectories (ECEF, raw units)
    if ImprovedDataGenerator is not None:
        gen = ImprovedDataGenerator()
        train = gen.generate_multi_scale_training_data(
            num_trajectories_per_scale=args.num_per_scale,
            scales=args.scales,
            duration=args.duration,
            min_satellites=6,
        )
    else:
        # Minimal fallback generator (no satellites -> PDOP=1)
        rng = np.random.default_rng(args.seed)
        trajectories = []
        for scale in args.scales:
            for _ in range(args.num_per_scale):
                dt = 1.0
                T = int(max(2, args.duration / dt))
                time_gnss = np.arange(0, T*dt, dt)
                # start at random ECEF position of Earth surface approx
                lat0 = np.deg2rad(rng.uniform(-60, 60))
                lon0 = np.deg2rad(rng.uniform(-180, 180))
                R = 6371000.0
                alt0 = rng.uniform(10.0, 1000.0)
                x0 = (R+alt0) * np.cos(lat0) * np.cos(lon0)
                y0 = (R+alt0) * np.cos(lat0) * np.sin(lon0)
                z0 = (R+alt0) * np.sin(lat0)
                positions = np.zeros((T, 3))
                positions[0] = np.array([x0, y0, z0])
                vel = rng.normal(0.0, 5.0, size=(3,))
                for t in range(1, T):
                    acc = rng.normal(0.0, 1.0, size=(3,))
                    vel = vel + acc * dt
                    speed = np.linalg.norm(vel)
                    if speed > 30.0:
                        vel = vel / speed * 30.0
                    positions[t] = positions[t-1] + vel * dt
                velocities = np.gradient(positions, dt, axis=0)
                # IMU: a + gravity on z
                acc = np.gradient(velocities, dt, axis=0)
                acc[:, 2] += 9.81
                gyro = rng.normal(0.0, 0.01, size=(T, 3))
                imu = np.hstack([acc, gyro])
                trajectories.append({
                    'time_gnss': time_gnss,
                    'positions': positions,
                    'velocities': velocities,
                    'imu_data': imu,
                    # fallback: no satellites
                })
        train = {'trajectories': trajectories}

    # 2) Loop trajectories and build per-timestep arrays
    all_time = []
    all_imu = []
    all_truth_pos = []
    all_truth_vel = []
    all_truth_quat = []
    all_ins_pos = []
    all_ins_vel = []
    all_ins_quat = []
    all_delta_pos = []
    all_delta_vel = []
    all_delta_att = []
    all_outage = []
    all_pdop = []
    traj_offsets = []

    offset = 0
    for idx, traj in enumerate(train['trajectories']):
        time = traj['time_gnss'].astype(np.float64)
        imu = traj['imu_data'].astype(np.float64)  # [T,6]
        pos_true = traj['positions'].astype(np.float64)
        vel_true = traj['velocities'].astype(np.float64)
        # generator sets identity quats
        quat_true = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (len(time), 1))

        # Outage mask
        mask = build_outage_mask(time,
                                 min_outages=args.min_outages,
                                 max_outages=args.max_outages,
                                 min_dur=args.outage_min,
                                 max_dur=args.outage_max,
                                 seed=args.seed + idx)

        # INS-only (predict) with small init noise
        init_pos = pos_true[0] + np.random.randn(3) * 5.0
        init_vel = vel_true[0] + np.random.randn(3) * 0.5
        init_q = quat_true[0] + np.array([0.0, *(np.random.randn(3) * 1e-2)])
        pos_ins, vel_ins, quat_ins = propagate_ins_only(time, imu, init_pos, init_vel, init_q)

        # Targets (delta)
        dpos = (pos_true - pos_ins).astype(np.float64)
        dvel = (vel_true - vel_ins).astype(np.float64)
        datt = np.stack([quaternion_error_small_angle(qt, qe) for qt, qe in zip(quat_true, quat_ins)], axis=0)

        # PDOP using sat positions
        if 'sat_positions_seq' in traj:
            pdop = compute_pdop_per_time(pos_true, traj['sat_positions_seq'].astype(np.float64))
        else:
            pdop = np.ones((len(time),), dtype=np.float32)

        # Accumulate
        nT = len(time)
        all_time.append(time)
        all_imu.append(imu)
        all_truth_pos.append(pos_true)
        all_truth_vel.append(vel_true)
        all_truth_quat.append(quat_true)
        all_ins_pos.append(pos_ins)
        all_ins_vel.append(vel_ins)
        all_ins_quat.append(quat_ins)
        all_delta_pos.append(dpos)
        all_delta_vel.append(dvel)
        all_delta_att.append(datt)
        all_outage.append(mask.astype(np.bool_))
        all_pdop.append(pdop)
        traj_offsets.append({'traj_index': idx, 'start': offset, 'end': offset + nT})
        offset += nT

    # Stack
    time_arr = np.concatenate(all_time, axis=0)
    imu_arr = np.concatenate(all_imu, axis=0)
    truth_pos_arr = np.concatenate(all_truth_pos, axis=0)
    truth_vel_arr = np.concatenate(all_truth_vel, axis=0)
    truth_quat_arr = np.concatenate(all_truth_quat, axis=0)
    ins_pos_arr = np.concatenate(all_ins_pos, axis=0)
    ins_vel_arr = np.concatenate(all_ins_vel, axis=0)
    ins_quat_arr = np.concatenate(all_ins_quat, axis=0)
    delta_pos_arr = np.concatenate(all_delta_pos, axis=0)
    delta_vel_arr = np.concatenate(all_delta_vel, axis=0)
    delta_att_arr = np.concatenate(all_delta_att, axis=0)
    outage_arr = np.concatenate(all_outage, axis=0)
    pdop_arr = np.concatenate(all_pdop, axis=0)

    # Save packed dataset
    np.savez_compressed(
        out_dir / 'module2_all.npz',
        time=time_arr,
        imu=imu_arr,
        truth_pos=truth_pos_arr,
        truth_vel=truth_vel_arr,
        truth_quat=truth_quat_arr,
        ins_pos=ins_pos_arr,
        ins_vel=ins_vel_arr,
        ins_quat=ins_quat_arr,
        delta_pos=delta_pos_arr,
        delta_vel=delta_vel_arr,
        delta_att=delta_att_arr,
        outage_mask=outage_arr,
        pdop=pdop_arr,
    )

    meta = {
        'num_traj': len(train['trajectories']),
        'duration_s': args.duration,
        'scales': args.scales,
        'min_outages': args.min_outages,
        'max_outages': args.max_outages,
        'outage_min': args.outage_min,
        'outage_max': args.outage_max,
        'traj_offsets': traj_offsets,
    }
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2))

    # Optional windowed dump
    if args.window and args.window > 0:
        W = int(args.window)
        S = int(args.stride)
        arr_list = [
            time_arr.reshape(-1, 1), imu_arr, ins_pos_arr, ins_vel_arr, ins_quat_arr,
            delta_pos_arr, delta_vel_arr, delta_att_arr, outage_arr.reshape(-1, 1), pdop_arr.reshape(-1, 1)
        ]
        w_time, w_imu, w_ins_pos, w_ins_vel, w_ins_quat, \
        w_dpos, w_dvel, w_datt, w_outage, w_pdop = window_stack(arr_list, W, S)

        np.savez_compressed(
            out_dir / f'module2_windows_W{W}_S{S}.npz',
            time=w_time,
            imu=w_imu,
            ins_pos=w_ins_pos,
            ins_vel=w_ins_vel,
            ins_quat=w_ins_quat,
            delta_pos=w_dpos,
            delta_vel=w_dvel,
            delta_att=w_datt,
            outage_mask=w_outage.astype(bool),
            pdop=w_pdop,
        )

    print(f"\n✓ Module 2 dataset saved to: {out_dir}")


if __name__ == '__main__':
    main()
