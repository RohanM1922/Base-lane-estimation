import numpy as np
import pandas as pd

FEATURES_CSV = r"features_dataset.csv"
OUTPUT_CSV   = r"teacher_labelsv3.csv"

BASE = 0
NOT_BASE = 1
UNKNOWN = 2
LBL = {0: "BASE", 1: "NOT_BASE", 2: "UNKNOWN"}

def safe_np(s, n=None):
    if isinstance(s, (int, float)):
        return np.full(n, s, dtype=float)
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)

def median_dt(t):
    d = np.diff(t[np.isfinite(t)])
    d = d[d > 0]
    return float(np.median(d)) if len(d) else 0.02

def roll_mean(x, win_n):
    return pd.Series(x).rolling(win_n, min_periods=max(3, win_n//3)).mean().to_numpy(dtype=float)

def softmax(scores, temp=0.7):
    z = scores / max(temp, 1e-6)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    s = np.sum(e, axis=1, keepdims=True)
    s[s == 0] = 1.0
    return e / s

def main():
    df = pd.read_csv(FEATURES_CSV).sort_values("time").reset_index(drop=True)
    N = len(df)

    t = safe_np(df["time"])
    dt = median_dt(t)

    win_s = 0.6
    win_n = max(5, int(round(win_s / max(dt, 1e-6))))

    lane_exists = safe_np(df["mpc_base_lane_exists_score"])
    edge_close = safe_np(df["mpc_base_edge_close_score"])
    lsf_ratio = safe_np(df.get("lsf_base_edge_ratio", np.nan), N)

    conflict = pd.to_numeric(df.get("mpc_conflict_close", 0), errors="coerce").fillna(0).astype(int).to_numpy()
    opf_right = pd.to_numeric(df.get("opf_right_adj_vehicle", 0), errors="coerce").fillna(0).astype(int).to_numpy()

    is_transition = pd.to_numeric(df.get("is_transition", 0), errors="coerce").fillna(0).astype(int).to_numpy()
    is_warmup = pd.to_numeric(df.get("is_warmup", 0), errors="coerce").fillna(0).astype(int).to_numpy() if "is_warmup" in df.columns else (t < 1.0).astype(int)

    tmax = np.nanmax(t[np.isfinite(t)]) if np.isfinite(t).any() else 0.0
    is_cooldown = ((tmax - t) < 1.0).astype(int)
    clamp = (is_transition == 1) | (is_warmup == 1) | (is_cooldown == 1)

    exit_ctx = pd.to_numeric(df.get("exit_context", 0), errors="coerce").fillna(0).astype(int).to_numpy()
    aux_open = pd.to_numeric(df.get("aux_lane_open", 0), errors="coerce").fillna(0).astype(int).to_numpy()
    exit_lane_state = pd.to_numeric(df.get("exit_lane_state", 0), errors="coerce").fillna(0).astype(int).to_numpy()

    # smooth evidence
    lane_sm = roll_mean(lane_exists, win_n)
    edge_sm = roll_mean(edge_close, win_n)
    ratio_sm = roll_mean(lsf_ratio, win_n)
    conflict_sm = roll_mean(conflict.astype(float), win_n)

    lane0 = np.nan_to_num(lane_sm, nan=0.0)
    edge0 = np.nan_to_num(edge_sm, nan=0.0)
    ratio0 = np.nan_to_num(ratio_sm, nan=10.0)

    base_ratio = np.clip((2.2 - ratio0) / 0.6, 0, 1)
    nb_ratio   = np.clip((ratio0 - 2.0) / 0.7, 0, 1)

    # ===== exit-aware weights =====
    # When aux lane is open, lane_exists shouldn't push NOT_BASE strongly,
    # and also shouldn't penalize BASE strongly.
    nb_lane_w = 1.15 * (1.0 - 0.75 * aux_open)
    base_lane_pen = 0.95 * (1.0 - 0.80 * aux_open)

    base_score = 1.20*edge0 + 0.70*base_ratio - base_lane_pen*lane0 - 0.35*opf_right
    nb_score   = nb_lane_w*lane0 + 0.70*nb_ratio - 1.00*edge0 + 0.35*opf_right

    low_evid = (edge0 < 0.30) & (lane0 < 0.30)
    unk_score = 2.6*clamp.astype(float) + 1.0*(conflict_sm > 0.6).astype(float) + 0.5*low_evid.astype(float)

    probs = softmax(np.vstack([base_score, nb_score, unk_score]).T, temp=0.7)
    probs[clamp, :] = np.array([0.015, 0.015, 0.97])

    label_raw = np.argmax(probs, axis=1).astype(int)

    # ===== look-ahead commitment for "exit taken" =====
    # If exit_lane_state persists for most of the next 2s => exit taken.
    future_s = 2.0
    future_n = max(1, int(round(future_s / max(dt, 1e-6))))
    s = pd.Series(exit_lane_state.astype(float))
    exit_lane_commit = (
        s.rolling(window=future_n, min_periods=future_n).mean()
         .shift(-(future_n-1))
         .fillna(0.0)
         .to_numpy() >= 0.80
    ).astype(int)

    exit_taken = ((exit_ctx == 1) & (exit_lane_commit == 1)).astype(int)

    # ===== hysteresis smoother =====
    min_to_nb_s = 0.35
    min_to_b_s  = 0.80
    min_to_nb_n = max(1, int(round(min_to_nb_s / max(dt, 1e-6))))
    min_to_b_n  = max(1, int(round(min_to_b_s  / max(dt, 1e-6))))

    pB = probs[:, 0]
    pN = probs[:, 1]
    sm = np.full(N, UNKNOWN, dtype=int)

    state = UNKNOWN
    cnt_nb = 0
    cnt_b = 0

    for i in range(N):
        if clamp[i]:
            state = UNKNOWN
            cnt_nb = 0
            cnt_b = 0
            sm[i] = state
            continue

        # force NOT_BASE if exit taken
        if exit_taken[i] == 1:
            state = NOT_BASE
            cnt_nb = 0
            cnt_b = 0
            sm[i] = state
            continue

        if state == UNKNOWN:
            # in exit context + aux open: don't jump to NOT_BASE unless very strong
            nb_thr = 0.75 if aux_open[i] == 0 else 0.90
            if pN[i] >= nb_thr:
                state = NOT_BASE
            elif pB[i] >= 0.75:
                state = BASE
            sm[i] = state
            continue

        if state == BASE:
            nb_thr = 0.72 if aux_open[i] == 0 else 0.88
            if pN[i] >= nb_thr:
                cnt_nb += 1
            else:
                cnt_nb = 0
            if cnt_nb >= min_to_nb_n:
                state = NOT_BASE
                cnt_nb = 0
            sm[i] = state
            continue

        if state == NOT_BASE:
            if pB[i] >= 0.82:
                cnt_b += 1
            else:
                cnt_b = 0
            if cnt_b >= min_to_b_n:
                state = BASE
                cnt_b = 0
            sm[i] = state
            continue

    out = pd.DataFrame({
        "time": df["time"],
        "prob_BASE": probs[:, 0],
        "prob_NOT_BASE": probs[:, 1],
        "prob_UNKNOWN": probs[:, 2],
        "label_raw": [LBL[x] for x in label_raw],
        "label_sm":  [LBL[x] for x in sm],
        "exit_context": exit_ctx,
        "aux_lane_open": aux_open,
        "exit_lane_state": exit_lane_state,
        "exit_lane_commit": exit_lane_commit,
        "exit_taken": exit_taken,
        "is_transition": is_transition,
        "is_warmup": is_warmup,
        "is_cooldown": is_cooldown,
    })
    out.to_csv(OUTPUT_CSV, index=False)

    def counts(arr):
        u, c = np.unique(arr, return_counts=True)
        return {LBL[int(ui)]: int(ci) for ui, ci in zip(u, c)}

    print(f"[OK] Wrote teacher labels: {OUTPUT_CSV}")
    print(f"[INFO] Frames={N} dt~{dt:.3f}s win_n={win_n}")
    print(f"[INFO] Raw counts: {counts(label_raw)}")
    print(f"[INFO] Smoothed counts: {counts(sm)}")
    print(f"[INFO] exit_context frames: {int(exit_ctx.sum())}, exit_taken frames: {int(exit_taken.sum())}")

if __name__ == "__main__":
    main()
