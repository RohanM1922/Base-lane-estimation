from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

INPUT_UNIFIED_CSV = "unified_dataset.csv"
OUTPUT_FEATURES_CSV = "features_dataset.csv"

# ==== enums (from your topology) ====
LANE_CLASS = {
    "EL_LT": 1, "EL_RT": 2, "FL_LT": 3, "FL_RT": 4, "SL_LT": 5, "SL_RT": 6, "TL_LT": 7, "TL_RT": 8,
    "GUARD": 9, "CONC_BAR": 10, "CURB_OVER": 11, "CURB_NO": 12, "ROAD_BORDER": 13, "HEDGE": 14,
    "REFL_POST": 16, "RB_LT": 19, "RB_RT": 20, "UNKNOWN": 21, "SNA": 31,
}
MARK_SNA = 7
DTCT_NONE = 0
DTCT_DTCT = 1
DTCT_PRED = 2
DTCT_SNA = 31

LANE_EVENT_IDLE = 0
LANE_EVENT_SNA  = 15
FORK_EVENTS = {1, 2}  # 1=FORK_OPN, 2=FORK_CLS

RIGHT_LANE_CLASSES = {LANE_CLASS["FL_RT"], LANE_CLASS["SL_RT"], LANE_CLASS["TL_RT"]}
LEFT_LANE_CLASSES  = {LANE_CLASS["FL_LT"], LANE_CLASS["SL_LT"], LANE_CLASS["TL_LT"]}

RIGHT_EDGE_CLASSES = {
    LANE_CLASS["RB_RT"], LANE_CLASS["GUARD"], LANE_CLASS["CONC_BAR"], LANE_CLASS["CURB_OVER"], LANE_CLASS["CURB_NO"],
    LANE_CLASS["ROAD_BORDER"], LANE_CLASS["HEDGE"], LANE_CLASS["REFL_POST"],
}
LEFT_EDGE_CLASSES = {
    LANE_CLASS["RB_LT"], LANE_CLASS["GUARD"], LANE_CLASS["CONC_BAR"], LANE_CLASS["CURB_OVER"], LANE_CLASS["CURB_NO"],
    LANE_CLASS["ROAD_BORDER"], LANE_CLASS["HEDGE"], LANE_CLASS["REFL_POST"],
}

EXIT_DIST_M = 900.0  # map-based junction window
EXIT_LATCH_S = 10.0  # perception latch after seeing fork events

def _is_finite(x: float) -> bool:
    return not (math.isnan(x) or math.isinf(x))

def _median_dt(time_s: np.ndarray) -> float:
    if len(time_s) < 3:
        return 0.02
    d = np.diff(time_s)
    d = d[d > 0]
    return float(np.median(d)) if len(d) else 0.02

def _rolling_std(series: pd.Series, win_n: int) -> pd.Series:
    return series.rolling(window=win_n, min_periods=max(3, win_n // 3)).std()

def _rolling_median(series: pd.Series, win_n: int) -> pd.Series:
    return series.rolling(window=win_n, min_periods=max(3, win_n // 3)).median()

def _get_col(df: pd.DataFrame, needle: str) -> Optional[str]:
    if needle in df.columns:
        return needle
    cands = [c for c in df.columns if needle in c]
    return cands[0] if cands else None

def _find_indexed_cols(df: pd.DataFrame, base: str, n: int) -> List[Optional[str]]:
    out: List[Optional[str]] = []
    for k in range(n):
        exact = f"{base}_{k}"
        if exact in df.columns:
            out.append(exact)
            continue
        cands = [c for c in df.columns if (base in c and c.endswith(f"_{k}"))]
        out.append(cands[0] if cands else None)
    return out

def _col_arr(df: pd.DataFrame, c: Optional[str]) -> np.ndarray:
    if c is None:
        return np.full(len(df), np.nan, dtype=float)
    return pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)

def _estimate_conf_scale(arr: np.ndarray) -> float:
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return 1.0
    m = float(np.nanmax(arr))
    if m <= 1.5:
        return 1.0
    if m <= 100.0:
        return 100.0
    if m <= 255.0:
        return 255.0
    return m

def _normalize_conf(v: float, scale: float) -> float:
    if not _is_finite(v) or scale <= 0:
        return float("nan")
    return float(np.clip(v / scale, 0.0, 1.0))

def _ema(prev: float, x: float, alpha: float) -> float:
    if not _is_finite(prev):
        return x
    if not _is_finite(x):
        return prev
    return (1 - alpha) * prev + alpha * x

def infer_base_side(typ_trffc_style: float) -> str:
    # 1 -> RHT => base side right; 2 -> LHT => base side left.
    if not _is_finite(typ_trffc_style):
        return "right"
    v = int(round(typ_trffc_style))
    return "left" if v == 2 else "right"

@dataclass
class BoundaryObs:
    lane_id: int
    dy: float
    cls: int
    conf: float
    mark1: int
    mark2: int
    dtct_state: int
    lane_event: int

@dataclass
class TrackState:
    last_t: float
    dy: float
    cls: int
    conf: float
    mark1: int
    mark2: int
    dtct_state: int
    lane_event: int

class LaneBoundaryTracker:
    def __init__(self, max_gap_s: float = 0.8, alpha: float = 0.35):
        self.max_gap_s = max_gap_s
        self.alpha = alpha
        self.tracks: Dict[int, TrackState] = {}
        self.crossing_event: bool = False

    def step(self, t: float, obs: List[BoundaryObs]) -> bool:
        stale = [lid for lid, st in self.tracks.items() if (t - st.last_t) > self.max_gap_s]
        for lid in stale:
            del self.tracks[lid]

        self.crossing_event = False

        for o in obs:
            if o.lane_id <= 0:
                continue
            if o.lane_id in self.tracks:
                st = self.tracks[o.lane_id]
                # detect sign crossing for dy
                if _is_finite(st.dy) and _is_finite(o.dy):
                    if (st.dy <= -0.30 and o.dy >= 0.30) or (st.dy >= 0.30 and o.dy <= -0.30):
                        if (t - st.last_t) <= self.max_gap_s:
                            self.crossing_event = True

                self.tracks[o.lane_id] = TrackState(
                    last_t=t,
                    dy=_ema(st.dy, o.dy, self.alpha),
                    cls=o.cls,
                    conf=_ema(st.conf, o.conf, self.alpha),
                    mark1=o.mark1,
                    mark2=o.mark2,
                    dtct_state=o.dtct_state,
                    lane_event=o.lane_event,
                )
            else:
                self.tracks[o.lane_id] = TrackState(
                    last_t=t, dy=o.dy, cls=o.cls, conf=o.conf,
                    mark1=o.mark1, mark2=o.mark2,
                    dtct_state=o.dtct_state, lane_event=o.lane_event
                )
        return self.crossing_event

    def recent(self, t: float) -> List[TrackState]:
        return [st for st in self.tracks.values() if (t - st.last_t) <= self.max_gap_s]

def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    time_col = _get_col(df, "time")
    if time_col is None:
        raise ValueError("No 'time' column found in unified dataset.")
    t = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=float)
    dt = _median_dt(t)

    win_sec = 0.8
    win_n = max(5, int(round(win_sec / max(dt, 1e-6))))

    # ARPP
    trffc_col = _get_col(df, "Typ_TrffcStyle_ARPP")
    sensinit_col = _get_col(df, "Typ_SensInit_ARPP")
    dist_junc_col = _get_col(df, "Dist_Junction_ARPP")

    # LSF
    lsf_lane_width_col = _get_col(df, "Width_LaneKF")
    lsf_lane_center_col = _get_col(df, "Dist_Y_LaneCeKF")
    lsf_lanechg_col = _get_col(df, "Id_LaneChg")
    lsf_bndry_cols = _find_indexed_cols(df, "Dist_Y_Ary_Bndry_LSF_S", 2)

    # MPC arrays
    K = 8
    mpc_cls_cols  = _find_indexed_cols(df, "Typ_Ary_ClassLaneBndry_MPC", K)
    mpc_id_cols   = _find_indexed_cols(df, "Id_Ary_Lane_MPC", K)
    mpc_dy_cols   = _find_indexed_cols(df, "Dist_Y_Ary_Lane_MPC", K)
    mpc_cnf_cols  = _find_indexed_cols(df, "Cnf_Ary_Lane_MPC", K)
    mpc_prb_cols  = _find_indexed_cols(df, "Cnf_Ary_PrbltyLane_MPC", K)
    mpc_m1_cols   = _find_indexed_cols(df, "Typ_Ary_1stLaneMark_MPC", K)
    mpc_m2_cols   = _find_indexed_cols(df, "Typ_Ary_2ndLaneMark_MPC", K)
    mpc_dtct_cols = _find_indexed_cols(df, "Typ_Ary_DtctStLane_MPC", K)
    mpc_evt_cols  = _find_indexed_cols(df, "Typ_Ary_LaneEvent_MPC", K)

    vld_mpc_col   = _get_col(df, "VldLaneDataMPC")
    mpc_chgind_col = _get_col(df, "Typ_ChgIndLane_MPC")

    # OPF arrays (optional)
    OP = 10
    opf_id_cols  = _find_indexed_cols(df, "Id_Ary_ObjPath_OPF_S", OP)
    opf_dy_cols  = _find_indexed_cols(df, "Dist_Y_Ary_ObjPath_OPF_S", OP)
    opf_cnf_cols = _find_indexed_cols(df, "Cnf_Ary_ObjPath_OPF_S", OP)

    out = pd.DataFrame({"time": t})

    trffc = pd.to_numeric(df[trffc_col], errors="coerce") if trffc_col else pd.Series(np.nan, index=df.index)
    out["base_side"] = trffc.apply(infer_base_side)

    out["map_valid"] = ((pd.to_numeric(df[sensinit_col], errors="coerce").fillna(0) != 0).astype(int) if sensinit_col else 0)
    out["arpp_dist_junction"] = pd.to_numeric(df[dist_junc_col], errors="coerce") if dist_junc_col else np.nan

    out["lsf_lane_width"] = pd.to_numeric(df[lsf_lane_width_col], errors="coerce") if lsf_lane_width_col else np.nan
    out["lsf_lane_center_y"] = pd.to_numeric(df[lsf_lane_center_col], errors="coerce") if lsf_lane_center_col else np.nan
    out["lsf_lanechg_flag"] = pd.to_numeric(df[lsf_lanechg_col], errors="coerce") if lsf_lanechg_col else np.nan

    left_b  = pd.to_numeric(df[lsf_bndry_cols[0]], errors="coerce") if lsf_bndry_cols[0] else pd.Series(np.nan, index=df.index)
    right_b = pd.to_numeric(df[lsf_bndry_cols[1]], errors="coerce") if lsf_bndry_cols[1] else pd.Series(np.nan, index=df.index)

    out["lsf_bndry_left_y"]  = left_b
    out["lsf_bndry_right_y"] = right_b

    out["lsf_edge_dist_left"]  = left_b.abs()
    out["lsf_edge_dist_right"] = right_b.abs()

    out["lsf_edge_dist_left_med"]  = _rolling_median(out["lsf_edge_dist_left"], win_n)
    out["lsf_edge_dist_right_med"] = _rolling_median(out["lsf_edge_dist_right"], win_n)
    out["lsf_edge_dist_left_std"]  = _rolling_std(out["lsf_edge_dist_left"], win_n)
    out["lsf_edge_dist_right_std"] = _rolling_std(out["lsf_edge_dist_right"], win_n)

    base_is_right = (out["base_side"] == "right").to_numpy()
    out["lsf_base_edge_dist"] = np.where(base_is_right, out["lsf_edge_dist_right"], out["lsf_edge_dist_left"])
    out["lsf_base_edge_dist_med"] = np.where(base_is_right, out["lsf_edge_dist_right_med"], out["lsf_edge_dist_left_med"])
    out["lsf_base_edge_dist_std"] = np.where(base_is_right, out["lsf_edge_dist_right_std"], out["lsf_edge_dist_left_std"])

    out["lsf_lane_width_med"] = _rolling_median(out["lsf_lane_width"], win_n)
    lane_w_med = out["lsf_lane_width_med"].to_numpy(dtype=float)
    edge_med = out["lsf_base_edge_dist_med"].to_numpy(dtype=float)
    out["lsf_base_edge_ratio"] = edge_med / np.where(np.isfinite(lane_w_med) & (lane_w_med > 1.5), lane_w_med, np.nan)

    # ---------------- MPC tracking & scores ----------------
    arr_cls  = [_col_arr(df, c) for c in mpc_cls_cols]
    arr_id   = [_col_arr(df, c) for c in mpc_id_cols]
    arr_dy   = [_col_arr(df, c) for c in mpc_dy_cols]
    arr_cnf  = [_col_arr(df, c) for c in mpc_cnf_cols]
    arr_prb  = [_col_arr(df, c) for c in mpc_prb_cols]
    arr_m1   = [_col_arr(df, c) for c in mpc_m1_cols]
    arr_m2   = [_col_arr(df, c) for c in mpc_m2_cols]
    arr_dtct = [_col_arr(df, c) for c in mpc_dtct_cols]
    arr_evt  = [_col_arr(df, c) for c in mpc_evt_cols]

    chgind = _col_arr(df, mpc_chgind_col) if mpc_chgind_col else np.full(len(df), np.nan, dtype=float)
    vld_mpc = _col_arr(df, vld_mpc_col) if vld_mpc_col else np.ones(len(df), dtype=float)

    def _stack(cols_list: List[Optional[str]]) -> np.ndarray:
        vals = []
        for c in cols_list:
            if c is None:
                continue
            vals.append(pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float))
        return np.concatenate(vals) if vals else np.array([], dtype=float)

    mpc_conf_scale = _estimate_conf_scale(_stack(mpc_cnf_cols + mpc_prb_cols))

    conf_thr = 0.30
    tracker = LaneBoundaryTracker(max_gap_s=0.8, alpha=0.35)

    hl = 0.6
    alpha = 1 - math.exp(-math.log(2) * dt / hl) if dt > 0 else 0.3
    alpha = float(np.clip(alpha, 0.05, 0.5))

    lane_exists_score = np.full(len(df), np.nan, dtype=float)
    edge_any_score    = np.full(len(df), np.nan, dtype=float)
    edge_close_score  = np.full(len(df), np.nan, dtype=float)
    lane_min_absdy    = np.full(len(df), np.nan, dtype=float)

    mpc_num_valid = np.zeros(len(df), dtype=int)
    mpc_cross_evt = np.zeros(len(df), dtype=int)

    # fork-only (base-side)
    mpc_base_fork_event = np.zeros(len(df), dtype=int)

    lane_ema = float("nan")
    edge_any_ema = float("nan")
    edge_close_ema = float("nan")

    for i in range(len(df)):
        ti = float(t[i])

        w = lane_w_med[i]
        if not _is_finite(w) or w < 1.5:
            w = 3.5
        edge_close_thr = 2.0 * w

        base_right = bool(base_is_right[i])
        side_sign = -1.0 if base_right else +1.0
        lane_classes = RIGHT_LANE_CLASSES if base_right else LEFT_LANE_CLASSES
        edge_classes = RIGHT_EDGE_CLASSES if base_right else LEFT_EDGE_CLASSES

        obs: List[BoundaryObs] = []

        if _is_finite(vld_mpc[i]) and int(round(vld_mpc[i])) == 0:
            mpc_num_valid[i] = 0
            tracker.step(ti, [])
            mpc_cross_evt[i] = 0
            continue

        for k in range(K):
            lid = arr_id[k][i]
            cls = arr_cls[k][i]
            dyv = arr_dy[k][i]
            if not _is_finite(lid) or not _is_finite(cls) or not _is_finite(dyv):
                continue
            lid_i = int(round(lid))
            cls_i = int(round(cls))
            if lid_i in (0, 255) or cls_i == LANE_CLASS["SNA"]:
                continue
            if abs(dyv) > 60.0:
                continue

            dtct_state = int(round(arr_dtct[k][i])) if _is_finite(arr_dtct[k][i]) else DTCT_DTCT
            if dtct_state in (DTCT_SNA, DTCT_NONE):
                continue

            cnf_raw = arr_cnf[k][i]
            prb_raw = arr_prb[k][i]
            cnf_n = _normalize_conf(cnf_raw, mpc_conf_scale) if _is_finite(cnf_raw) else float("nan")
            prb_n = _normalize_conf(prb_raw, mpc_conf_scale) if _is_finite(prb_raw) else float("nan")
            conf_n = cnf_n
            if _is_finite(prb_n) and (not _is_finite(conf_n) or prb_n > conf_n):
                conf_n = prb_n
            if not _is_finite(conf_n):
                conf_n = 0.0
            if dtct_state == DTCT_PRED:
                conf_n *= 0.75
            if conf_n < conf_thr:
                continue

            mark1 = int(round(arr_m1[k][i])) if _is_finite(arr_m1[k][i]) else MARK_SNA
            mark2 = int(round(arr_m2[k][i])) if _is_finite(arr_m2[k][i]) else MARK_SNA
            evt   = int(round(arr_evt[k][i])) if _is_finite(arr_evt[k][i]) else LANE_EVENT_IDLE

            obs.append(BoundaryObs(
                lane_id=lid_i, dy=float(dyv), cls=cls_i, conf=float(conf_n),
                mark1=mark1, mark2=mark2, dtct_state=dtct_state, lane_event=evt
            ))

        mpc_num_valid[i] = len(obs)
        crossing = tracker.step(ti, obs)
        mpc_cross_evt[i] = int(bool(crossing))

        tracks = tracker.recent(ti)

        lane_sc = 0.0
        edge_any = 0.0
        edge_close = 0.0
        min_lane = float("nan")
        fork_hit = 0

        for st in tracks:
            # base-side only
            if not _is_finite(st.dy) or (side_sign * st.dy) <= 0:
                continue

            # fork events only (1/2)
            if st.lane_event in FORK_EVENTS:
                fork_hit = 1

            absdy = abs(st.dy)

            if st.cls in lane_classes:
                lane_sc = max(lane_sc, st.conf)
                if not _is_finite(min_lane) or absdy < min_lane:
                    min_lane = absdy

            if st.cls in edge_classes:
                edge_any = max(edge_any, st.conf)
                if absdy <= edge_close_thr:
                    edge_close = max(edge_close, st.conf)

        mpc_base_fork_event[i] = fork_hit
        lane_min_absdy[i] = min_lane

        lane_ema = _ema(lane_ema, lane_sc, alpha)
        edge_any_ema = _ema(edge_any_ema, edge_any, alpha)
        edge_close_ema = _ema(edge_close_ema, edge_close, alpha)

        lane_exists_score[i] = lane_ema
        edge_any_score[i] = edge_any_ema
        edge_close_score[i] = edge_close_ema

    out["mpc_num_valid_boundaries"] = mpc_num_valid
    out["mpc_crossing_event"] = mpc_cross_evt
    out["mpc_chg_ind"] = chgind

    out["mpc_base_fork_event"] = mpc_base_fork_event   

    out["mpc_base_lane_exists_score"] = lane_exists_score
    out["mpc_base_edge_any_score"] = edge_any_score
    out["mpc_base_edge_close_score"] = edge_close_score
    out["mpc_base_lane_min_absdy"] = lane_min_absdy

    # conflict helper
    lane_sc = out["mpc_base_lane_exists_score"].fillna(0).to_numpy()
    edge_cl = out["mpc_base_edge_close_score"].fillna(0).to_numpy()
    out["mpc_conflict_close"] = ((lane_sc >= 0.55) & (edge_cl >= 0.55)).astype(int)

    # ---------------- Transition gating (FIXED: don't use lane events) ----------------
    lsf_lc = out["lsf_lanechg_flag"].to_numpy(dtype=float)
    lsf_lc_delta = np.zeros(len(lsf_lc), dtype=int)
    for i in range(1, len(lsf_lc)):
        if np.isfinite(lsf_lc[i]) and np.isfinite(lsf_lc[i - 1]):
            a, b = int(round(lsf_lc[i - 1])), int(round(lsf_lc[i]))
            if a != 7 and b != 7 and a != b:
                lsf_lc_delta[i] = 1

    mpc_chg = out["mpc_chg_ind"].to_numpy(dtype=float)
    chg_delta = np.zeros(len(mpc_chg), dtype=int)
    for i in range(1, len(mpc_chg)):
        if np.isfinite(mpc_chg[i]) and np.isfinite(mpc_chg[i - 1]):
            if int(round(mpc_chg[i])) != int(round(mpc_chg[i - 1])):
                chg_delta[i] = 1

    mpc_cross = out["mpc_crossing_event"].fillna(0).to_numpy(dtype=int)

    raw_evt = ((lsf_lc_delta != 0) | (chg_delta != 0) | (mpc_cross != 0)).astype(int)

    expand_sec = 0.8
    expand_n = max(1, int(round(expand_sec / max(dt, 1e-6))))
    expanded = raw_evt.copy()
    idxs = np.where(raw_evt == 1)[0]
    for idx in idxs:
        a = max(0, idx - expand_n)
        b = min(len(df), idx + expand_n + 1)
        expanded[a:b] = 1

    out["is_transition_raw"] = raw_evt
    out["is_transition"] = expanded
    out["is_warmup"] = (out["time"] < 1.0).astype(int)

    # ---------------- Lane-change direction (kept) ----------------
    lane_center = out["lsf_lane_center_y"].to_numpy(dtype=float)
    lc_dir = np.zeros(len(df), dtype=int)
    look_n = max(1, int(round(0.6 / max(dt, 1e-6))))

    for idx in np.where(raw_evt == 1)[0]:
        a = max(0, idx - look_n)
        b = min(len(df) - 1, idx + look_n)
        y0 = lane_center[a]
        y1 = lane_center[b]
        if np.isfinite(y0) and np.isfinite(y1):
            dy = y1 - y0
            if dy > 0.20:
                lc_dir[idx] = +1   # left
            elif dy < -0.20:
                lc_dir[idx] = -1   # right

    lc_dir_full = np.zeros(len(df), dtype=int)
    for idx in np.where(raw_evt == 1)[0]:
        if lc_dir[idx] == 0:
            continue
        a = max(0, idx - expand_n)
        b = min(len(df), idx + expand_n + 1)
        lc_dir_full[a:b] = lc_dir[idx]
    out["lane_change_dir"] = lc_dir_full

    # ---------------- Exit context (fork-only + latch) ----------------
    dist_j = out["arpp_dist_junction"].to_numpy(dtype=float)
    map_valid = out["map_valid"].to_numpy(dtype=int)
    exit_map = (map_valid == 1) & np.isfinite(dist_j) & (dist_j > 0) & (dist_j < EXIT_DIST_M)

    fork_raw = (out["mpc_base_fork_event"].fillna(0).to_numpy(dtype=int) == 1)

    latch_n = max(1, int(round(EXIT_LATCH_S / max(dt, 1e-6))))
    # rolling max over the PAST latch window
    fork_latched = (
        pd.Series(fork_raw.astype(int))
        .rolling(window=latch_n, min_periods=1)
        .max()
        .to_numpy(dtype=int)
    ).astype(int)

    out["exit_context_map"] = exit_map.astype(int)
    out["exit_context_perc_raw"] = fork_raw.astype(int)
    out["exit_context_perc"] = fork_latched
    out["exit_context"] = (exit_map | (fork_latched == 1)).astype(int)

    # ---------------- Aux-lane open + Exit-lane state ----------------
    # Use lane_min_absdy to ensure the "lane on base side" is ADJACENT, not 2 lanes away.
    w = out["lsf_lane_width_med"].to_numpy(dtype=float)
    w = np.where(np.isfinite(w) & (w > 1.5), w, 3.5)

    lane_min = out["mpc_base_lane_min_absdy"].to_numpy(dtype=float)
    lane_adjacent = np.isfinite(lane_min) & (lane_min <= (1.25 * w))

    lane0 = out["mpc_base_lane_exists_score"].fillna(0.0).to_numpy()
    edge0 = out["mpc_base_edge_close_score"].fillna(0.0).to_numpy()

    out["aux_lane_open"] = ((out["exit_context"] == 1) & lane_adjacent & (lane0 > 0.55) & (edge0 < 0.55)).astype(int)
    out["exit_lane_state"] = ((out["exit_context"] == 1) & (edge0 > 0.65) & (lane0 < 0.35)).astype(int)

    # ---------------- OPF (unchanged: right-adjacent vehicle) ----------------
    opf_id = [_col_arr(df, c) for c in opf_id_cols]
    opf_dy = [_col_arr(df, c) for c in opf_dy_cols]
    opf_cnf = [_col_arr(df, c) for c in opf_cnf_cols]
    opf_conf_scale = _estimate_conf_scale(
        np.concatenate([x for x in opf_cnf if len(x)]) if len(opf_cnf) else np.array([], dtype=float)
    )

    opf_right_adj = np.zeros(len(df), dtype=int)
    for i in range(len(df)):
        ww = w[i]
        y_min = -1.6 * ww
        y_max = -0.4 * ww
        cnt = 0
        for j in range(OP):
            oid = opf_id[j][i]
            if not _is_finite(oid) or int(round(oid)) == 0:
                continue
            yv = opf_dy[j][i]
            if not _is_finite(yv) or abs(yv) > 60.0:
                continue
            c_raw = opf_cnf[j][i]
            c_n = _normalize_conf(c_raw, opf_conf_scale) if _is_finite(c_raw) else 0.0
            if y_min <= yv <= y_max and c_n >= 0.25:
                cnt += 1
        opf_right_adj[i] = 1 if cnt > 0 else 0

    out["opf_right_adj_vehicle"] = opf_right_adj

    return out

def main() -> None:
    df = pd.read_csv(INPUT_UNIFIED_CSV).sort_values("time").reset_index(drop=True)
    feats = extract_features(df)
    feats.to_csv(OUTPUT_FEATURES_CSV, index=False)

    print(f"[OK] Wrote features: {OUTPUT_FEATURES_CSV}")
    print(f"[INFO] rows={len(feats)} cols={feats.shape[1]}")
    print("[INFO] transition frames:", int(feats["is_transition"].sum()))
    print("[INFO] fork_raw frames:", int(feats["exit_context_perc_raw"].sum()))
    print("[INFO] exit_context frames:", int(feats["exit_context"].sum()))
    print("[INFO] aux_lane_open frames:", int(feats["aux_lane_open"].sum()))
    print("[INFO] exit_lane_state frames:", int(feats["exit_lane_state"].sum()))

if __name__ == "__main__":
    main()
