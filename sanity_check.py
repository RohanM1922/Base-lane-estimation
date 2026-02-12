# play_labeled_video.py
# Hardcoded video + label paths. Run:  python play_labeled_video.py

import os
import cv2
import numpy as np
import pandas as pd


# =========================
# HARD-CODED PATHS
# =========================
VIDEO_PATH = r"C:\work\Base Lane estimation\MeasFiles\L963V1480_20251127_120227_VideoFrontFar.avi"
LABELS_CSV = r"C:\work\Base Lane estimation\teacher_labelsv3.csv"

# Choose which label column to display (priority order if None)
LABEL_COL = "label_sm"   # e.g. "label_hmm_pp" or "label_hmm" or "label_raw"

# If labels appear slightly early/late, adjust here
TIME_OFFSET_SEC = 0.0   # + shifts labels later, - shifts labels earlier
TIME_SCALE = 1.0        # keep 1.0 unless your time axis is scaled


def load_labels(labels_csv: str, label_col: str | None):
    df = pd.read_csv(labels_csv).sort_values("time").reset_index(drop=True)

    candidates = ["label_hmm_pp", "label_hmm", "label_raw"]
    if label_col is None:
        for c in candidates:
            if c in df.columns:
                label_col = c
                break
    if label_col is None or label_col not in df.columns:
        raise ValueError(f"Could not find a label column. Tried {candidates} or '{label_col}'.")

    t = pd.to_numeric(df["time"], errors="coerce").to_numpy(dtype=float)
    labels = df[label_col].astype(str).to_numpy()

    pB = df["prob_BASE"].to_numpy(dtype=float) if "prob_BASE" in df.columns else None
    pN = df["prob_NOT_BASE"].to_numpy(dtype=float) if "prob_NOT_BASE" in df.columns else None
    pU = df["prob_UNKNOWN"].to_numpy(dtype=float) if "prob_UNKNOWN" in df.columns else None

    return t, labels, pB, pN, pU, label_col


def label_color(label: str):
    # BGR colors for OpenCV
    label = label.upper()
    if label == "BASE":
        return (0, 200, 0)      # green
    if "NOT" in label:
        return (0, 140, 255)    # orange
    return (0, 0, 255)          # red for UNKNOWN/TRANSITION


def draw_overlay(frame, text_lines, color):
    h, w = frame.shape[:2]
    pad = 10
    line_h = 28
    box_h = pad * 2 + line_h * len(text_lines)
    box_w = int(w * 0.48)

    overlay = frame.copy()
    cv2.rectangle(overlay, (pad, pad), (pad + box_w, pad + box_h), (0, 0, 0), thickness=-1)
    alpha = 0.55
    frame[:] = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    cv2.rectangle(frame, (pad, pad), (pad + box_w, pad + box_h), color, thickness=3)

    y = pad + 28
    for line in text_lines:
        cv2.putText(frame, line, (pad + 12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    (255, 255, 255), 2, cv2.LINE_AA)
        y += line_h
    return frame


def nearest_label_index(t_arr: np.ndarray, cur_t: float, last_idx: int) -> int:
    """
    Monotonic-time lookup: advance from last_idx to the nearest label index for cur_t.
    """
    n = len(t_arr)
    i = last_idx
    while i + 1 < n and t_arr[i + 1] <= cur_t:
        i += 1
    if i + 1 < n and abs(t_arr[i + 1] - cur_t) < abs(t_arr[i] - cur_t):
        i += 1
    return i


def main():
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"VIDEO_PATH not found: {VIDEO_PATH}")
    if not os.path.exists(LABELS_CSV):
        raise FileNotFoundError(f"LABELS_CSV not found: {LABELS_CSV}")

    t_arr, labels, pB, pN, pU, label_col_used = load_labels(LABELS_CSV, LABEL_COL)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = (nframes / fps) if fps and fps > 0 else None

    print(f"[INFO] Video: {VIDEO_PATH}")
    print(f"[INFO] FPS={fps:.3f}, frames={nframes}, duration={duration:.2f}s" if duration else f"[INFO] FPS={fps:.3f}, frames={nframes}")
    print(f"[INFO] Labels: {LABELS_CSV} | using label_col='{label_col_used}'")
    print(f"[INFO] Labels time range: {np.nanmin(t_arr):.2f}s .. {np.nanmax(t_arr):.2f}s")
    print(f"[INFO] time_scale={TIME_SCALE}, time_offset={TIME_OFFSET_SEC}s")
    print("[CONTROLS] q=quit | space=pause | r=restart | ] speed+ | [ speed- | , seek -1s | . seek +1s")

    paused = False
    speed = 1.0
    idx_label = 0

    frame_idx = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1

        vid_t = frame_idx / fps if fps and fps > 0 else 0.0
        query_t = vid_t * TIME_SCALE + TIME_OFFSET_SEC

        idx_label = nearest_label_index(t_arr, query_t, idx_label)

        lab = labels[idx_label]
        col = label_color(lab)

        label_t = float(t_arr[idx_label])
        out_of_range = (query_t < float(t_arr[0])) or (query_t > float(t_arr[-1]))

        lines = [
            f"t(video)={vid_t:6.2f}s   query_t={query_t:6.2f}s",
            f"label_idx={idx_label}   t(label_row)={label_t:6.2f}s" + ("  [OUT OF LABEL RANGE]" if out_of_range else ""),
            f"label={lab}",
        ]

        if pB is not None and pN is not None and pU is not None:
            lines.append(f"P(B,N,U)=({pB[idx_label]:.2f},{pN[idx_label]:.2f},{pU[idx_label]:.2f})")
        lines.append(f"speed={speed:.2f}x  paused={paused}")

        frame_disp = draw_overlay(frame.copy(), lines, col)
        cv2.imshow("Base Lane Teacher Labels", frame_disp)

        delay_ms = max(1, int(1000 / max(fps, 1.0) / max(speed, 1e-3)))
        key = cv2.waitKey(delay_ms) & 0xFF

        if key == ord("q"):
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("r"):
            frame_idx = 0
            idx_label = 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            paused = False
        elif key == ord("]"):
            speed = min(8.0, speed * 1.25)
        elif key == ord("["):
            speed = max(0.25, speed / 1.25)
        elif key == ord("."):
            frame_idx = min(nframes - 1, frame_idx + int(round(fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        elif key == ord(","):
            frame_idx = max(0, frame_idx - int(round(fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
