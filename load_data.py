import re
from pathlib import Path
import polars as pl

# =========================
# 1) SET YOUR FILE PATHS
# =========================
# ARPP source: ECU.csv (because ARPP_SIM was zeros in your case)
ARPP_PATH = r"C:\work\Base Lane estimation\MeasFiles\L963V1480_20251127_120227_S071_2503_M1_ECU.csv"
LPP_PATH  = r"C:\work\Base Lane estimation\MeasFiles\L963V1480_20251127_120227_S071_2503_M1_LPP_S_SIM.csv"
LSF_PATH  = r"C:\work\Base Lane estimation\MeasFiles\L963V1480_20251127_120227_S071_2503_M1_LSF_S_SIM.csv"
OPF_PATH  = r"C:\work\Base Lane estimation\MeasFiles\L963V1480_20251127_120227_S071_2503_M1_OPF_S_SIM.csv"

OUT_PATH  = r"unified_dataset.csv"

# =========================
# 2) CONSTANTS
# =========================
INVALID_PLACEHOLDER = 1.40737488355328e14

# =========================
# 3) REQUIRED SIGNALS ONLY
# =========================
ARPP_PATTERNS = [
    "Typ_TrffcStyle_ARPP",
    "Typ_FormOfWayCur_ARPP",
    "Typ_FormOfWayUpc_ARPP",
    "Dist_FormOfWayChg_ARPP",
    "Typ_NumLanesCur_ARPP",
    "Typ_NumLanesUpc_ARPP",
    "Dist_NumLanesChg_ARPP",
    "Typ_NumLanesUpcMainPath_ARPP",
    "Dist_NumLanesChgMainPath_ARPP",
    "Typ_NumLanesCurAdLt_ARPP",
    "Typ_NumLanesUpcAdLt_ARPP",
    "Dist_NumLanesChgAdLt_ARPP",
    "Typ_NumLanesUpcAdRt_ARPP",
    "Dist_NumLanesChgAdRt_ARPP",
    "Typ_JunctionForm_ARPP",
    "Dist_Junction_ARPP",
    "Typ_SensInit_ARPP",
    "Crvtr_LaneCur_ARPP",
    "CrvtrChg_LaneCur_ARPP",
    "Dist_CrvtrEndCur_ARPP",
    "Id_CntryCod_ARPP",
    "Typ_RoadCur_ARPP",
    "Typ_RoadUpc_ARPP",
    "Dist_RoadTypChg_ARPP",
]

ARPP_EXCLUDE = {
    "Typ_NumLanesCurMainPath_ARPP",
    "Typ_NumLanesCurAdRt_ARPP",
}

# IMPORTANT: added LaneEvent + DtctSt + VldLaneDataMPC
LPP_PATTERNS = [
    "VldLaneDataMPC",          # NEW
    "Typ_ChgIndLane_MPC",
    "Typ_Ary_DtctStLane_MPC",  # NEW
    "Typ_Ary_LaneEvent_MPC",   # NEW
    "Typ_Ary_2ndLaneMark_MPC",
    "Typ_Ary_1stLaneMark_MPC",
    "Typ_Ary_ClassLaneBndry_MPC",
    "Cnf_Ary_PrbltyLane_MPC",
    "Cnf_Ary_Lane_MPC",
    "Id_Ary_Lane_MPC",
    "Dist_Y_Ary_Lane_MPC",
]

LSF_PATTERNS = [
    "Crvtr_C0KF",
    "Crvtr_C1KF",
    "Angl_DpsiKF",
    "Dist_Y_LaneCeKF",
    "Width_LaneKF",
    "Dist_X_Rng",
    "Id_LaneChg",
    "Width_LaneFlst_LSF_S",
    "Width_LaneFrst_LSF_S",
    "Dist_Y_Ary_Bndry_LSF_S",
]

OPF_PATTERNS = [
    "Id_Ary_ObjPath_OPF_S",
    "Dist_Y_Ary_ObjPath_OPF_S",
    "Angl_Ary_ObjPath_OPF_S",
    "Cnf_Ary_ObjPath_OPF_S",
]

# =========================
# 4) HELPERS
# =========================
def detect_delimiter(file_path: str) -> str:
    with open(file_path, "r", encoding="latin1", errors="ignore") as f:
        header = f.readline()
    return ";" if header.count(";") > header.count(",") else ","

def read_header_columns(file_path: str, sep: str) -> list[str]:
    with open(file_path, "r", encoding="latin1", errors="ignore") as f:
        header = f.readline().rstrip("\n\r")
    return header.split(sep)

def find_time_col(columns: list[str]) -> str:
    if "time" in columns:
        return "time"
    for c in columns:
        if "time" in c.lower():
            return c
    return columns[0]

def match_columns(columns: list[str], pattern: str) -> list[str]:
    rx = re.compile(re.escape(pattern), re.IGNORECASE)
    return [c for c in columns if rx.search(c)]

def canonical_name(pattern: str, original_col: str) -> str:
    m = re.search(re.escape(pattern) + r"_(\d+)$", original_col, flags=re.IGNORECASE)
    if m:
        return f"{pattern}_{m.group(1)}"
    return pattern

def to_numeric_expr(colname: str) -> pl.Expr:
    # Keep it conservative: your selected signals are enums/numbers
    return (
        pl.col(colname)
        .cast(pl.Utf8, strict=False)
        .str.strip_chars()
        .str.replace_all(",", ".")
        .cast(pl.Float64, strict=False)
        .alias(colname)
    )

def clean_invalid(df: pl.DataFrame) -> pl.DataFrame:
    exprs = []
    for c in df.columns:
        if c == "time":
            continue
        exprs.append(
            pl.when(pl.col(c) == INVALID_PLACEHOLDER)
            .then(None)
            .otherwise(pl.col(c))
            .alias(c)
        )
    return df.with_columns(exprs)

def load_module(file_path: str, patterns: list[str], exclude: set[str] | None = None):
    exclude = exclude or set()
    sep = detect_delimiter(file_path)

    cols = read_header_columns(file_path, sep)
    time_col = find_time_col(cols)

    selected_cols = [time_col]
    rename_map = {}
    missing = []

    for pat in patterns:
        if pat in exclude:
            continue
        matched = match_columns(cols, pat)
        if not matched:
            missing.append(pat)
            continue
        for c in matched:
            selected_cols.append(c)
            rename_map[c] = canonical_name(pat, c)

    df = pl.read_csv(
        file_path,
        separator=sep,
        encoding="latin1",
        columns=selected_cols,
        infer_schema_length=20000,
    )

    if time_col != "time":
        df = df.rename({time_col: "time"})
    df = df.rename(rename_map)

    numeric_exprs = [to_numeric_expr(c) for c in df.columns if c != "time"]
    df = df.with_columns(numeric_exprs)

    df = clean_invalid(df).sort("time")
    return df, missing

def asof_join(base: pl.DataFrame, other: pl.DataFrame) -> pl.DataFrame:
    if other is None or other.width <= 1:
        return base
    other_cols = [c for c in other.columns if c != "time"]
    return base.join_asof(other.select(["time"] + other_cols), on="time", strategy="backward")

# =========================
# 5) BUILD UNIFIED DATASET
# =========================
def build_unified():
    for p in [ARPP_PATH, LPP_PATH, LSF_PATH, OPF_PATH]:
        if not Path(p).exists():
            raise FileNotFoundError(f"File not found: {p}")

    arpp_df, miss_arpp = load_module(ARPP_PATH, ARPP_PATTERNS, exclude=ARPP_EXCLUDE)
    lpp_df,  miss_lpp  = load_module(LPP_PATH,  LPP_PATTERNS)
    lsf_df,  miss_lsf  = load_module(LSF_PATH,  LSF_PATTERNS)
    opf_df,  miss_opf  = load_module(OPF_PATH,  OPF_PATTERNS)

    dfs = [("ARPP", arpp_df), ("LPP", lpp_df), ("LSF", lsf_df), ("OPF", opf_df)]
    base_name, base_df = max(dfs, key=lambda x: x[1].height)

    unified = base_df
    for name, df in dfs:
        if name == base_name:
            continue
        unified = asof_join(unified, df)

    unified.write_csv(OUT_PATH)

    print(f"[OK] Unified dataset saved: {OUT_PATH}")
    print(f"[INFO] Base timeline: {base_name} | rows={base_df.height} | cols={unified.width}")

    print("\n[Missing signals]")
    if miss_arpp: print("ARPP:", miss_arpp)
    if miss_lpp:  print("LPP :", miss_lpp)
    if miss_lsf:  print("LSF :", miss_lsf)
    if miss_opf:  print("OPF :", miss_opf)

    print("\n[Excluded signals]")
    print(sorted(list(ARPP_EXCLUDE)))

if __name__ == "__main__":
    build_unified()
