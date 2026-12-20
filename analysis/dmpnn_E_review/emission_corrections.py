"""Apply the researcher's 2026-12-17 peak assignments without altering raw workbooks."""
import csv
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MOL = HERE.parents[1] / "molecular_data"
PRE = "Pre-binding Emission Peak"
POST = "Post-binding Emission Peak"
PEAKS = {34: 836, 114: 715, 126: 528}
IDENTITIES = {34: "458f5eb33be02194", 114: "2438e56406f70483", 126: "300e5016832cc8ef"}
OFF_ROWS = tuple(range(92,103))
CURATED = ("dataset_curated.csv", "dataset_multiwfn_E_curated.csv",
           "dataset_multiwfn_E_curated_stddft.csv", "dataset_multiwfn_E_curated_stddft_v2.csv",
           "dataset_multiwfn_E_curated_stddft_post_v2.csv")


def check_identity(df):
    pairs = df["Pre-binding SMILES"] + "|" + df["Post-binding SMILES"]
    for row, peak in PEAKS.items():
        key = hashlib.sha256(pairs.iloc[row-1].encode()).hexdigest()[:16]
        old = df[PRE].iloc[row-1]
        if key != IDENTITIES[row] or not (pd.isna(old) or old == peak or (row==34 and old==830)):
            raise ValueError(f"Unexpected molecule or peak at data row {row}")
    key = hashlib.sha256("\n".join(pairs.iloc[91:102]).encode()).hexdigest()
    if key != "a58c9ff5fdbe8d7cb82742b6998aca7295269cb21a969d8c88c4d57a3fa6d0a3":
        raise ValueError("Zero-coded row identities have changed")
    if not df[POST].iloc[91:102].fillna(0).eq(0).all():
        raise ValueError("Contradictory post peak on a confirmed dark row")


def corrected(df):
    check_identity(df)
    out = df.copy()
    for row, value in PEAKS.items():
        out.at[out.index[row-1],PRE] = value
    # Never feed a zero sentinel to a wavelength regressor.
    out[[PRE,POST]] = out[[PRE,POST]].replace(0,np.nan)
    return out


def refresh_curated():
    # Preserve the original decimal strings for all computational features.
    pending = {}
    for name in CURATED:
        path = MOL/name
        frame = pd.read_csv(path)
        expected = corrected(frame)
        with path.open(encoding="utf-8-sig", newline="") as handle:
            table = list(csv.reader(handle))
        for col in [PRE, POST]:
            for i in range(len(frame)):
                v = expected.at[i,col]
                if pd.notna(v) and v!=frame.at[i,col]:
                    table[i+1][table[0].index(col)] = str(float(v))
                elif pd.isna(v) and pd.notna(frame.at[i,col]):
                    table[i+1][table[0].index(col)] = ""
        buf = io.StringIO(newline="")
        csv.writer(buf).writerows(table)
        pd.testing.assert_frame_equal(pd.read_csv(io.StringIO(buf.getvalue())),expected,check_exact=True)
        pending[path] = buf.getvalue().encode("utf-8-sig")
    for path,content in pending.items():
        if path.read_bytes()!=content:
            tmp = path.with_suffix(".csv.emission.tmp")
            tmp.write_bytes(content)
            tmp.replace(path)
            print("Updated",path.name)


if __name__ == "__main__":
    refresh_curated()
