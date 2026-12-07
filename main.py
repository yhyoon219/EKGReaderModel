import ast
import numpy as np
import pandas as pd
import wfdb
import neurokit2 as nk
import scipy
from pathlib import Path


DATA_PATH = Path("/Users/yeohoon/Projects/EKGReaderModel/data")
FS = 100
RHYTHM_LEAD = 1 # LeadII is used for R peak and rhythm detection
FEATURE_CACHE = Path("ptbxl_features.parquet")
SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# Loading Metadata
def load_metadata():
    metadata = pd.read_csv(DATA_PATH / "ptbxl_database.csv", index_col="ecg_id")
    metadata["scp_codes"] = metadata["scp_codes"].apply(ast.literal_eval)

    statements = pd.read_csv(DATA_PATH / "scp_statements.csv", index_col=0)
    statements = statements[statements["diagnostic"] == 1]

    def to_superclasses(codes):
        found = {statements.loc[c, "diagnostic_class"] for c in codes if c in statements.index}
        return list(found)

    metadata["superclasses"] = metadata["scp_codes"].apply(to_superclasses)
    for c in SUPERCLASSES:
        metadata[c] = metadata["superclasses"].apply(lambda s: int(c in s))

    # Drop records with no diagnostic label
    return metadata[metadata["superclasses"].str.len() > 0]

print(load_metadata())