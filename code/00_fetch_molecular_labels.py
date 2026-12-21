import io
import sys
import urllib.request
import pandas as pd

ROOT = sys.argv[1]
URL = ("https://media.githubusercontent.com/media/cBioPortal/datahub/master/"
       "public/lgggbm_tcga_pub/data_clinical_sample.txt")
COLS = ["PATIENT_ID", "SAMPLE_ID", "IDH_STATUS", "IDH_CODEL_SUBTYPE", "MGMT_PROMOTER_STATUS",
        "TERT_PROMOTER_STATUS", "ATRX_STATUS"]

raw = urllib.request.urlopen(URL, timeout=120).read().decode("utf-8")
open(f"{ROOT}/data/cbioportal_lgggbm_tcga_pub_data_clinical_sample.txt", "w").write(raw)
s = pd.read_csv(io.StringIO(raw), sep="\t", comment="#")[COLS]

ours = pd.read_csv(f"{ROOT}/data/clinical_genomic.csv")[["Patient"]]
ours["PATIENT_ID"] = ours.Patient.str.replace("_", "-", regex=False)
m = ours.merge(s, on="PATIENT_ID", how="left")
assert m.PATIENT_ID.is_unique and m.SAMPLE_ID.notna().all(), "unmatched or duplicated patients"
m.drop(columns="PATIENT_ID").to_csv(f"{ROOT}/data/molecular_labels.csv", index=False)
print(m.IDH_CODEL_SUBTYPE.value_counts(dropna=False).to_dict())
