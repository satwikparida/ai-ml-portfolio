"""Download, check and load the Hillstrom email experiment.

    from hillstrom import load_hillstrom
    df = load_hillstrom()

The first call downloads the file (about 4 MB) to the project's data/ folder.
Later calls read that copy. The folder is ignored by git.
"""

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

URL = (
    "http://www.minethatdata.com/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
# The source is plain http, so the checksum is what tells us the file is intact.
SHA256 = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "hillstrom.csv"

CONTROL, MENS, WOMENS = "No email", "Mens email", "Womens email"
ARMS = [CONTROL, MENS, WOMENS]
OUTCOMES = ["visit", "conversion", "spend"]
NUMERIC = ["recency", "history", "mens", "womens", "newbie"]
CATEGORICAL = ["zip_code", "channel"]
FEATURES = NUMERIC + CATEGORICAL

_ARM_NAMES = {"No E-Mail": CONTROL, "Mens E-Mail": MENS, "Womens E-Mail": WOMENS}


def download(path=DATA_PATH):
    """Fetch the file, verify it, and only then save it."""
    request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read()
    _check_hash(content, URL)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def load_hillstrom(path=DATA_PATH):
    """Return one row per customer, with the email group in `arm`."""
    path = Path(path)
    if not path.exists():
        download(path)
    _check_hash(path.read_bytes(), path)
    return clean(pd.read_csv(path))


def clean(raw):
    """Tidy labels and check the rules the analysis relies on."""
    df = raw.rename(columns={"segment": "arm"})
    unknown = set(df["arm"]) - set(_ARM_NAMES)
    if unknown:
        raise ValueError(f"Unknown email groups: {unknown}")
    df["arm"] = pd.Categorical(df["arm"].map(_ARM_NAMES), categories=ARMS)
    df["zip_code"] = df["zip_code"].replace({"Surburban": "Suburban"})

    if df.isna().any().any():
        raise ValueError("Unexpected missing values")
    if not df[["mens", "womens", "newbie", "visit", "conversion"]].isin([0, 1]).all().all():
        raise ValueError("A 0/1 column contains another value")
    if ((df["conversion"] == 1) & (df["visit"] == 0)).any():
        raise ValueError("A customer bought without visiting")
    if ((df["spend"] > 0) != (df["conversion"] == 1)).any():
        raise ValueError("Spend and conversion disagree")
    return df


def _check_hash(content, source):
    found = hashlib.sha256(content).hexdigest()
    if found != SHA256:
        raise ValueError(
            f"{source} is not the expected Hillstrom file (sha256 {found}). "
            "Delete any local copy and download it again."
        )
