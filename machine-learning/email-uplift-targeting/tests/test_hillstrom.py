import pandas as pd
import pytest

import hillstrom


def raw(**changes):
    row = dict(recency=1, history_segment="1) $0 - $100", history=50.0, mens=1, womens=0,
               zip_code="Surburban", newbie=0, channel="Web", segment="Mens E-Mail",
               visit=1, conversion=1, spend=20.0)
    return pd.DataFrame([{**row, **changes}])


def test_clean_renames_labels():
    df = hillstrom.clean(raw())
    assert df.loc[0, "arm"] == hillstrom.MENS
    assert df.loc[0, "zip_code"] == "Suburban"


@pytest.mark.parametrize("changes", [
    {"segment": "Other"}, {"visit": 0}, {"spend": 0.0}, {"mens": 2}, {"history": None},
])
def test_clean_rejects_bad_data(changes):
    with pytest.raises(ValueError):
        hillstrom.clean(raw(**changes))


def test_changed_file_is_rejected(tmp_path):
    path = tmp_path / "hillstrom.csv"
    path.write_text("not the data")
    with pytest.raises(ValueError, match="sha256"):
        hillstrom.load_hillstrom(path)
