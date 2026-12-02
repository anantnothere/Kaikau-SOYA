import pandas as pd
import pytest

from ml.ingestion.agmarknet_csv import standardise


def test_standardise_agmarknet_export():
    raw = pd.DataFrame({
        "State Name": ["Madhya Pradesh"] * 4, "District Name": ["Indore"] * 4, "Market Name": ["Indore"] * 4,
        "Commodity": ["Soyabean", "Soyabean", "Wheat", "Soyabean"], "Variety": ["Yellow"] * 4,
        "Min Price (Rs./Quintal)": ["4,500", "4600", "2200", "9000"], "Max Price (Rs./Quintal)": ["4,900", "4950", "2400", "8000"],
        "Modal Price (Rs./Quintal)": ["4,800", "4800", "2300", "8500"], "Price Date": ["01-11-2025", "02-11-2025", "01-11-2025", "03-11-2025"],
    })
    out = standardise(raw)
    assert len(out) == 2                        # wheat removed; min>modal row rejected
    assert out.modal_price.tolist() == [4800, 4800]
    assert out.date.iloc[0] == pd.Timestamp("2025-11-01")


def test_missing_columns_raise():
    with pytest.raises(ValueError):
        standardise(pd.DataFrame({"foo": [1]}))
