"""The AWaRe categories in data/antibiotic_classification_complete.csv must match the WHO AWaRe classification 2025.

data/AWaRe Classification 2025.csv is the 'AWaRe classification 2025' sheet of WHO B09489-eng.xlsx, copied verbatim
(The selection and use of essential medicines, 2025: WHO AWaRe classification of antibiotics for evaluation and
monitoring of use; https://www.who.int/publications/i/item/B09489, downloaded 2026-11-25). For the antibiotics
analysed in paper 1, every category is the same as in the 2023 edition.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
# Rows whose WHO name differs from WHO_Match in the mapping file (salt forms, synonyms, entries new in 2025). Where WHO
# lists an antibiotic by route, the mapping uses the oral entry: fosfomycin and minocycline are Watch orally and
# Reserve intravenously; vancomycin is Watch by both routes.
ALIASES = {
    "PEN": "Benzylpenicillin", "NAL": "Nalidixic-acid", "CDT": "Cefditoren-pivoxil", "CFT": "Cefetamet-pivoxil",
    "LMO": "Latamoxef", "BPR": "Ceftobiprole-medocaril", "QPD": "Dalfopristin/quinupristin", "ISO": "Oxacillin",
    "PAR": "Paromomycin_oral", "TCC": "Ticarcillin/clavulanic-acid", "VAN": "Vancomycin_oral", "CPT": "Ceftaroline-fosamil",
    "IMR": "Imipenem/cilastatin/relebactam",
}
# Entries that WHO does not classify: high-level aminoglycoside synergy screens, clavulanate ESBL-confirmation
# combinations, the ESBL flag, non-antibacterials and agents absent from the 2025 list.
NOT_CLASSIFIED = {
    "GHL", "SHL", "KHL", "CPC", "CXC", "CZC", "ESBL", "SONST", "MUP", "BTC", "CFL", "NIT", "NOV", "CEQ", "CLX", "CPR", "CSE",
    "FRA", "SOX", "MZS", "APH", "CAS", "CTR", "FCA", "ITR", "5FC", "COM", "ECO", "EMB", "ETH", "INH", "KET", "LAM", "MCZ",
    "NYS", "PAS", "PTH", "PZA", "VOR", "MIC", "ANI", "IVC", "POS",
}


def _key(name: str) -> str:
    return " ".join(str(name).replace("-", " ").split()).lower()


def test_who_aware_2025_file_is_complete():
    who = pd.read_csv(ROOT / "data" / "AWaRe Classification 2025.csv", keep_default_na=False)
    assert list(who.columns) == ["Antibiotic", "WHO_Class", "WHO_ATC_code", "Category", "Listed_on_EML_EMLc_2025", "Notes"]
    assert len(who) == 268 and who["Antibiotic"].is_unique
    assert who["Category"].value_counts().to_dict() == {"Watch": 145, "Access": 93, "Reserve": 30}
    assert who["Listed_on_EML_EMLc_2025"].value_counts().to_dict() == {"No": 218, "Yes": 50}
    assert (who["Notes"] != "").sum() == 8


def test_mapping_categories_match_who_aware_2025():
    mapping = pd.read_csv(ROOT / "data" / "antibiotic_classification_complete.csv")
    who = pd.read_csv(ROOT / "data" / "AWaRe Classification 2025.csv")
    categories = {_key(name): category for name, category in zip(who["Antibiotic"], who["Category"])}
    mismatched, unresolved = [], []
    for row in mapping.itertuples(index=False):
        ours = str(row.Category).strip()
        if row.Abbreviation in NOT_CLASSIFIED:
            assert ours == "Not Set", (row.Abbreviation, ours)
            continue
        who_name = ALIASES.get(row.Abbreviation, row.WHO_Match)
        expected = categories.get(_key(who_name))
        if expected is None:
            unresolved.append((row.Abbreviation, who_name))
        elif ours != expected:
            mismatched.append((row.Abbreviation, ours, expected))
    assert not mismatched, f"categories differ from WHO AWaRe 2025: {mismatched}"
    assert not unresolved, f"no WHO AWaRe 2025 entry found for: {unresolved}"
