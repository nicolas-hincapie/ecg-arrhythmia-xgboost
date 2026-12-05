"""
01_prepare_data.py — Step 1 of the pipeline.

1. Loads Diagnostics.xlsx (10,646 patients, one row each).
2. Maps the 11 physician-labelled rhythms to 4 groups (SB, AFIB, GSVT, SR).
3. Builds Feature Group 1 (11 ECG-machine measurements + age + sex = 13 features).
4. Makes ONE stratified 80/20 train/test split (fixed seed) and saves it,
   so every later script uses exactly the same patients.
5. Writes the data summary tables used in the report (Table 1 and the variable table).

Run from the project folder:
    python src/01_prepare_data.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split

import config as C


def load_and_label():
    """Read the diagnostics file, add the 4-group label and the numeric sex feature."""
    df = pd.read_excel(C.DIAGNOSTICS_FILE)
    df["Group"] = df["Rhythm"].map(C.RHYTHM_TO_GROUP)
    unmapped = df.loc[df["Group"].isna(), "Rhythm"].unique()
    if len(unmapped):
        raise ValueError(f"Rhythm labels with no group: {unmapped}")
    df["Label"] = df["Group"].map({c: i for i, c in enumerate(C.CLASSES)})
    df["Male"] = (df["Gender"].str.upper() == "MALE").astype(int)
    # "Beat" lists additional conditions (PVC, RBBB, ...); "NONE" means none
    df["NoAdditionalCondition"] = (df["Beat"].str.strip().str.upper() == "NONE").astype(int)
    return df


def split(df):
    """Stratified 80/20 split by rhythm group; the test set is not used again until 03_evaluate.py."""
    train_idx, test_idx = train_test_split(
        df.index, test_size=C.TEST_SIZE, stratify=df["Label"], random_state=C.RANDOM_STATE
    )
    df["Split"] = "train"
    df.loc[test_idx, "Split"] = "test"
    return df


def summary_tables(df):
    """Table 1 (one row per rhythm group) and the variable description table."""
    rows = []
    for g in C.CLASSES:
        sub = df[df["Group"] == g]
        parts = sub["Rhythm"].value_counts()
        rows.append({
            "Rhythm group": g,
            "Rhythms included (n)": ", ".join(f"{r} ({n})" for r, n in parts.items()),
            "Patients, n (%)": f"{len(sub)} ({100 * len(sub) / len(df):.1f}%)",
            "Training set, n": int((sub["Split"] == "train").sum()),
            "Test set, n": int((sub["Split"] == "test").sum()),
            "Age, mean ± SD (years)": f"{sub['PatientAge'].mean():.1f} ± {sub['PatientAge'].std():.1f}",
            "Male, n (%)": f"{sub['Male'].sum()} ({100 * sub['Male'].mean():.1f}%)",
            "No additional condition, n (%)":
                f"{sub['NoAdditionalCondition'].sum()} ({100 * sub['NoAdditionalCondition'].mean():.1f}%)",
        })
    rows.append({
        "Rhythm group": "Total",
        "Rhythms included (n)": "11 rhythms",
        "Patients, n (%)": f"{len(df)} (100%)",
        "Training set, n": int((df["Split"] == "train").sum()),
        "Test set, n": int((df["Split"] == "test").sum()),
        "Age, mean ± SD (years)": f"{df['PatientAge'].mean():.1f} ± {df['PatientAge'].std():.1f}",
        "Male, n (%)": f"{df['Male'].sum()} ({100 * df['Male'].mean():.1f}%)",
        "No additional condition, n (%)":
            f"{df['NoAdditionalCondition'].sum()} ({100 * df['NoAdditionalCondition'].mean():.1f}%)",
    })
    table1 = pd.DataFrame(rows)

    variables = pd.DataFrame([
        {
            "Variable": f,
            "Description": C.FEATURE_DESCRIPTIONS[f][0],
            "Unit": C.FEATURE_DESCRIPTIONS[f][1],
            "Type": "Demographic" if f in C.DEMOGRAPHIC_FEATURES else "ECG-machine measurement",
            "Mean ± SD": f"{df[f].mean():.1f} ± {df[f].std():.1f}",
        }
        for f in C.FEATURES
    ])
    return table1, variables


def main():
    for d in (C.PROCESSED_DIR, C.TABLES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    df = split(load_and_label())

    missing = df[C.FEATURES].isna().sum().sum()
    print(f"Loaded {len(df)} patients, {len(C.FEATURES)} features, {missing} missing values")

    keep = ["FileName", "Rhythm", "Group", "Label", "Beat", "NoAdditionalCondition", "Split"] + C.FEATURES
    df[keep].to_csv(C.PROCESSED_DIR / "dataset_group1.csv", index=False)

    table1, variables = summary_tables(df)
    table1.to_csv(C.TABLES_DIR / "table1_data_summary.csv", index=False)
    variables.to_csv(C.TABLES_DIR / "table_variables.csv", index=False)

    print("\nTable 1 — data summary")
    print(table1[["Rhythm group", "Patients, n (%)", "Training set, n", "Test set, n"]].to_string(index=False))
    print(f"\nSaved: {C.PROCESSED_DIR / 'dataset_group1.csv'}")


if __name__ == "__main__":
    main()
