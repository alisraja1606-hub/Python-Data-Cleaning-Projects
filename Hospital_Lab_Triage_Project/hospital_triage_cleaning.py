"""
Hospital Lab & Emergency Triage Records
Educational data-cleaning project. This is not a clinical decision tool.
Run from this script's folder or use the notebook in Google Colab.
"""
from dataclasses import dataclass
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

class ClinicalRangeError(Exception):
    """Raised when a value is outside the project's validation range."""
    pass

@dataclass
class LabRecord:
    glucose: float
    temperature: float

    def validate(self):
        if pd.isna(self.glucose) or self.glucose == -999:
            raise ClinicalRangeError("Invalid or sentinel glucose value")
        if not 20 <= self.glucose <= 1200:
            raise ClinicalRangeError("Glucose outside project validation range")
        if pd.isna(self.temperature) or self.temperature == -999:
            raise ClinicalRangeError("Invalid or sentinel temperature value")
        if not 30 <= self.temperature <= 44:
            raise ClinicalRangeError("Temperature outside project validation range")
        return True

# Read the raw CSV
df = pd.read_csv("../dataset/emergency_triage_raw.csv")

# 1. Standardize glucose units and convert mmol/L to mg/dL
df["glucose_unit"] = df["glucose_unit"].astype(str).str.strip().str.lower()
df["glucose_mg_dl"] = df["glucose_value"]
mmol_mask = df["glucose_unit"].eq("mmol/l")
df.loc[mmol_mask, "glucose_mg_dl"] *= 18.0182
df.loc[mmol_mask, "glucose_unit"] = "mg/dl"
df["glucose_mg_dl"] = df["glucose_mg_dl"].replace(-999, np.nan)

# 2. Convert Fahrenheit readings (> 50) to Celsius
fahrenheit_mask = df["body_temp"] > 50
df["body_temp_c"] = df["body_temp"]
df.loc[fahrenheit_mask, "body_temp_c"] = (
    df.loc[fahrenheit_mask, "body_temp"] - 32
) * 5 / 9
df["body_temp_c"] = df["body_temp_c"].replace(-999, np.nan)

# 3 & 4. Validate records using a custom exception and dataclass
validation_results = []
for _, row in df.iterrows():
    record = LabRecord(row["glucose_mg_dl"], row["body_temp_c"])
    try:
        record.validate()
        validation_results.append("Valid")
    except ClinicalRangeError as error:
        validation_results.append(str(error))
df["validation_status"] = validation_results

# 5. Split blood pressure, remove zero values, and repair inverted pairs
bp = df["bp_raw"].astype(str).str.split("/", expand=True)
df["systolic_bp"] = pd.to_numeric(bp[0], errors="coerce").replace(0, np.nan)
df["diastolic_bp"] = pd.to_numeric(bp[1], errors="coerce").replace(0, np.nan)
inverted = df["diastolic_bp"] > df["systolic_bp"]
old_sys = df.loc[inverted, "systolic_bp"].copy()
df.loc[inverted, "systolic_bp"] = df.loc[inverted, "diastolic_bp"]
df.loc[inverted, "diastolic_bp"] = old_sys

# 6. Standardize triage labels to integer acuity levels
triage_map = {
    "1": 1, "2": 2, "3": 3, "4": 4, "5": 5,
    "ESI-1": 1, "ESI-2": 2, "ESI-3": 3, "ESI-4": 4, "ESI-5": 5,
    "CRITICAL": 1
}
df["triage_level"] = df["triage_level"].astype(str).str.strip().str.upper().map(triage_map)

# 7. Keep duplicate encounter with the fewest missing values
df["missing_count"] = df.isna().sum(axis=1)
df = df.sort_values("missing_count").drop_duplicates("encounter_id", keep="first")
df = df.drop(columns="missing_count")

# 8. Fill wait time using median within triage level
df["wait_mins"] = df.groupby("triage_level")["wait_mins"].transform(
    lambda values: values.fillna(values.median())
)

# 9. Create educational binary flags
df["is_febrile"] = (df["body_temp_c"] > 38.0).astype("Int64")
df["is_hyperglycemic"] = (df["glucose_mg_dl"] > 140).astype("Int64")
df["is_hypertensive"] = (df["systolic_bp"] >= 140).astype("Int64")

# 10. Validation audit before imputation (counts and percentages)
audit_rows = []
for variable, bad_mask in {
    "glucose": df["glucose_mg_dl"].isna() | ~df["glucose_mg_dl"].between(20, 1200),
    "temperature": df["body_temp_c"].isna() | ~df["body_temp_c"].between(30, 44),
    "systolic_bp": df["systolic_bp"].isna(),
    "diastolic_bp": df["diastolic_bp"].isna(),
    "wait_mins": df["wait_mins"].isna(),
}.items():
    audit_rows.append({
        "variable": variable,
        "failed_count": int(bad_mask.sum()),
        "failed_percent": round(bad_mask.mean() * 100, 2)
    })
audit = pd.DataFrame(audit_rows)
audit.to_csv("../output/validation_audit.csv", index=False)

# 11. Summary statistics by triage tier
def iqr(values):
    return values.quantile(0.75) - values.quantile(0.25)
summary = df.groupby("triage_level").agg(
    glucose_mean=("glucose_mg_dl", "mean"),
    glucose_sd=("glucose_mg_dl", "std"),
    glucose_median=("glucose_mg_dl", "median"),
    glucose_iqr=("glucose_mg_dl", iqr),
    systolic_mean=("systolic_bp", "mean"),
    systolic_sd=("systolic_bp", "std"),
    systolic_median=("systolic_bp", "median"),
    systolic_iqr=("systolic_bp", iqr)
).reset_index()
summary.to_csv("../output/biomarker_summary.csv", index=False)

# 12. Fever + hyperglycemia co-occurrence proportion by triage level
df["fever_and_hyperglycemia"] = (
    (df["is_febrile"] == 1) & (df["is_hyperglycemic"] == 1)
).astype(int)
cooccurrence = df.groupby("triage_level")["fever_and_hyperglycemia"].mean().reset_index(
    name="proportion"
)
cooccurrence.to_csv("../output/comorbidity_cooccurrence.csv", index=False)

# 13. Matplotlib grouped bar chart: mean and median wait time
wait_summary = df.groupby("triage_level")["wait_mins"].agg(["mean", "median"])
ax = wait_summary.plot(kind="bar", figsize=(8, 5))
ax.set_title("Mean and Median Wait Time by Triage Level")
ax.set_xlabel("Triage Level")
ax.set_ylabel("Wait Time (minutes)")
plt.tight_layout()
plt.savefig("../charts/wait_time_by_triage.png", dpi=150)
plt.close()

# 14. Seaborn violin plot
plt.figure(figsize=(8, 5))
sns.violinplot(data=df, x="triage_level", y="glucose_mg_dl")
plt.title("Standardized Glucose Distribution by Triage Level")
plt.xlabel("Triage Level")
plt.ylabel("Glucose (mg/dL)")
plt.tight_layout()
plt.savefig("../charts/glucose_violin.png", dpi=150)
plt.close()

# 15. Seaborn correlation heatmap
corr_cols = ["glucose_mg_dl", "body_temp_c", "systolic_bp",
             "diastolic_bp", "wait_mins"]
corr = df[corr_cols].corr(numeric_only=True)
plt.figure(figsize=(7, 5))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Vitals and Wait-Time Correlation Heatmap")
plt.tight_layout()
plt.savefig("../charts/vitals_correlation_heatmap.png", dpi=150)
plt.close()

# Save final cleaned dataset
df.to_csv("../output/emergency_triage_cleaned.csv", index=False)
print("Project completed. Check the output and charts folders.")
