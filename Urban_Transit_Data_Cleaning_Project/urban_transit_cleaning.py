"""
Project 01: Urban Transit Delay & Headway Logs
Beginner-friendly data cleaning and exploratory analysis.
Run from the project folder after installing pandas, numpy, matplotlib and seaborn.
"""
import os
import re
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the raw CSV file
df = pd.read_csv("../dataset/transit_logs_raw.csv")
print("Raw data shape:", df.shape)
print(df.head())

# 2. Standardize trip IDs: remove spaces/hyphens and use uppercase
df["trip_id"] = df["trip_id"].astype(str).str.strip().str.replace("-", "", regex=False).str.upper()

# 3. Normalize route codes into R-XX; missing route codes become UNASSIGNED
def clean_route(value):
    if pd.isna(value) or str(value).strip() == "":
        return "UNASSIGNED"
    digits = re.findall(r"\d+", str(value))
    if not digits:
        return "UNASSIGNED"
    return "R-" + digits[0].zfill(2)

df["route_code"] = df["route_code"].apply(clean_route)

# 4. Remove duplicate dispatch pings using normalized trip ID + scheduled time
df = df.drop_duplicates(subset=["trip_id", "scheduled_dep"], keep="first").copy()

# 5. Standardize station aliases with a dictionary
station_aliases = {
    "CNTRL": "Central Station",
    "CENTRAL STN": "Central Station",
    "CENTRAL STATION": "Central Station",
    "N TERMINAL": "North Terminal",
    "NORTH TERMINAL": "North Terminal",
    "HARBOR JCT": "Harbor Junction",
    "HARBOR JUNCTION": "Harbor Junction",
    "TECH PRK": "Tech Park",
    "TECH PARK": "Tech Park"
}
def clean_station(value):
    key = str(value).strip().replace(".", "").upper()
    return station_aliases.get(key, str(value).strip().title())

df["station_name"] = df["station_name"].apply(clean_station)

# 6. Parse mixed 12-hour and 24-hour times into Python datetime objects.
# A fixed reference date is used because the source data contains time only.
reference_date = "2026-01-01"
def parse_time(value):
    value = str(value).strip()
    for fmt in ("%I:%M %p", "%H:%M"):
        try:
            return datetime.strptime(reference_date + " " + value, "%Y-%m-%d " + fmt)
        except ValueError:
            pass
    return pd.NaT

df["scheduled_datetime"] = df["scheduled_dep"].apply(parse_time)
df["actual_datetime"] = df["actual_dep"].apply(parse_time)

# 7. Calculate delay minutes and correct midnight crossover.
df["delay_minutes"] = (
    (df["actual_datetime"] - df["scheduled_datetime"]).dt.total_seconds() / 60
)
df.loc[df["delay_minutes"] < -720, "delay_minutes"] += 1440

# 8. Clean passenger sensor values: invalid negative or >120 values become missing.
df["passenger_load"] = pd.to_numeric(df["passenger_load"], errors="coerce")
invalid_load = (df["passenger_load"] < 0) | (df["passenger_load"] > 120)
df.loc[invalid_load, "passenger_load"] = np.nan

# Fill missing passenger loads with the median of the same route.
route_medians = df.groupby("route_code")["passenger_load"].transform("median")
df["passenger_load"] = df["passenger_load"].fillna(route_medians)
# If a route has no valid values, use the overall median as a safe fallback.
df["passenger_load"] = df["passenger_load"].fillna(df["passenger_load"].median())

# 9. Create service period from scheduled departure hour.
def get_service_period(hour):
    if 7 <= hour < 10:
        return "Morning Peak"
    elif 10 <= hour < 16:
        return "Midday"
    elif 16 <= hour < 20:
        return "Evening Peak"
    return "Late Night"

df["departure_hour"] = df["scheduled_datetime"].dt.hour
df["service_period"] = df["departure_hour"].apply(get_service_period)

# 10. Hourly delay summary statistics
hourly_summary = df.groupby("departure_hour")["delay_minutes"].agg(
    trip_count="count", mean_delay="mean", median_delay="median",
    p90_delay=lambda values: values.quantile(0.90)
).reset_index()
print("\\nHourly delay summary:")
print(hourly_summary)

# 11. Route on-time performance: within +/-3 minutes; severe delay >15 minutes.
route_otp = df.groupby("route_code").agg(
    total_trips=("trip_id", "count"),
    on_time_trips=("delay_minutes", lambda x: (x.abs() <= 3).sum()),
    severe_delay_trips=("delay_minutes", lambda x: (x > 15).sum())
).reset_index()
route_otp["on_time_percent"] = (
    route_otp["on_time_trips"] / route_otp["total_trips"] * 100
).round(2)
route_otp["severe_delay_percent"] = (
    route_otp["severe_delay_trips"] / route_otp["total_trips"] * 100
).round(2)
print("\\nRoute OTP:")
print(route_otp)

# 12. Station bottleneck ranking: average delay and passenger throughput.
station_summary = df.groupby("station_name").agg(
    average_delay=("delay_minutes", "mean"),
    passenger_throughput=("passenger_load", "sum")
).sort_values("average_delay", ascending=False).reset_index()
print("\\nStation ranking:")
print(station_summary)

# 13. Pearson and Spearman correlation
pearson_corr = df[["passenger_load", "delay_minutes"]].corr(method="pearson").iloc[0, 1]
spearman_corr = df[["passenger_load", "delay_minutes"]].corr(method="spearman").iloc[0, 1]
print("\\nPearson correlation:", round(pearson_corr, 3))
print("Spearman correlation:", round(spearman_corr, 3))

# 14. Matplotlib hourly mean delay with standard deviation error bars.
hourly_plot = df.groupby("departure_hour")["delay_minutes"].agg(["mean", "std"]).reset_index()
hourly_plot["std"] = hourly_plot["std"].fillna(0)
plt.figure(figsize=(9, 5))
plt.errorbar(hourly_plot["departure_hour"], hourly_plot["mean"],
             yerr=hourly_plot["std"], marker="o", capsize=4)
plt.axhline(y=3, linestyle="--", label="3-minute threshold")
plt.xlabel("Scheduled departure hour")
plt.ylabel("Delay (minutes)")
plt.title("Average Transit Delay by Departure Hour")
plt.legend()
plt.tight_layout()
plt.savefig("../visualizations/hourly_delay_errorbar.png", dpi=150)
plt.close()

# 15. Seaborn route delay boxplot
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="route_code", y="delay_minutes")
plt.xlabel("Route")
plt.ylabel("Delay (minutes)")
plt.title("Delay Distribution by Route")
plt.tight_layout()
plt.savefig("../visualizations/route_delay_boxplot.png", dpi=150)
plt.close()

# 16. Passenger load vs delay, colored by service period
plt.figure(figsize=(9, 5))
sns.scatterplot(data=df, x="passenger_load", y="delay_minutes",
                hue="service_period")
sns.regplot(data=df, x="passenger_load", y="delay_minutes",
            scatter=False, color="black")
plt.xlabel("Passenger load")
plt.ylabel("Delay (minutes)")
plt.title("Passenger Load vs Transit Delay")
plt.tight_layout()
plt.savefig("../visualizations/passenger_load_vs_delay.png", dpi=150)
plt.close()

# Save cleaned data and summary tables
os.makedirs("../output", exist_ok=True)
df.to_csv("../output/transit_logs_cleaned.csv", index=False)
hourly_summary.to_csv("../output/hourly_delay_summary.csv", index=False)
route_otp.to_csv("../output/route_otp_summary.csv", index=False)
station_summary.to_csv("../output/station_bottleneck_ranking.csv", index=False)

print("\\nCleaning complete. Cleaned rows:", len(df))
print("Files saved in output/ and visualizations/.")
