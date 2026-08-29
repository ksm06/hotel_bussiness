"""
Investigate Hotel Business using Data Visualization
Script: hotel.py
Includes: Data Preprocessing, Exploratory Analysis, and Automated Chart Exports
"""

import os
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# CONFIGURATION & DIRECTORY SETUP
# ------------------------------------------------------------------
os.makedirs("assets", exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
sns.set_palette("tab10")

# ==================================================================
# STAGE 1: DATA PREPROCESSING
# ==================================================================

# 1.1 Load dataset
df = pd.read_csv("hotel_bookings_data.csv")
print("=== 1.1 Initial Data Overview ===")
print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns\n")

# 1.2 Handle Missing Values
print("=== 1.2 Missing Value Assessment ===")
print("Missing values before cleaning:\n", df.isnull().sum()[df.isnull().sum() > 0])

# Impute company & agent with 0 (indicates direct or non-agent booking)
df["company"] = df["company"].fillna(0)
df["agent"] = df["agent"].fillna(0)

# Impute children with 0
df["children"] = df["children"].fillna(0)

# Impute city with 'Unknown'
df["city"] = df["city"].fillna("Unknown")

# 1.3 Handle Inconsistent / Undefined Values
# Map 'Undefined' meal entries to 'SC' (Self Catering)
df["meal"] = df["meal"].replace("Undefined", "SC")

# 1.4 Handle Duplicate Records
initial_rows = len(df)
df = df.drop_duplicates().copy()
print(f"\nRemoved {initial_rows - len(df)} duplicate records. Remaining rows: {len(df)}")

# 1.5 Anomaly Filtering
# Filter out records with 0 total guests
df["total_guests"] = df["adults"] + df["children"] + df["babies"]
df = df[df["total_guests"] > 0]

# Filter out negative or extreme ADR outliers
df = df[(df["adr"] >= 0) & (df["adr"] < 5000)]

# Feature Engineering: Total stay duration in nights
df["total_stay_nights"] = df["stays_in_weekend_nights"] + df["stays_in_weekdays_nights"]

print(f"Cleaned dataset shape: {df.shape[0]} rows, {df.shape[1]} columns\n")


# ==================================================================
# STAGE 2: DATA ANALYSIS & VISUALIZATIONS
# ==================================================================

# ------------------------------------------------------------------
# 2.1 Monthly Booking Analysis by Hotel Type
# ------------------------------------------------------------------

# 2.1.1 Share of Bookings by Hotel Type
hotel_share = df["hotel"].value_counts(normalize=True) * 100
print("Booking Share (%):\n", hotel_share)

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(hotel_share.index, hotel_share.values, color=["#1f77b4", "#ff7f0e"], width=0.5)
ax.set_title("2.1.1 Share of Bookings by Hotel Type", fontsize=13, fontweight="bold")
ax.set_xlabel("Hotel Type", fontsize=11)
ax.set_ylabel("Percentage of Total Bookings (%)", fontsize=11)
ax.set_ylim(0, 100)

for bar in bars:
    height = bar.get_height()
    ax.annotate(f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center", fontsize=10, fontweight="bold")

plt.tight_layout()
plt.savefig("assets/01_booking_share_by_hotel.png", dpi=300, bbox_inches="tight")
plt.show()

# 2.1.2 Monthly Booking Volume Trend
month_order = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
]

monthly_bookings = (
    df.groupby(["arrival_date_month", "hotel"])["hotel"]
    .count()
    .unstack()
    .reindex(month_order)
)

plt.figure(figsize=(12, 5))
for col in monthly_bookings.columns:
    plt.plot(monthly_bookings.index, monthly_bookings[col], marker="o", linewidth=2.5, label=col)
plt.title("2.1.2 Monthly Booking Volume by Hotel Type", fontsize=13, fontweight="bold")
plt.xlabel("Arrival Month", fontsize=11)
plt.ylabel("Number of Bookings", fontsize=11)
plt.xticks(rotation=45)
plt.legend(title="Hotel Type")
plt.tight_layout()
plt.savefig("assets/02_monthly_booking_trends.png", dpi=300, bbox_inches="tight")
plt.show()


# ------------------------------------------------------------------
# 2.2 Impact of Stay Duration on Cancellation Rate
# ------------------------------------------------------------------

# 2.2.1 Overall Cancellation Rate by Hotel Type
cancel_rate_hotel = df.groupby("hotel")["is_canceled"].mean() * 100
print("\nCancellation Rate (%):\n", cancel_rate_hotel)

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(cancel_rate_hotel.index, cancel_rate_hotel.values, color=["#1f77b4", "#ff7f0e"], width=0.5)
ax.set_title("2.2.1 Overall Cancellation Rate by Hotel Type", fontsize=13, fontweight="bold")
ax.set_xlabel("Hotel Type", fontsize=11)
ax.set_ylabel("Cancellation Rate (%)", fontsize=11)
ax.set_ylim(0, 50)

for bar in bars:
    height = bar.get_height()
    ax.annotate(f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center", fontsize=10, fontweight="bold")

plt.tight_layout()
plt.savefig("assets/03_cancellation_rate_by_hotel.png", dpi=300, bbox_inches="tight")
plt.show()

# 2.2.2 Cancellation Rate vs Total Stay Duration (Nights <= 14)
stay_analysis = (
    df[df["total_stay_nights"] <= 14]
    .groupby(["total_stay_nights", "hotel"])["is_canceled"]
    .agg(cancellation_rate="mean", total_bookings="count")
    .reset_index()
)
stay_analysis["cancellation_rate"] *= 100

plt.figure(figsize=(12, 5))
sns.lineplot(
    data=stay_analysis,
    x="total_stay_nights",
    y="cancellation_rate",
    hue="hotel",
    marker="o",
    linewidth=2.5
)
plt.title("2.2.2 Impact of Stay Duration on Cancellation Rate (Up to 14 Nights)", fontsize=13, fontweight="bold")
plt.xlabel("Total Stay Duration (Nights)", fontsize=11)
plt.ylabel("Cancellation Rate (%)", fontsize=11)
plt.xticks(range(0, 15))
plt.legend(title="Hotel Type")
plt.tight_layout()
plt.savefig("assets/04_stay_duration_vs_cancellation.png", dpi=300, bbox_inches="tight")
plt.show()


# ------------------------------------------------------------------
# 2.3 Impact of Lead Time on Cancellation Rate
# ------------------------------------------------------------------

# 2.3.1 Bin Lead Time into 30-day buckets
bins = [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360, np.inf]
labels = [
    "0-30", "31-60", "61-90", "91-120", "121-150", "151-180",
    "181-210", "211-240", "241-270", "271-300", "301-330", "331-360", "360+"
]

df["lead_time_group"] = pd.cut(df["lead_time"], bins=bins, labels=labels, right=True, include_lowest=True)

lead_time_analysis = (
    df.groupby(["lead_time_group", "hotel"])["is_canceled"]
    .agg(cancellation_rate="mean", booking_count="count")
    .reset_index()
)
lead_time_analysis["cancellation_rate"] *= 100

plt.figure(figsize=(14, 5))
sns.barplot(
    data=lead_time_analysis,
    x="lead_time_group",
    y="cancellation_rate",
    hue="hotel",
    palette=["#1f77b4", "#ff7f0e"]
)
plt.title("2.3.1 Cancellation Rate across Lead Time Intervals", fontsize=13, fontweight="bold")
plt.xlabel("Lead Time Bins (Days)", fontsize=11)
plt.ylabel("Cancellation Rate (%)", fontsize=11)
plt.xticks(rotation=45)
plt.legend(title="Hotel Type")
plt.tight_layout()
plt.savefig("assets/05_lead_time_vs_cancellation.png", dpi=300, bbox_inches="tight")
plt.show()