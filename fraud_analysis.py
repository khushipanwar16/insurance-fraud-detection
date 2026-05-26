from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, count, sum, avg, max, min,
    round, expr
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import os

# ════════════════════════════════════════════
# 1. SPARK SESSION
# ════════════════════════════════════════════
spark = SparkSession.builder \
    .appName("InsuranceClaimsFraudDetection") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

print("=" * 50)
print("  Insurance Claims Fraud Detection Engine")
print(f"  Spark Version: {spark.version}")
print("=" * 50)


# ════════════════════════════════════════════
# 2. LOAD DATA
# ════════════════════════════════════════════
df = spark.read.csv(
    "data/insurance_claims.csv",
    header=True,
    inferSchema=False        # ← read all as string first to safely handle '?'
)

print(f"\n📦 Raw Dataset: {df.count()} rows | {len(df.columns)} columns")
df.printSchema()
df.show(5, truncate=False)


# ════════════════════════════════════════════
# 3. DATA CLEANING
# ════════════════════════════════════════════

# Replace '?' with None safely (all columns are strings now)
for c in df.columns:
    df = df.withColumn(c, when(col(c) == '?', None).otherwise(col(c)))

# Now cast numeric columns to correct types
df = df.withColumn("total_claim_amount",        col("total_claim_amount").cast("int")) \
       .withColumn("injury_claim",              col("injury_claim").cast("int")) \
       .withColumn("property_claim",            col("property_claim").cast("int")) \
       .withColumn("vehicle_claim",             col("vehicle_claim").cast("int")) \
       .withColumn("incident_hour_of_the_day",  col("incident_hour_of_the_day").cast("int")) \
       .withColumn("witnesses",                 col("witnesses").cast("int")) \
       .withColumn("bodily_injuries",           col("bodily_injuries").cast("int")) \
       .withColumn("months_as_customer",        col("months_as_customer").cast("int")) \
       .withColumn("age",                       col("age").cast("int"))

# Drop duplicates
df = df.dropDuplicates()

# Drop rows with nulls in critical columns
df = df.dropna(subset=['fraud_reported', 'total_claim_amount', 'incident_type'])

# Drop the extra empty column _c39 if it exists
if '_c39' in df.columns:
    df = df.drop('_c39')

# Convert fraud_reported Y/N → 1/0
df = df.withColumn(
    "fraud_label",
    when(col("fraud_reported") == "Y", 1).otherwise(0)
)

fraud_count     = df.filter(col("fraud_label") == 1).count()
non_fraud_count = df.filter(col("fraud_label") == 0).count()
total           = df.count()

print(f"\n✅ After Cleaning : {total} rows")
print(f"   Fraud Cases    : {fraud_count}")
print(f"   Non-Fraud Cases: {non_fraud_count}")
print(f"   Fraud Rate     : {fraud_count/total*100:.2f}%")

# Create output directories
os.makedirs("output/charts", exist_ok=True)


# ════════════════════════════════════════════
# 4. ANALYTICS & CHARTS
# ════════════════════════════════════════════

# ── 4.1  FRAUD vs NON-FRAUD DISTRIBUTION ──────────────────────
fraud_dist = df.groupBy("fraud_label").count().orderBy("fraud_label")
fraud_pdf  = fraud_dist.toPandas()
fraud_pdf['label'] = fraud_pdf['fraud_label'].map({0: 'Non-Fraud', 1: 'Fraud'})

fig, ax = plt.subplots(figsize=(7, 5))
colors = ['#2196F3', '#F44336']
bars   = ax.bar(fraud_pdf['label'], fraud_pdf['count'], color=colors, edgecolor='black', width=0.5)
for bar, val in zip(bars, fraud_pdf['count']):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 5, str(val),
            ha='center', fontsize=12, fontweight='bold')
ax.set_title('Fraud vs Non-Fraud Distribution', fontsize=14, fontweight='bold')
ax.set_ylabel('Number of Claims')
plt.tight_layout()
plt.savefig("output/charts/01_fraud_distribution.png", dpi=150)
plt.close()
print("\n✅ Chart 1 saved : Fraud Distribution")


# ── 4.2  FRAUD BY INCIDENT TYPE ───────────────────────────────
incident_df = df.groupBy("incident_type", "fraud_label") \
    .count().toPandas()

fraud_inc   = incident_df[incident_df['fraud_label'] == 1].set_index('incident_type')
no_fraud_inc= incident_df[incident_df['fraud_label'] == 0].set_index('incident_type')
types       = fraud_inc.index.tolist()
x           = range(len(types))
w           = 0.35

fig, ax = plt.subplots(figsize=(11, 6))
ax.bar([i - w/2 for i in x], no_fraud_inc.loc[types, 'count'],
       w, label='Non-Fraud', color='#2196F3', edgecolor='black')
ax.bar([i + w/2 for i in x], fraud_inc.loc[types, 'count'],
       w, label='Fraud', color='#F44336', edgecolor='black')
ax.set_xticks(list(x))
ax.set_xticklabels(types, rotation=15, ha='right')
ax.set_title('Fraud Distribution by Incident Type', fontsize=14, fontweight='bold')
ax.set_ylabel('Number of Claims')
ax.legend()
plt.tight_layout()
plt.savefig("output/charts/02_fraud_by_incident_type.png", dpi=150)
plt.close()
print("✅ Chart 2 saved : Fraud by Incident Type")


# ── 4.3  FRAUD RATE BY INCIDENT SEVERITY ──────────────────────
severity_df = df.groupBy("incident_severity") \
    .agg(
        count("*").alias("total"),
        sum("fraud_label").alias("fraud_count")
    ) \
    .withColumn("fraud_rate", round((col("fraud_count") / col("total")) * 100, 2)) \
    .orderBy("fraud_rate", ascending=False) \
    .toPandas()

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(severity_df['incident_severity'],
              severity_df['fraud_rate'],
              color='#FF5722', edgecolor='black')
for bar, val in zip(bars, severity_df['fraud_rate']):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.3, f"{val}%",
            ha='center', fontsize=11)
ax.set_title('Fraud Rate by Incident Severity', fontsize=14, fontweight='bold')
ax.set_ylabel('Fraud Rate (%)')
ax.set_xlabel('Incident Severity')
plt.tight_layout()
plt.savefig("output/charts/03_fraud_rate_by_severity.png", dpi=150)
plt.close()
print("✅ Chart 3 saved : Fraud Rate by Severity")


# ── 4.4  AVERAGE CLAIM AMOUNT: FRAUD vs NON-FRAUD ─────────────
claim_stats = df.groupBy("fraud_label") \
    .agg(round(avg("total_claim_amount"), 2).alias("avg_claim")) \
    .toPandas()
claim_stats['label'] = claim_stats['fraud_label'].map({0: 'Non-Fraud', 1: 'Fraud'})

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(claim_stats['label'], claim_stats['avg_claim'],
              color=['#2196F3', '#F44336'], edgecolor='black', width=0.4)
for bar, val in zip(bars, claim_stats['avg_claim']):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 100,
            f"${val:,.0f}", ha='center', fontsize=12, fontweight='bold')
ax.set_title('Average Claim Amount: Fraud vs Non-Fraud', fontsize=14, fontweight='bold')
ax.set_ylabel('Average Claim Amount ($)')
plt.tight_layout()
plt.savefig("output/charts/04_avg_claim_amount.png", dpi=150)
plt.close()
print("✅ Chart 4 saved : Average Claim Amount")


# ── 4.5  FRAUD RATE BY POLICY STATE ───────────────────────────
state_df = df.groupBy("policy_state") \
    .agg(
        count("*").alias("total"),
        sum("fraud_label").alias("fraud_count")
    ) \
    .withColumn("fraud_rate", round((col("fraud_count") / col("total")) * 100, 2)) \
    .orderBy("fraud_rate", ascending=False) \
    .toPandas()

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(state_df['policy_state'], state_df['fraud_rate'],
       color='#9C27B0', edgecolor='black')
for bar, val in zip(ax.patches, state_df['fraud_rate']):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.3, f"{val}%",
            ha='center', fontsize=10)
ax.set_title('Fraud Rate by Policy State', fontsize=14, fontweight='bold')
ax.set_ylabel('Fraud Rate (%)')
ax.set_xlabel('Policy State')
plt.tight_layout()
plt.savefig("output/charts/05_fraud_by_state.png", dpi=150)
plt.close()
print("✅ Chart 5 saved : Fraud by Policy State")


# ── 4.6  FRAUD RATE BY HOUR OF DAY ────────────────────────────
hour_df = df.groupBy("incident_hour_of_the_day") \
    .agg(
        count("*").alias("total"),
        sum("fraud_label").alias("fraud_count")
    ) \
    .withColumn("fraud_rate", round((col("fraud_count") / col("total")) * 100, 2)) \
    .orderBy("incident_hour_of_the_day") \
    .toPandas()

fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(hour_df['incident_hour_of_the_day'], hour_df['fraud_rate'],
        marker='o', color='#FF5722', linewidth=2, markersize=6)
ax.fill_between(hour_df['incident_hour_of_the_day'],
                hour_df['fraud_rate'], alpha=0.2, color='#FF5722')
ax.set_title('Fraud Rate by Hour of Day', fontsize=14, fontweight='bold')
ax.set_ylabel('Fraud Rate (%)')
ax.set_xlabel('Hour of Day (0 = Midnight, 23 = 11 PM)')
ax.set_xticks(range(0, 24))
ax.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig("output/charts/06_fraud_by_hour.png", dpi=150)
plt.close()
print("✅ Chart 6 saved : Fraud Rate by Hour")


# ── 4.7  FRAUD RATE BY VEHICLE MAKE (TOP 10) ──────────────────
vehicle_df = df.groupBy("auto_make") \
    .agg(
        count("*").alias("total"),
        sum("fraud_label").alias("fraud_count")
    ) \
    .withColumn("fraud_rate", round((col("fraud_count") / col("total")) * 100, 2)) \
    .orderBy("fraud_count", ascending=False) \
    .limit(10) \
    .toPandas()

fig, ax = plt.subplots(figsize=(12, 5))
cmap   = plt.cm.RdYlGn_r
colors = [cmap(i / len(vehicle_df)) for i in range(len(vehicle_df))]
bars   = ax.bar(vehicle_df['auto_make'], vehicle_df['fraud_rate'],
                color=colors, edgecolor='black')
for bar, val in zip(bars, vehicle_df['fraud_rate']):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.3, f"{val}%",
            ha='center', fontsize=10)
ax.set_title('Fraud Rate by Vehicle Make (Top 10)', fontsize=14, fontweight='bold')
ax.set_ylabel('Fraud Rate (%)')
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("output/charts/07_fraud_by_vehicle.png", dpi=150)
plt.close()
print("✅ Chart 7 saved : Fraud by Vehicle Make")


# ── 4.8  FRAUD RATE BY NUMBER OF WITNESSES ────────────────────
witness_df = df.groupBy("witnesses") \
    .agg(
        count("*").alias("total"),
        sum("fraud_label").alias("fraud_count")
    ) \
    .withColumn("fraud_rate", round((col("fraud_count") / col("total")) * 100, 2)) \
    .orderBy("witnesses") \
    .toPandas()

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(witness_df['witnesses'].astype(str),
              witness_df['fraud_rate'],
              color='#00BCD4', edgecolor='black')
for bar, val in zip(bars, witness_df['fraud_rate']):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.3, f"{val}%",
            ha='center', fontsize=11)
ax.set_title('Fraud Rate by Number of Witnesses', fontsize=14, fontweight='bold')
ax.set_ylabel('Fraud Rate (%)')
ax.set_xlabel('Number of Witnesses')
plt.tight_layout()
plt.savefig("output/charts/08_fraud_by_witnesses.png", dpi=150)
plt.close()
print("✅ Chart 8 saved : Fraud by Witnesses")


# ── 4.9  FRAUD BY AUTHORITIES CONTACTED ───────────────────────
auth_df = df.groupBy("authorities_contacted") \
    .agg(
        count("*").alias("total"),
        sum("fraud_label").alias("fraud_count")
    ) \
    .withColumn("fraud_rate", round((col("fraud_count") / col("total")) * 100, 2)) \
    .orderBy("fraud_rate", ascending=False) \
    .toPandas()

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(auth_df['authorities_contacted'],
              auth_df['fraud_rate'],
              color='#FF9800', edgecolor='black')
for bar, val in zip(bars, auth_df['fraud_rate']):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.3, f"{val}%",
            ha='center', fontsize=11)
ax.set_title('Fraud Rate by Authorities Contacted', fontsize=14, fontweight='bold')
ax.set_ylabel('Fraud Rate (%)')
ax.set_xlabel('Authority Type')
plt.tight_layout()
plt.savefig("output/charts/09_fraud_by_authority.png", dpi=150)
plt.close()
print("✅ Chart 9 saved : Fraud by Authorities Contacted")


# ── 4.10  CLAIM BREAKDOWN: INJURY vs PROPERTY vs VEHICLE ──────
claim_breakdown = df.groupBy("fraud_label") \
    .agg(
        round(avg("injury_claim"),   2).alias("avg_injury_claim"),
        round(avg("property_claim"), 2).alias("avg_property_claim"),
        round(avg("vehicle_claim"),  2).alias("avg_vehicle_claim")
    ).toPandas()
claim_breakdown['label'] = claim_breakdown['fraud_label'].map({0: 'Non-Fraud', 1: 'Fraud'})

x      = range(len(claim_breakdown))
width  = 0.25
fig, ax = plt.subplots(figsize=(9, 6))
ax.bar([i - width     for i in x], claim_breakdown['avg_injury_claim'],
       width, label='Injury Claim',   color='#E91E63', edgecolor='black')
ax.bar([i             for i in x], claim_breakdown['avg_property_claim'],
       width, label='Property Claim', color='#3F51B5', edgecolor='black')
ax.bar([i + width     for i in x], claim_breakdown['avg_vehicle_claim'],
       width, label='Vehicle Claim',  color='#4CAF50', edgecolor='black')
ax.set_xticks(list(x))
ax.set_xticklabels(claim_breakdown['label'])
ax.set_title('Avg Claim Breakdown by Type: Fraud vs Non-Fraud',
             fontsize=13, fontweight='bold')
ax.set_ylabel('Average Amount ($)')
ax.legend()
plt.tight_layout()
plt.savefig("output/charts/10_claim_breakdown.png", dpi=150)
plt.close()
print("✅ Chart 10 saved: Claim Breakdown by Type")


# ════════════════════════════════════════════
# 5. SUMMARY STATS → CSV
# ════════════════════════════════════════════
avg_fraud     = df.filter(col("fraud_label") == 1) \
    .agg(round(avg("total_claim_amount"), 2)).collect()[0][0]
avg_non_fraud = df.filter(col("fraud_label") == 0) \
    .agg(round(avg("total_claim_amount"), 2)).collect()[0][0]

summary = {
    "Total Claims":                   total,
    "Fraud Claims":                   fraud_count,
    "Non-Fraud Claims":               non_fraud_count,
    "Fraud Rate (%)":                 float(f"{fraud_count / total * 100:.2f}"),
    "Avg Claim Amount (Fraud $)":     avg_fraud,
    "Avg Claim Amount (Non-Fraud $)": avg_non_fraud,
}

summary_df = pd.DataFrame(list(summary.items()), columns=["Metric", "Value"])
summary_df.to_csv("output/summary_stats.csv", index=False)

print("\n" + "=" * 50)
print("  SUMMARY STATS")
print("=" * 50)
print(summary_df.to_string(index=False))


# ════════════════════════════════════════════
# 6. SAVE CLEANED DATA AS PARQUET
# ════════════════════════════════════════════
df.toPandas().to_csv("output/cleaned_fraud_data.csv", index=False)
print("\n✅ Cleaned dataset saved as CSV → output/cleaned_fraud_data.csv")


# ════════════════════════════════════════════
# 7. DONE
# ════════════════════════════════════════════
print("\n🎉 All done! Check output/charts/ for all 10 charts.")
spark.stop()