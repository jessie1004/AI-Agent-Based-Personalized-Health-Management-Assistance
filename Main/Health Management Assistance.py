import os
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

DATA_PATH = "Smart Healthcare - Daily Lifestyle Dataset (Wearable device).csv"
REPORT_DIR = "user_reports"

from dotenv import load_dotenv

os.makedirs(REPORT_DIR, exist_ok=True)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("Please set GOOGLE_API_KEY")


# Data Cleaning

df = pd.read_csv(DATA_PATH)

df["Gender"] = (
    df["Gender"]
    .astype(str)
    .str.strip()
    .str.lower()
    .replace({
        "m": "m",
        "man": "m",
        "male": "m",
        "f": "f",
        "female": "f",
        "woman": "f"
    })
)

df = df.sort_values(by=["ID", "Day"])
df.info()

# Feature Engineering
# Divide Blood Pressure
df[['Systolic', 'Diastolic']] = df['Blood Pressure'].str.split('/', expand=True).astype(int)
df.drop(columns=['Blood Pressure'], inplace=True)

# Mean Arterial Pressure (MAP) - Cardio
df["MAP"] = df["Diastolic"] + (df["Systolic"] - df["Diastolic"]) / 3  
# Pulse Pressure (PP)
df["PP"] = df["Systolic"] - df["Diastolic"]

df.info()

df["Gender_num"] = df["Gender"].map({"m": 1, "f": 0})
df.describe()

def clean_user_outliers(df, colname):

    cleaned_df = df.copy()

    cleaned_df[colname] = cleaned_df[colname].astype(float)

    for uid, user_df in cleaned_df.groupby("ID"):
        vals = user_df[colname]

        # --- IQR bounds ---
        Q1 = vals.quantile(0.25)
        Q3 = vals.quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        mask = (vals < lower) | (vals > upper)

        if mask.sum() == 0:
            continue

        normal_vals = vals[~mask]

        if len(normal_vals) == 0:
            replacement = cleaned_df[colname].median()
        else:
            replacement = normal_vals.mean()

        cleaned_df.loc[user_df.index[mask], colname] = float(replacement)

    return cleaned_df


df_clean = clean_user_outliers(df, "Sleep Duration (minutes)")
df_clean = clean_user_outliers(df_clean, "Screen Time (minute)")

df_clean.info()

df_clean.describe()

# Only keep numeric columns for correlation
numeric_cols = df_clean.select_dtypes(include=[np.number]).columns

# But exclude ID because it's also numeric but not a feature
numeric_cols = [c for c in numeric_cols if c not in ["ID"]]

corr = df_clean[numeric_cols].corr()

import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(14, 10))
sns.heatmap(corr, cmap="coolwarm", annot=False)
plt.title("Feature Correlation (Numeric Only)")
plt.show()

# Step Count has high correlation with Distance Travel, only select one (Step)


CARDIO_FEATURES = [
    "Heart Rate (BPM)",
    "MAP",
    "PP",
]

ACTIVITY_FEATURES = [
    "Step Count",
    "Screen Time (minute)",
    "Earphone Time (minute)",
]

SLEEP_FEATURES = [
    "Sleep Duration (minutes)"
]

ALL_FEATURES = CARDIO_FEATURES + ACTIVITY_FEATURES + SLEEP_FEATURES


agg_rows = []

for uid, user_df in df_clean.groupby("ID"):
    row = {
        "ID": uid,
        "Gender": user_df["Gender"].iloc[0],
        "Age": user_df["Age (years)"].iloc[0],
        "BMI": user_df["BMI"].iloc[0],
    }

    for f in ALL_FEATURES:
        vals = user_df[f].values.astype(float)

        # stats
        row[f + "_mean"] = float(np.mean(vals))
        row[f + "_std"] = float(np.std(vals))

    agg_rows.append(row)

agg_df = pd.DataFrame(agg_rows)
print(f"Aggregated features computed for {len(agg_df)} users.")

agg_df.info()

agg_df.describe()

agg_df.head()

new_cols = agg_df.select_dtypes(include=[np.number]).columns

new_cols = [c for c in new_cols if c not in ["ID"]]

corr_new = agg_df[new_cols].corr()

plt.figure(figsize=(14, 10))
sns.heatmap(corr_new, cmap="coolwarm", annot=False)
plt.title("Feature Correlation (New)")
plt.show()

CLUSTER_FEATURES = [
    "Step Count_mean", "Step Count_std",
    "Sleep Duration (minutes)_mean","Sleep Duration (minutes)_std",
    "Heart Rate (BPM)_mean","Heart Rate (BPM)_std",
    "Screen Time (minute)_mean","Screen Time (minute)_std",
    "Earphone Time (minute)_mean","Earphone Time (minute)_std",
    "MAP_mean","MAP_std",
    "PP_mean","PP_std",
]

X = agg_df[CLUSTER_FEATURES].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

K_range = range(2, 8)
sil_scores = []

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42)
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    sil_scores.append(sil)

best_k = K_range[np.argmax(sil_scores)]
print(f"Best K = {best_k}, Silhouette = {max(sil_scores):.3f}")

kmeans = KMeans(n_clusters=best_k, random_state=42)
agg_df["Cluster"] = kmeans.fit_predict(X_scaled)

plt.figure(figsize=(7,5))
plt.plot(list(K_range), sil_scores, marker='o', linewidth=2)
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score vs Number of Clusters")
plt.grid(True)
plt.show()

inertia_scores = []

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X_scaled)
    inertia_scores.append(km.inertia_)

plt.figure(figsize=(7,5))
plt.plot(list(K_range), inertia_scores, marker='o', linewidth=2)
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia (Within-Cluster Sum of Squares)")
plt.title("Elbow Method")
plt.grid(True)
plt.show()

from sklearn.decomposition import PCA


pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

agg_df["PCA1"] = X_pca[:, 0]
agg_df["PCA2"] = X_pca[:, 1]

plt.figure(figsize=(8, 6))

for cluster_id in sorted(agg_df["Cluster"].unique()):
    subset = agg_df[agg_df["Cluster"] == cluster_id]
    plt.scatter(subset["PCA1"], subset["PCA2"],
                label=f"Cluster {cluster_id}", alpha=0.7, s=60)

plt.title("PCA Visualization of Clusters (k=2)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.legend()
plt.grid(True)
plt.show()

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

final_labels = agg_df["Cluster"].values

sil = silhouette_score(X_scaled, final_labels)
dbi = davies_bouldin_score(X_scaled, final_labels)
ch = calinski_harabasz_score(X_scaled, final_labels)

print(f"Silhouette Score:          {sil:.4f}")
print(f"Davies-Bouldin Index:      {dbi:.4f}")
print(f"Calinski-Harabasz Score:   {ch:.4f}")

cluster_means = agg_df.groupby("Cluster")[CLUSTER_FEATURES].mean().round(2)
display(cluster_means)

# Hierarchical Multi-Dimensional Clustering

#Activity Feature Set
ACTIVITY_COLS = [
    "Step Count_mean",
    "Step Count_std",
    "Screen Time (minute)_mean",
    "Screen Time (minute)_std",
    "Earphone Time (minute)_mean",
    "Earphone Time (minute)_std", 
]

#Sleep Feature Set
SLEEP_COLS = [
    "Sleep Duration (minutes)_mean",
    "Sleep Duration (minutes)_std",
]

#Cardio / Stress Feature Set
CARDIO_COLS = [
    "Heart Rate (BPM)_mean",
    "Heart Rate (BPM)_std",
    "MAP_mean",
    "MAP_std",
    "PP_mean",
    "PP_std",
]


from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import numpy as np

def run_kmeans_auto(df, feature_cols, k_range=range(2, 7)):
    
    X = df[feature_cols].values
    X_scaled = StandardScaler().fit_transform(X)

    sil_scores = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        sil_scores.append(sil)

    best_k = k_range[np.argmax(sil_scores)]
    print(f"[{feature_cols[0].split('_')[0]}] Best K = {best_k}, Silhouette = {max(sil_scores):.4f}")

    final_model = KMeans(n_clusters=best_k, random_state=42)
    final_labels = final_model.fit_predict(X_scaled)

    return best_k, final_labels



# Activity Cluster
best_k_act, labels_act = run_kmeans_auto(agg_df, ACTIVITY_COLS)
agg_df["ActivityCluster"] = labels_act

# Sleep Cluster
best_k_sleep, labels_sleep = run_kmeans_auto(agg_df, SLEEP_COLS)
agg_df["SleepCluster"] = labels_sleep

# Cardio Cluster
best_k_cardio, labels_cardio = run_kmeans_auto(agg_df, CARDIO_COLS)
agg_df["CardioCluster"] = labels_cardio



def show_association(main_col, sub_col):
    ct = pd.crosstab(agg_df[main_col], agg_df[sub_col], normalize="index")
    print(f"\nAssociation: P({sub_col} | {main_col})")
    display(ct)

show_association("Cluster", "ActivityCluster")
show_association("Cluster", "SleepCluster")
show_association("Cluster", "CardioCluster")

def plot_association_heatmap(main_col, sub_col, title):
    ct = pd.crosstab(
        agg_df[main_col],
        agg_df[sub_col],
        normalize="index"
    )

    plt.figure(figsize=(7, 4))
    sns.heatmap(
        ct,
        annot=True,
        fmt=".2f",
        cmap="Blues"
    )
    plt.xlabel(sub_col)
    plt.ylabel(main_col)
    plt.title(title)
    plt.tight_layout()
    plt.show()

plot_association_heatmap("Cluster", "ActivityCluster",
                         "P(Activity Sub-cluster | Lifestyle Cluster)")
plot_association_heatmap("Cluster", "SleepCluster",
                         "P(Sleep Sub-cluster | Lifestyle Cluster)")
plot_association_heatmap("Cluster", "CardioCluster",
                         "P(Cardio Sub-cluster | Lifestyle Cluster)")


agg_df[["ID", "Cluster", "ActivityCluster", "SleepCluster", "CardioCluster"]].head()

def plot_subcluster_pca(df, feature_cols, label_col, title):
    # Step 1: PCA to 2D
    X = df[feature_cols].values
    X_scaled = StandardScaler().fit_transform(X)

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    df["PCA1_tmp"] = X_pca[:, 0]
    df["PCA2_tmp"] = X_pca[:, 1]

    # Step 2: Plot
    plt.figure(figsize=(8, 6))

    for lab in sorted(df[label_col].unique()):
        subset = df[df[label_col] == lab]
        plt.scatter(subset["PCA1_tmp"], subset["PCA2_tmp"],
                    s=60, alpha=0.7, label=f"{label_col}: {lab}")

    plt.title(f"{title} — PCA Visualization")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.grid(True)
    plt.legend()
    plt.show()

    # Cleanup temp columns
    df.drop(columns=["PCA1_tmp", "PCA2_tmp"], inplace=True)


# Activity Sub-Cluster
plot_subcluster_pca(
    agg_df,
    ACTIVITY_COLS,
    "ActivityCluster",
    "Activity Behavior Sub-Clustering"
)

# Sleep Sub-Cluster
plot_subcluster_pca(
    agg_df,
    SLEEP_COLS,
    "SleepCluster",
    "Sleep Pattern Sub-Clustering"
)

# Cardio Sub-Cluster
plot_subcluster_pca(
    agg_df,
    CARDIO_COLS,
    "CardioCluster",
    "Cardio Health Sub-Clustering"
)

def eval_cluster(df, feature_cols, label_col):
    X = df[feature_cols].values
    X_scaled = StandardScaler().fit_transform(X)
    labels = df[label_col].values

    sil = silhouette_score(X_scaled, labels)
    dbi = davies_bouldin_score(X_scaled, labels)
    ch = calinski_harabasz_score(X_scaled, labels)

    print(f"Silhouette Score:          {sil:.4f}")
    print(f"Davies-Bouldin Index:      {dbi:.4f}")
    print(f"Calinski-Harabasz Score:   {ch:.4f}")

    print("\nCluster Summary:")
    display(df.groupby(label_col)[feature_cols].mean())



eval_cluster(agg_df, ACTIVITY_COLS, "ActivityCluster")
eval_cluster(agg_df, SLEEP_COLS, "SleepCluster")
eval_cluster(agg_df, CARDIO_COLS, "CardioCluster")


# Gemini

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
import pandas as pd
import re

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    max_retries=1,
    temperature=0.2,
    max_output_tokens=2048,
    google_api_key=GOOGLE_API_KEY
)


def build_cluster_summary(df, label_col, feature_cols):
    summary = []
    for cid, group in df.groupby(label_col):
        avg = group[feature_cols].mean().round(2)
        lines = "\n".join([f"{k}: {v}" for k, v in avg.items()])
        summary.append((cid, lines))
    return summary

def batch_cluster_naming(cluster_type, summary_list):

    cluster_blocks = ""
    for cid, summary in summary_list:
        cluster_blocks += f"\n\n### Cluster {cid}\n{summary}"

    prompt = f"""
You are a senior wearable-health clustering analyst.
For the following clusters, generate a short descriptive name 
and a 1–2 sentence definition.

Cluster Type: {cluster_type}

For each cluster, output EXACTLY this format:

Cluster <id>:
Cluster Name: <name>
Cluster Definition: <definition>

Here are the cluster summaries:
{cluster_blocks}
"""

    response = llm.invoke(prompt)

    # --- FIX: Ensure text is always a string ---
    if hasattr(response, "text"):
        text = response.text
        if callable(text):     # If response.text is a method
            text = text()
    else:
        text = response.get("text", str(response))

    # --- parse output ---
    results = []
    pattern = r"Cluster\s+(\d+):\s*Cluster Name:\s*(.+?)\s*Cluster Definition:\s*(.+?)(?=\nCluster|\Z)"
    matches = re.findall(pattern, text, flags=re.S)

    for cid, name, definition in matches:
        results.append({
            "Cluster_ID": int(cid),
            f"{cluster_type}_Name": name.strip(),
            f"{cluster_type}_Definition": definition.strip()
        })

    return pd.DataFrame(results)

lifestyle_summaries = build_cluster_summary(agg_df, "Cluster", CLUSTER_FEATURES)
lifestyle_df = batch_cluster_naming("Lifestyle", lifestyle_summaries)
lifestyle_df.rename(columns={"Cluster_ID": "Cluster"}, inplace=True)

agg_df = agg_df.merge(lifestyle_df, on="Cluster", how="left")

activity_summaries = build_cluster_summary(agg_df, "ActivityCluster", ACTIVITY_COLS)
activity_df = batch_cluster_naming("Activity", activity_summaries)
activity_df.rename(columns={"Cluster_ID": "ActivityCluster"}, inplace=True)

agg_df = agg_df.merge(activity_df, on="ActivityCluster", how="left")

sleep_summaries = build_cluster_summary(agg_df, "SleepCluster", SLEEP_COLS)
sleep_df = batch_cluster_naming("Sleep", sleep_summaries)
sleep_df.rename(columns={"Cluster_ID": "SleepCluster"}, inplace=True)

agg_df = agg_df.merge(sleep_df, on="SleepCluster", how="left")

cardio_summaries = build_cluster_summary(agg_df, "CardioCluster", CARDIO_COLS)
cardio_df = batch_cluster_naming("Cardio", cardio_summaries)
cardio_df.rename(columns={"Cluster_ID": "CardioCluster"}, inplace=True)

agg_df = agg_df.merge(cardio_df, on="CardioCluster", how="left")

print(agg_df[[
    "Lifestyle_Name", "Lifestyle_Definition",
    "Activity_Name", "Activity_Definition",
    "Sleep_Name", "Sleep_Definition",
    "Cardio_Name", "Cardio_Definition"
]].head())


agg_df.to_csv(
    "agg_df_with_clusters.csv",
    index=False,
    encoding="utf-8-sig"
)

from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

batch_report_prompt = PromptTemplate(
    input_variables=["user_blocks"],
    template=
"""
You are a multi-dimensional health analysis assistant.
You will be given data for multiple users. For EACH USER, generate a PERSONALIZED HEALTH REPORT.

========================
### INSTRUCTIONS
For each user:
1. Restate their main lifestyle cluster type.
2. Summarize their activity, sleep, and cardio clusters.
3. Provide a personal interpretation (2–4 bullet points).
4. Provide:
   - 3 behavior suggestions
   - 3 diet suggestions
Use supportive language. No medical diagnosis.
========================

### FEW-SHOT EXAMPLE FORMAT
### USER U001 ###
Lifestyle Summary:
- ...

Behavior Suggestions:
1. ...
2. ...
3. ...

Diet Suggestions:
1. ...
2. ...
3. ...

========================
### TARGET USERS
{user_blocks}

========================
### OUTPUT FORMAT (STRICT):
For each user:

### USER <ID> ###
Lifestyle Summary:
- ...
- ...

Behavior Suggestions:
1. ...
2. ...
3. ...

Diet Suggestions:
1. ...
2. ...
3. ...
"""
)

def chunk_users(df, batch_size=20):
    """
    Split user-level dataframe into smaller batches
    """
    for i in range(0, len(df), batch_size):
        yield df.iloc[i:i + batch_size]

def build_user_blocks(agg_df):
    blocks = []
    
    for i, row in agg_df.iterrows():
        uid = row["ID"]

        profile = (
            f"Gender: {row['Gender']}\n"
            f"Age: {row['Age']}\n"
            f"BMI: {row['BMI']:.1f}"
        )

        trends = "\n".join([
            f"{col}: {row[col]:.2f}" 
            for col in agg_df.columns if col.endswith("_slope")
        ])

        block = f"""
### USER {uid} ###
Lifestyle Cluster: {row['Lifestyle_Name']}
Lifestyle Definition: {row['Lifestyle_Definition']}

Activity Cluster: {row['Activity_Name']}
Activity Definition: {row['Activity_Definition']}

Sleep Cluster: {row['Sleep_Name']}
Sleep Definition: {row['Sleep_Definition']}

Cardio Cluster: {row['Cardio_Name']}
Cardio Definition: {row['Cardio_Definition']}

User Profile:
{profile}

7-Day Trends:
{trends}
"""
        blocks.append(block)

    return "\n".join(blocks)

batch_chain = LLMChain(
    llm=llm,
    prompt=batch_report_prompt
)

import os
os.makedirs(REPORT_DIR, exist_ok=True)

def split_batch_reports(full_text):
    pattern = r"### USER (.+?) ###\s*(.+?)(?=### USER|\Z)"
    matches = re.findall(pattern, full_text, flags=re.S)

    user_reports = {}
    for uid, content in matches:
        user_reports[uid.strip()] = content.strip()

    return user_reports

import time

all_user_reports = {}

for batch_df in chunk_users(agg_df, batch_size=20):
    user_blocks = build_user_blocks(batch_df)

    response = batch_chain.invoke({
        "user_blocks": user_blocks
    })

    full_text = response["text"]
    batch_reports = split_batch_reports(full_text)
    all_user_reports.update(batch_reports)

    time.sleep(30)

for uid, report in all_user_reports.items():
    with open(os.path.join(REPORT_DIR, f"{uid}.txt"), "w") as f:
        f.write(report)

print("Total reports generated:", len(all_user_reports))


