##
## EPITECH PROJECT, 2024
## G-AIA-210-LIL-2-1-tardis-mathis.korejezak
## File description:
## tardis_dashboard.py
##

# Tiers
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Local
with __import__('importnb').Notebook():
    from tardis_model import get_trained_pipeline
import datetime


custom_colors = {
    "background": "#0f1436",
    "axes_background": "#1c1f3a",
    "bars": "#4EA8DE",
    "text": "white"
}

plt.style.use("dark_background")
plt.rcParams.update({
    "axes.facecolor": custom_colors["axes_background"],
    "figure.facecolor": custom_colors["background"],
    "text.color": custom_colors["text"],
    "axes.edgecolor": custom_colors["text"],
    "axes.labelcolor": custom_colors["text"],
    "xtick.color": custom_colors["text"],
    "ytick.color": custom_colors["text"],
})

mois_fr = [
    "Janvier", "Février", "Mars", "Avril", "Mai", "Juin",
    "Juillet", "Août", "Septembre", "Octobre", "Novembre", "Décembre"
    ]

saisons_fr = [
    "Hiver", "Printemps", "Été", "Automne"
    ]

st.set_page_config(page_title="TARDIS Dashboard", layout="wide")
st.markdown(
    f"""
    <style>
        .stApp {{
            background-color: {custom_colors['background']};
            color: {custom_colors['text']};
        }}
        .stMetricValue {{
            color: {custom_colors['bars']} !important;
        }}
    </style>
    """,
    unsafe_allow_html=True
)

df = pd.read_csv("cleaned_dataset.csv")
df = df.rename(columns=lambda x: x.strip())
df = df.dropna(subset=["Average delay of all trains at departure"])

def get_season(date):
    month = date.month
    if month in [12, 1, 2]:
        return 0
    if month in [3, 4, 5]:
        return 1
    if month in [6, 7, 8]:
        return 2
    return 3

def filter_by_stations(df, selected_station, arrival_station, selected_month):
    filtered_df = df[
        (df["Departure station"] == selected_station) & 
        (df["Arrival station"] == arrival_station) &
        (pd.to_datetime(df["Date"]).dt.month == selected_month)
    ].reset_index(drop=True)
    return filtered_df

def get_mean(data_frame):
    late = int(data_frame["Number of trains delayed at departure"].sum())
    total = int(data_frame["Number of scheduled trains"].sum())
    percent_late = (late / total) * 100 if total else 0
    return percent_late

target = "Average delay of late trains at departure"
target2 = "Average delay of late trains at arrival"

st.sidebar.header("Paramètres")

# Récupère les années du dataset et ajoute les années futures jusqu'à l'année prochaine
years = sorted(df["Date"].apply(lambda x: pd.to_datetime(x).year).unique())
current_year = datetime.datetime.now().year
future_years = list(range(years[-1] + 1, current_year + 10))
all_years = years + future_years

months = list(range(1, 13))
mois_options = [f"{mois_fr[m-1]} {y}" for y in all_years for m in months]

default_year = current_year
default_month = 1

selected_mois = st.sidebar.selectbox(
    "📅 Choisir un mois",
    mois_options,
    index=mois_options.index(f"{mois_fr[default_month-1]} {default_year}")
)

selected_month = mois_fr.index(selected_mois.split()[0]) + 1
selected_year = int(selected_mois.split()[1])
selected_date = datetime.date(selected_year, selected_month, 1)
selected_season = get_season(selected_date)
st.sidebar.markdown(f"🌦️ Saison détectée : **{saisons_fr[selected_season].capitalize()}**")

selected_station = st.sidebar.selectbox("🚉 Station de départ", df["Departure station"].unique())
arrival_stations = df[df["Departure station"] == selected_station]["Arrival station"].unique()
selected_arrival = st.sidebar.selectbox("🏁 Station d'arrivée", arrival_stations)

filtered = df[(df["Departure station"] == selected_station) & (df["Arrival station"] == selected_arrival) & (pd.to_datetime(df["Date"]).dt.month == selected_month)]
if not filtered.empty and not np.isnan(filtered["Average journey time"].mean()):
    avg_minutes = int(filtered["Average journey time"].mean())
else:
    avg_minutes = 120
detected_avg_time = f"{avg_minutes // 60:02d}h{avg_minutes % 60:02d}"
st.sidebar.markdown(f"🕓 Durée moyenne : **{detected_avg_time}**")

st.sidebar.markdown("---")
st.sidebar.markdown("## Prédiction")

if st.sidebar.button("Prédire le retard"):
    if not filtered.empty:
        new_df = filter_by_stations(df, selected_station, selected_arrival, selected_month)
        new_df = new_df.replace([np.inf, -np.inf], np.nan).dropna()
        if new_df.empty:
            st.sidebar.warning("Aucune donnée exploitable pour cette combinaison.")
        else:
            pipeline, X_test, _ = get_trained_pipeline(new_df, target)
            pipeline, X_test, _ = get_trained_pipeline(new_df, target)
            if pipeline is None:
                st.warning("Modèle non entraîné : trop peu de données pour le mois sélectionné.")
            else:
                prediction = pipeline.predict(X_test)
                predicted_delay = np.expm1(prediction)
                predicted_departure_delay_value = float(predicted_delay[0]) if hasattr(predicted_delay, "__getitem__") else float(predicted_delay)
                pipeline2, X_test, _ = get_trained_pipeline(new_df, target2)
                pipeline, X_test, _ = get_trained_pipeline(new_df, target)
                if pipeline2 is None:
                    st.warning("Modèle non entraîné : trop peu de données pour le mois sélectionné.")
                else:
                    prediction2 = pipeline2.predict(X_test)
                    predicted_delay2 = np.expm1(prediction2)
                    predicted_arrival_delay_value = float(predicted_delay2[0]) if hasattr(predicted_delay2, "__getitem__") else float(predicted_delay2)
                    def format_delay(minutes):
                        total_seconds = int(minutes * 60)
                        hours = total_seconds // 3600
                        mins = (total_seconds % 3600) // 60
                        secs = total_seconds % 60
                        if hours > 0:
                            return f"{hours}h{mins:02d}"
                        else:
                            return f"{mins:02d}:{secs:02d} min"
                    percent_late = get_mean(new_df)
                    st.sidebar.info(f"🕒 📊 Probabilité que le train ait du retard : **{round(percent_late, 2)}%**")
                    st.sidebar.success(f"🕒 Retard estimé au départ: **{format_delay(predicted_departure_delay_value)}**")
                    st.sidebar.success(f"🕒 Retard estimé à l'arrivée: **{format_delay(predicted_arrival_delay_value)}**")
                    st.sidebar.success(f"🕒 Retard total estimé: **{format_delay(predicted_arrival_delay_value + predicted_departure_delay_value)}**")
    else:
        st.sidebar.warning("Aucune donnée pour cette combinaison départ/arrivée.")


df["Year"] = pd.to_datetime(df["Date"]).dt.year
years = sorted(df["Year"].unique())
years.insert(0, "Global")
selected_year = st.selectbox("📆 Année", years)

df_filtered = df if selected_year == "Global" else df[df["Year"] == selected_year]
late = int(df_filtered["Number of trains delayed at departure"].sum())
total = int(df_filtered["Number of scheduled trains"].sum())
on_time = total - late
percent_late = (late / total) * 100 if total else 0
avg_delay = df_filtered["Average delay of all trains at departure"].mean()

if (selected_year == 'Global'):
    st.markdown("## 🚄 Statistiques Générales (2018 - 2024)")
else:
    st.markdown(f"## 🚄 Statistiques en {selected_year}")

col1, col2, col3 = st.columns(3)
col1.metric("🚦 Trains en retard", value=late)
col2.metric("📊 % de retard", value=f"{percent_late:.1f}%")
col3.metric("⏱️ Retard moyen", value=f"{avg_delay:.2f} min")

figsize = (6, 4)

top_col1, top_col2 = st.columns(2)

with top_col1:
    st.markdown("### ⏱️ Retard moyen par saison")
    fig1, ax1 = plt.subplots(figsize=figsize)
    fig1.patch.set_facecolor('#1a2247')
    ax1.set_facecolor('#27355c')
    
    sns.barplot(
        data=df_filtered, x="season", y="Average delay of all trains at departure",
        estimator=np.mean, ci=None, ax=ax1, palette="Blues_d"
    )
    ax1.set_ylabel("Retard moyen (min)")
    ax1.set_xlabel("")
    ax1.tick_params(colors='white')
    ax1.yaxis.label.set_color('white')
    ax1.xaxis.label.set_color('white')

    ax1.set_xticklabels(saisons_fr, rotation=45, ha='right', color='white')
    
    fig1.tight_layout()
    st.pyplot(fig1)

with top_col2:
    st.markdown("### ⏳ Retard moyen par mois")
    fig2, ax2 = plt.subplots(figsize=figsize)
    fig2.patch.set_facecolor('#1a2247')
    ax2.set_facecolor('#27355c')
    
    df_filtered["Month"] = pd.to_datetime(df_filtered["Date"], format="%Y-%m").dt.month
    monthly_delay = df_filtered.groupby("Month")["Average delay of all trains at departure"].mean()
    monthly_delay.plot(kind="bar", ax=ax2, color="#3b5998")
    
    ax2.set_ylabel("Retard moyen (min)")
    ax2.set_xlabel("")
    ax2.tick_params(colors='white')
    ax2.yaxis.label.set_color('white')
    ax2.xaxis.label.set_color('white')
    
    ax2.set_xticks(range(len(mois_fr)))
    ax2.set_xticklabels(mois_fr, rotation=45, ha='right', color='white')
    
    fig2.tight_layout()
    st.pyplot(fig2)


mid_col1, mid_col2 = st.columns(2)

with mid_col1:
    st.markdown("### ✅ Trains à l’heure vs en retard (par mois)")
    df_filtered["Month"] = pd.to_datetime(df_filtered["Date"], format="%Y-%m").dt.month
    df_filtered["MonthName"] = df_filtered["Month"].apply(lambda x: mois_fr[x - 1])

    monthly = df_filtered.groupby("MonthName")[
        ["Number of scheduled trains", "Number of trains delayed at arrival"]
    ].sum()

    monthly["OnTime"] = monthly["Number of scheduled trains"] - monthly["Number of trains delayed at arrival"]
    monthly["Late"] = -monthly["Number of trains delayed at arrival"]
    monthly = monthly.reindex(mois_fr)

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor('#1a2247')
    ax.set_facecolor('#27355c')

    bars_ontime = ax.bar(monthly.index, monthly["OnTime"], label="À l'heure", color="#4CAF50")
    bars_late = ax.bar(monthly.index, monthly["Late"], label="En retard", color="#E53935")
    ax.axhline(0, color="white", linewidth=1)

    for bar in bars_ontime:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 50, f"{int(height)}", ha='center', va='bottom', color='white')

    for bar in bars_late:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height - 50, f"{-int(height)}", ha='center', va='top', color='white')

    ax.set_ylabel("Nombre de trains", color='white')
    ax.set_xticklabels(mois_fr, rotation=45, ha="right", color='white')
    ax.tick_params(colors='white')
    ax.spines['bottom'].set_color('white')
    ax.spines['left'].set_color('white')
    ax.legend(facecolor='#27355c', labelcolor='white')

    fig.tight_layout()
    st.pyplot(fig)

with mid_col2:
    st.markdown("### ⏳ Répartition des retards longs")

    labels = ['Retard > 15 min', 'Retard > 30 min', 'Retard > 60 min']
    values = [
        df_filtered['Number of trains delayed > 15min'].sum(),
        df_filtered['Number of trains delayed > 30min'].sum(),
        df_filtered['Number of trains delayed > 60min'].sum()
    ]

    colors = ['#4EA8DE', '#1E88E5', '#1565C0']

    fig3, ax3 = plt.subplots(figsize=(6, 6))
    fig3.patch.set_facecolor('#1a2247')
    ax3.set_facecolor('#27355c')

    wedges, texts, autotexts = ax3.pie(
        values,
        labels=labels,
        autopct='%1.1f%%',
        startangle=90,
        colors=colors,
        textprops={'color': 'white'},
        wedgeprops={'edgecolor': 'black'}
    )

    for text in texts + autotexts:
        text.set_color('white')

    plt.tight_layout()
    st.pyplot(fig3)

bottom_col1, bottom_col2, bottom_col3 = st.columns(3)

with bottom_col1:
    st.markdown("### Top 5 stations les plus en retards")
    top_routes = df_filtered.groupby(["Departure station", "Arrival station"])["Number of trains delayed at departure"].sum()
    top_routes = top_routes.sort_values(ascending=False).head(5)
    
    fig4, ax4 = plt.subplots(figsize=figsize)
    fig4.patch.set_facecolor('#1a2247')
    ax4.set_facecolor('#27355c')
    
    top_routes.plot(kind="barh", ax=ax4, color=custom_colors["bars"])
    ax4.set_xlabel("Trains en retard", color='white')
    ax4.set_ylabel("")
    ax4.tick_params(colors='white')
    ax4.xaxis.label.set_color('white')
    ax4.yaxis.label.set_color('white')
    ax4.set_yticklabels(ax4.get_yticklabels(), color='white')
    
    fig4.tight_layout()
    st.pyplot(fig4)

with bottom_col2:
    st.markdown("### 📆 Retards mensuels")
    df_filtered["Month"] = pd.to_datetime(df_filtered["Date"], format="%Y-%m").dt.month
    delays_per_month = df_filtered.groupby("Month")["Number of trains delayed at departure"].sum()

    fig5, ax5 = plt.subplots(figsize=figsize)
    fig5.patch.set_facecolor('#1a2247')
    ax5.set_facecolor('#27355c')
    
    delays_per_month.plot(kind="line", marker='o', color=custom_colors["bars"], ax=ax5)
    ax5.set_ylabel("Trains en retard", color='white')
    ax5.set_xlabel("Mois", color='white')
    ax5.tick_params(colors='white')

    ax5.set_xticks(range(1, 13))
    ax5.set_xticklabels(mois_fr, rotation=45, ha='right', color='white')
    
    fig5.tight_layout()
    st.pyplot(fig5)


with bottom_col3:
    cause_columns = [
        "Pct delay due to external causes",
        "Pct delay due to infrastructure",
        "Pct delay due to traffic management",
        "Pct delay due to rolling stock",
        "Pct delay due to station management and equipment reuse",
        "Pct delay due to passenger handling (crowding, disabled persons, connections)"
    ]
    cause_labels = [
        "Causes externes",
        "Infrastructure",
        "Gestion du trafic",
        "Matériel roulant",
        "Gestion de la gare",
        "Gestion des voyageurs"
    ]

    available = [(col, label) for col, label in zip(cause_columns, cause_labels) if col in df_filtered.columns]

    if available:
        st.markdown("### 🛠️ Causes de retard (moyenne)")

        mean_causes = df_filtered[[col for col, _ in available]].mean()
        mean_causes.index = [label for _, label in available]

        fig6, ax6 = plt.subplots(figsize=figsize)
        fig6.patch.set_facecolor('#1a2247')
        ax6.set_facecolor('#27355c')

        mean_causes.plot(kind="bar", ax=ax6, color=custom_colors["bars"])
        ax6.set_ylabel("Pourcentage moyen (%)", color='white')
        ax6.set_title("")
        ax6.set_xticklabels(mean_causes.index, rotation=45, ha='right', color='white')
        ax6.tick_params(colors='white')
        ax6.xaxis.label.set_color('white')
        ax6.yaxis.label.set_color('white')

        fig6.tight_layout()
        st.pyplot(fig6)

st.markdown("---")
st.caption("Projet TARDIS – SNCF")
