import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import logging
import datetime
from config.settings import hist_path, fore_path, hourly_path
from data.loaders import load_mapping, load_grdf_data
from utils.car_station import car_par_station
from models.dispatcher import dispcatched_applied, dispatching_v2
from models.tr_v2 import tr_second
from weather.forecast import build_temperature_series
from utils.grdf import compute_effective_temperature, compute_profile_coefficients
from models.consumption import compute_total_consumption_siwi
from models.hourly_integration import hourly_integration



# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logger.info("Initialisation du tableau de bord de prévision de consommation gaz.")

# Configuration de la page
st.set_page_config(
    page_title="Tableau de bord - Prévision consommation gaz",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Tableau de bord - Prévision de consommation gaz")
st.markdown("---")


def run_main_pipeline(dispatching_method="trend", horizon=None):
    """Exécute le pipeline principal et retourne toutes les données calculées"""
    
    if horizon is None:
        horizon = pd.to_datetime("2026-02-22")

    logger.info("Chargement du mapping et des données CAR-PITD.")
    with st.spinner("Chargement du mapping et des données CAR-PITD..."):
        df_car_pitd, serie = load_mapping()





    logger.info("Exécution des patterns de dispatching.")
    with st.spinner("Exécution des patterns de dispatching..."):

        df_car_grt_perc, df_car_grt_perc_next_day ,df_pitd_nan_perc= dispatching_v2(df_car_pitd, dispatching_method)

    logger.info("Chargement des données météorologiques.")
    with st.spinner("Chargement des données météorologiques..."):
        car = car_par_station(df_car_pitd)



        df_historical = pd.read_csv(hist_path, sep=';', decimal=',', index_col=0)

        df_forecast = pd.read_csv(fore_path, sep=';', decimal=',', index_col=0)


    logger.info("Chargement des profils GRDF.")
    with st.spinner("Chargement des profils GRDF..."):
        df_profils, df_ajustement, df_tref, df_stations = load_grdf_data()

    logger.info("Construction des séries de température.")
    with st.spinner("Construction des séries de température..."):
        df_t = build_temperature_series(df_historical, df_forecast)

    logger.info("Calcul de la température effective.")
    with st.spinner("Calcul de la température effective..."):
        df_t_eff = compute_effective_temperature(df_t)

    logger.info("Calcul des coefficients de profil.")
    with st.spinner("Calcul des coefficients de profil..."):
        coefs = compute_profile_coefficients(df_profils, df_ajustement, df_tref, df_t_eff, df_stations)

    logger.info("Calcul de la consommation totale.")
    with st.spinner("Calcul de la consommation totale..."):
        #df_conso_totale_sans_TR = compute_total_consumption(car, coefs)
        df_conso_totale_sans_TR,df_conso_totale_natran = compute_total_consumption_siwi()

    logger.info("Lancement du modèle TR.")
    with st.spinner("Lancement du modèle TR..."):
        tr_data = tr_second(horizon=horizon)
        
        # Extract data from tr_second result
        df_predictions = tr_data['predictions']
        df_results = tr_data['results']
        # Ensure df_results contains expected models/metrics so dashboard lookups are safe
        try:
            expected_models = ['EWMA', 'SARIMA', 'Naive']
            expected_metrics = ['MAE', 'RMSE', 'NMAE']
            # Reindex rows and columns to ensure consistent shape; missing -> NaN
            df_results = df_results.reindex(expected_models)
            df_results = df_results.reindex(columns=expected_metrics)
        except Exception:
            # If anything goes wrong, keep original df_results
            pass

        df_test_2 = tr_data['df_test']
        df_train_2 = tr_data['df_train']
        
        # Keep df_tr for backward compatibility with dispcatched_applied
        df_tr = df_train_2.groupby(df_train_2.index.weekday)['siwi'].mean()
        df_week = None
        site_name = "ALL TRANSPORTS - TR_SECOND"

    logger.info("Application des corrections de dispatching.")
    with st.spinner("Application des corrections de dispatching..."):
        df_conso_totale = dispcatched_applied(df_conso_totale_sans_TR, df_pitd_nan_perc, serie, df_car_grt_perc, df_tr)

    logger.info("Intégration de la donnée horaire.")



    with st.spinner("Intégration de la donnée horaire..."):
        mesures_horaires = pd.read_excel(hourly_path,sheet_name='Feuil1')

        df_conso_totale_corrected = hourly_integration(mesures_horaires,df_conso_totale_natran)

    logger.info("Pipeline principal exécuté avec succès.")

    return {
        'df_car_pitd': df_car_pitd,
        'df_car_grt_perc': df_car_grt_perc,
        'df_pitd_nan_perc': df_pitd_nan_perc,
        'df_historical': df_historical,
        'df_forecast': df_forecast,
        'df_t': df_t,
        'df_t_eff': df_t_eff,
        'coefs': coefs,
        'df_conso_totale': df_conso_totale,
        'df_conso_totale_sans_TR': df_conso_totale_sans_TR,
        'df_conso_totale_natran':df_conso_totale_natran,
        'df_conso_totale_corrected': df_conso_totale_corrected,
        'df_tr': df_tr,
        'df_week': df_week,
        'site_name': site_name,
        'car': car,
        'df_profils': df_profils,
        'df_predictions': df_predictions,
        'df_results': df_results,
        'df_test_2': df_test_2,
        'df_train_2': df_train_2,
        'horizon': horizon

    }


@st.cache_resource
def get_pipeline_data(dispatching_method="trend", horizon=None):
    """Met en cache les données du pipeline pour éviter une réexécution inutile"""
    logger.info(f"Récupération des données avec: méthode={dispatching_method}, horizon={horizon}")
    return run_main_pipeline(dispatching_method, horizon)


def dashboard():
    """Fonction principale du tableau de bord"""

    with st.sidebar:
        st.header("Paramètres du tableau de bord")

        # Method selector for GRT dispatching
        dispatching_method = st.selectbox(
            "Méthode de calcul de la répartition GRT",
            options=["trend",'moyenne historique'],
            help="Choisir la méthode pour calculer la répartition entre NATRAN et TEREGA"
        )

        # Model selector for TR forecasting
        st.divider()
        tr_model = st.selectbox(
            "Modèle de prévision (cas test) TR",
            options=["EWMA", "SARIMA", "Naive", "Hybrid"],
            help="Choisir le modèle pour les prévisions TR"
        )

        # Horizon date selector for TR
        st.subheader(" Horizon de prévision (cas test) TR")
        
        col_date1, col_date2 = st.columns([2, 1])
        with col_date1:
            horizon_date = st.date_input(
                "Sélectionner l'horizon (date limite)",
                value=datetime.date(2026, 2, 22),
                min_value=datetime.date(2026, 2, 1),
                max_value=datetime.date(2026, 2, 22),
                help="Choisir la date limite pour les prévisions TR"
            )
            # Convert to datetime
            horizon_date = pd.to_datetime(horizon_date)
        
        with col_date2:
            st.metric("Horizon", f"{horizon_date.strftime('%d/%m')}")

        if st.button("Exécuter le pipeline complet", key="run_pipeline", use_container_width=True):
            logger.info("Réinitialisation du cache demandée par l'utilisateur.")
            st.cache_resource.clear()
            st.rerun()

        st.subheader("Options d'affichage")
        show_weather = st.checkbox("Analyse météo", value=True)
        show_dispatching = st.checkbox("Analyse dispatching", value=True)
        show_consumption = st.checkbox("Données de consommation", value=True)
        show_hourly = st.checkbox("Intégration de la donnée horaire", value=True)
        show_forecasts = st.checkbox("Prévisions et modèles", value=True)

    try:
        data = get_pipeline_data(dispatching_method, horizon_date)
        st.success(f"Pipeline exécuté avec succès (méthode: {dispatching_method}, horizon: {horizon_date.strftime('%Y-%m-%d')}).")
        logger.info("Affichage du tableau de bord.")

        # SECTION METEO
        if show_weather:
            st.header("Analyse météo")

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Comparaison des températures")
                fig, ax = plt.subplots(figsize=(10, 5))
                data['df_forecast'].mean(axis=1).plot(ax=ax, label='Prévision', linewidth=2)
                data['df_historical'].mean(axis=1).plot(ax=ax, label='Historique', linewidth=2)
                ax.set_title('Température : Prévision vs Historique')
                ax.set_ylabel('Température (°C)')
                ax.legend()
                ax.grid(True, alpha=0.3)
                st.pyplot(fig)

            with col2:
                st.subheader("Température effective")
                fig, ax = plt.subplots(figsize=(10, 5))
                data['df_t_eff'].mean(axis=1).plot(ax=ax, linewidth=2)
                ax.set_title('Température effective')
                ax.set_ylabel('Température (°C)')
                ax.grid(True, alpha=0.3)
                st.pyplot(fig)

        # SECTION DISPATCHING
        if show_dispatching:
            st.header("Analyse dispatching")

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Taux CAR non associés PITD")
                fig, ax = plt.subplots(figsize=(10, 5))
                (data['df_pitd_nan_perc']['ActualizedCAR'] * 100).plot(ax=ax, linewidth=2)
                ax.axhline(y=0, ls='--', alpha=0.5)
                ax.set_ylabel('Pourcentage (%)')
                ax.grid(True, alpha=0.3)
                st.pyplot(fig)
                st.dataframe(data['df_pitd_nan_perc'].round(4), use_container_width=True)

            with col2:
                st.subheader("Répartition GRT")
                fig, ax = plt.subplots(figsize=(10, 5))
                data['df_car_grt_perc'].plot(ax=ax, linewidth=2)
                ax.set_ylabel('Pourcentage (%)')
                ax.legend(loc='best')
                ax.grid(True, alpha=0.3)
                st.pyplot(fig)
                st.dataframe(data['df_car_grt_perc'].round(4), use_container_width=True)



        # SECTION CONSOMMATION
        if show_consumption:
            st.header("Consommation totale par GRT ")

            try:
                fig, ax = plt.subplots(figsize=(14, 6))
                
                # Handle MultiIndex structure
                if isinstance(data['df_conso_totale'].columns, pd.MultiIndex):
                    df_plot = data['df_conso_totale']['Total'][['NATRAN', 'TEREGA']].copy()
                else:
                    st.warning("Structure de données de consommation inattendue")
                    df_plot = None
                
                if df_plot is not None:
                    df_plot.index = df_plot.index.strftime('%Y-%m-%d')

                    df_plot.plot(kind='bar', stacked=True, ax=ax, width=0.7)
                    ax.set_ylabel('MWh (équivalent 25°C)')
                    ax.set_xlabel('Date')
                    ax.legend(title='Opérateur GRT')
                    ax.tick_params(axis='x', rotation=45)
                    plt.tight_layout()
                    st.pyplot(fig)

                st.dataframe(data['df_conso_totale'].round(4), use_container_width=True)
                st.header("Consommation totale par GRT mais sans TR")
                st.dataframe(data['df_conso_totale_sans_TR'].round(4), use_container_width=True)
            except Exception as e:
                logger.error(f"Erreur lors de l'affichage de la consommation: {str(e)}")
                st.error(f"Erreur lors de l'affichage de la consommation: {str(e)}")
                with st.expander("Détails de l'erreur"):
                    st.code(str(e))

        # SECTION HORAIRE
        if show_hourly:
            st.header("Intégration de la donnée horaire")

            if "integrated_view" not in st.session_state:
                st.session_state.integrated_view = False

            if st.button("Actualiser la forme (Intégration horaire)"):
                st.session_state.integrated_view = not st.session_state.integrated_view

            try:
                fig, ax = plt.subplots(figsize=(14, 6))

                df_before = data['df_conso_totale_natran']
                df_after = data['df_conso_totale_corrected']
                
                if st.session_state.integrated_view:
                    df_after.plot(ax=ax, linewidth=3, label="Après Intégration (Donnée Horaire)", color='orange')
                    df_before.plot(ax=ax, linewidth=1, linestyle="--", alpha=0.4, label="Avant (Prévision Journalière)", color='gray')
                    ax.set_title("Prévision après Intégration de la donnée horaire")
                else:
                    df_before.plot(ax=ax, linewidth=3, label="Avant (Prévision Journalière)", color='blue')
                    ax.set_title("Prévision journalière (cliquez sur le bouton pour actualiser la forme)")

                ax.set_ylabel("MWh")
                ax.legend()
                ax.grid(True, alpha=0.3)

                st.pyplot(fig)
            except Exception as e:
                logger.error(f"Erreur lors de l'affichage de l'Intégration de la donnée horaire: {str(e)}")
                st.error(f"Erreur lors de l'affichage: {str(e)}")
                with st.expander("Détails de l'erreur"):
                    st.code(str(e))

        # SECTION MODELE TR
        if show_forecasts:
            st.header(f" Modèle TR - Prévisions jusqu'au {data['horizon'].strftime('%d %b %Y')}")

            try:
                # Display horizon information
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    st.info(f" Horizon sélectionné: **{data['horizon'].strftime('%d/%m/%Y')}** | Données jusqu'à cette date")
                
                # Display model comparison metrics (MAE and NMAE)
                st.subheader(" Comparaison des modèles")
                col1, col2, col3, col4 = st.columns(4)

                def fmt_val(df_results, model, metric):
                    try:
                        v = df_results.at[model, metric]
                        return "n/a" if pd.isna(v) else f"{v:.2f}"
                    except Exception:
                        return "n/a"

                with col1:
                    st.metric("EWMA - MAE", fmt_val(data['df_results'], 'EWMA', 'MAE'))
                    st.caption(f"NMAE: {fmt_val(data['df_results'], 'EWMA', 'NMAE')}")
                with col2:
                    st.metric("SARIMA - MAE", fmt_val(data['df_results'], 'SARIMA', 'MAE'))
                    st.caption(f"NMAE: {fmt_val(data['df_results'], 'SARIMA', 'NMAE')}")
                with col3:
                    st.metric("Naive - MAE", fmt_val(data['df_results'], 'Naive', 'MAE'))
                    st.caption(f"NMAE: {fmt_val(data['df_results'], 'Naive', 'NMAE')}")
                with col4:
                    st.metric("Hybrid - MAE", fmt_val(data['df_results'], 'Hybrid', 'MAE'))
                    st.caption(f"NMAE: {fmt_val(data['df_results'], 'Hybrid', 'NMAE')}")

                # Display full results table with NMAE included
                st.subheader(" Résultats détaillés (MAE / RMSE / NMAE)")
                try:
                    st.dataframe(data['df_results'].round(4), use_container_width=True)
                except Exception:
                    st.write(data.get('df_results'))
                    

                # Display selected model prediction
                st.subheader(f" Prévision sélectionnée : {tr_model}")
                
                fig, ax = plt.subplots(figsize=(14, 6))
                
                # Plot selected model prediction
                data['df_predictions'][tr_model].plot(ax=ax, linewidth=3, label=f"Prévision {tr_model}", marker='o')

                # Plot reference (actual values)
                y_ref = data['df_test_2']["consommation"] - data['df_test_2']["PR"]
                y_ref.plot(ax=ax, linewidth=2, label="Valeurs réelles", linestyle='--', marker='s')
                
                ax.set_title(f"Prévision TR - Modèle {tr_model}")
                ax.set_ylabel("Valeur (MWh)")
                ax.set_xlabel("Date")
                ax.legend(loc='best')
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)

                # Display comparison of all models
                st.subheader(" Comparaison de tous les modèles")
                
                fig, ax = plt.subplots(figsize=(14, 6))
                
                for model_name, predictions in data['df_predictions'].items():
                    predictions.plot(ax=ax, linewidth=2, label=model_name, alpha=0.7)
                    st.subheader(model_name)
                    st.dataframe(predictions.round(4), use_container_width=True)
                
                # Plot reference
                y_ref.plot(ax=ax, linewidth=2.5, label="Valeurs réelles", linestyle='--', color='black')
                st.subheader("y_ref")
                st.dataframe(y_ref.round(4), use_container_width=True)
                ax.set_title("Comparaison de tous les modèles")
                ax.set_ylabel("Valeur (MWh)")
                ax.set_xlabel("Date")
                ax.legend(loc='best')
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)

                # Plot desequilibre: prediction + PR - consommation for each model
                st.subheader(" Déséquilibre (prévision + PR - consommation)")
                try:
                    fig, ax = plt.subplots(figsize=(14, 6))

                    for model_name, preds in data['df_predictions'].items():
                        # Align predictions to test index before arithmetic to avoid misalignment
                        try:
                            preds_aligned = preds.reindex(data['df_test_2'].index)

                            diff_ser = preds_aligned + data['df_test_2']['PR'] - data['df_test_2']['consommation']

                            diff_ser = diff_ser.dropna()

                            if diff_ser.empty:
                                logger.warning(f"No overlapping data to compute desequilibre for {model_name}")
                                continue

                            diff_ser.plot(ax=ax, lw=2, label=model_name)
                            st.subheader(model_name)
                            st.dataframe(diff_ser.round(4), use_container_width=True)
                        except Exception as inner_e:
                            logger.warning(f"Could not compute desequilibre for {model_name}: {inner_e}")
                            continue

                    # Plot reference desequilibre if present
                    if 'desequilibre' in data['df_test_2'].columns:
                        try:
                            data['df_test_2']['desequilibre'].plot(ax=ax, lw=2, label='des ref', linestyle='--', color='black')
                        except Exception:
                            pass

                    ax.set_title("Déséquilibre (prévision + PR - consommation)")
                    ax.set_ylabel("Valeur")
                    ax.set_xlabel("Date")
                    ax.legend(loc='best')
                    ax.grid(True, alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig)
                except Exception as e:
                    logger.error(f"Erreur lors de l'affichage du graphe de déséquilibre: {e}")
                    st.error(f"Erreur lors de l'affichage du graphe de déséquilibre: {e}")

            except Exception as e:
                logger.error(f"Erreur lors de l'affichage du modèle TR: {str(e)}")
                st.error(f"Erreur lors de l'affichage du modèle TR: {str(e)}")
                with st.expander("Détails de l'erreur"):
                    st.code(str(e))


    except Exception as e:
        logger.error("Erreur lors de l'exécution du tableau de bord.", exc_info=True)
        st.error(f"Erreur lors de l'exécution : {str(e)}")
        with st.expander("Détails de l'erreur"):
            st.code(str(e))


if __name__ == "__main__":
    dashboard()
    
