import pandas as pd
import datetime
import matplotlib.pyplot as plt


def build_temperature_series(df_historical, df_forecast):

    """On traduit ce qu'on avait dans le 1er modèle best_match
    donc best_match--->best_match_beta"""
    # Courbe Historique puis courbe forecast
    # Ensure index is datetime type
    df_historical.index = pd.to_datetime(df_historical.index)
    df_forecast.index = pd.to_datetime(df_forecast.index)

    df_t_hist=pd.concat([df_historical,df_forecast.loc[df_historical.index[-1]+ datetime.timedelta(hours=1):]])

    # Courbe blended Historique/Forecast
    df_t_blend=pd.concat([df_historical,df_forecast])
    df_t_blend=df_t_blend.groupby(by=df_t_blend.index).mean()

    df_t_hourly=df_t_blend

    fig, ax = plt.subplots()
    df_t_hist[df_t_hist.columns[0]].plot(ax=ax, label='historical')
    df_t_blend[df_t_blend.columns[0]].plot(ax=ax, label='blended')
    ax.legend()

    df_t_hourly=df_t_hourly.tz_convert('Europe/Paris')
    df_t_hourly['gas_day'] = (df_t_hourly.index - pd.Timedelta(hours=6)).floor('D')
    df_t = df_t_hourly.resample('D', label='left', on='gas_day').mean().tz_localize(None).iloc[1:-1]
    return df_t