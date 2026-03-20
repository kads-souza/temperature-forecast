import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from typing import List, Dict
import seaborn as sns
from pathlib import Path

SVR_RESULTS_DIR = Path('models/svr/results')
LSTM_RESULTS_DIR = Path('models/lstm/results')
SVR_PARAMS_PATH = Path('models/svr/params/svr_params.json')
LSTM_PARAMS_PATH = Path('models/lstm/params/lstm_params.json')
OUTPUT_DIR = Path('plots')

DATA_PATH        = Path('datasets/processed/processed_data.csv')
SEPARATOR = ';'

COLOR_REAL = '#35b779'
COLOR_SVR  = '#fde725'
COLOR_LSTM = '#440154'
COLOR_HIST = '#adb5bd'

BACKGROUND = "#FFFFFF"
GRID_COLOR = '#DEE2E6'
TEXT_COLOR = '#212529'

DPI = 150



def _setup_style() -> None:
    '''
    Configura o estilo global dos gráficos.
    '''

    sns.set_theme(style='ticks')
    plt.rcParams.update({
        'figure.facecolor': BACKGROUND,
        'axes.facecolor': BACKGROUND,
        'axes.edgecolor': TEXT_COLOR,
        'axes.labelcolor': TEXT_COLOR,
        'xtick.color': TEXT_COLOR,
        'ytick.color': TEXT_COLOR,
        'text.color': TEXT_COLOR,
        'axes.grid': False,
        'font.family': 'DejaVu Sans',
        'axes.titlesize': 13,
        'axes.labelsize': 11,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9
    })



def _save(
    fig: plt.Figure,
    subdir: str,
    filename: str
) -> None:
    '''
    Salva a figura em uma subpasta do diretório de saída.

    Args:
        fig:
            Figura a ser salva.

        subdir:
            Nome da subpasta.

        filename:
            Nome do arquivo .png.

    Retorna:
        None
    '''

    path = OUTPUT_DIR/subdir
    path.mkdir(parents=True, exist_ok=True)

    for ax in fig.axes:
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    fig.savefig(path/filename, dpi=DPI, bbox_inches='tight', facecolor=BACKGROUND)
    plt.close(fig)
    print(f' Salvo: {path/filename}')



def load_results(
    results_dir: Path,
    prefix: str,
    station_names: List[str]
) -> Dict[str, pd.DataFrame]:
    '''
    Carrega as previsões, armazenadas em .csv, feitas por um modelo.

    O mapeamento entre slugs de arquivo e nomes de estação é feito
    comparando o slug gerado a partir de cada nome no .json de métricas
    com o stem do arquivo .csv, evitando inconsistências. Os DataFrames 
    são reindexados para um intervalo de datas contínuo, de forma que 
    datas faltantes apareçam como NaN e as curvas não conectem pontos 
    que deveriam ser separados por lacunas.

    Args:
        results_dir:
            Diretório onde os .csv de previsão estão salvos.

        prefix:
            Prefixo dos arquivos (ex: 'svr' ou 'lstm').

        station_names:
            Lista de nomes de estações no formato do .json de métricas.

    Retorna:
        Dicionário com nome da estação como chave e DataFrame como valor.
    '''

    slug_to_name = {_slug(name): name for name in station_names}

    results = {}
    for path in sorted(results_dir.glob(f'{prefix}_*.csv')):
        file_slug = path.stem.replace(f'{prefix}_', '')
        name = slug_to_name.get(file_slug)

        if name is None:
            continue

        df = pd.read_csv(
            path, sep=SEPARATOR, 
            encoding='utf-8-sig',
            index_col='data', 
            parse_dates=True
        )

        full_index = pd.date_range(df.index.min(), df.index.max(), freq='D')
        results[name] = df.reindex(full_index)

    return results



def load_params(
    path: Path
) -> Dict:
    '''
    Carrega o .json de parâmetros e métricas de um modelo.

    Args:
        path:
            Caminho para o arquivo .json.

    Retorna:
        Dicionário com os parâmetros e métricas do modelo.
    '''

    with open(path, encoding='utf-8') as f:
        return json.load(f)



def load_history(
    station: str
) -> pd.Series:
    '''
    Carrega o histórico completo de temperatura de uma estação a partir
    do arquivo consolidado de pré-processamento.

    O índice é reindexado para um intervalo de datas contínuo, de forma
    que lacunas nos dados apareçam como NaN e as curvas não conectem
    pontos que deveriam ser separados por intervalos sem dados.

    Args:
        station:
            Nome da estação no formato do JSON de métricas.

    Retorna:
        Series com a temperatura média diária indexada pela data.
    '''

    df = pd.read_csv(
        DATA_PATH, sep=SEPARATOR, encoding='utf-8-sig',
        usecols=['data', 'tbseco', 'estacao'],
        parse_dates=['data']
    )
    series = (
        df[df['estacao'] == station]
        .set_index('data')['tbseco']
        .sort_index()
    )
    full_index = pd.date_range(series.index.min(), series.index.max(), freq='D')
    return series.reindex(full_index)


def _slug(
    station: str
) -> str:
    '''
    Converte o nome de uma estação para o slug usado nos nomes de arquivo.

    Args:
        station:
            Nome da estação.

    Retorna:
        Slug do nome da estação.
    '''

    return station.lower().replace(' ', '_').replace('(', '').replace(')', '')



def _erp(
    df: pd.DataFrame
) -> pd.Series:
    '''
    Calcula o erro relativo percentual entre os valores reais e previstos.

    Args:
        df:
            DataFrame com as colunas 'tbseco' e 'tbseco_previsto'.

    Retorna:
        Série com o erro relativo percentual.
    '''

    return 100*(df['tbseco'] - df['tbseco_previsto'])/df['tbseco']



def plot_series(
    station: str,
    svr_df: pd.DataFrame,
    lstm_df: pd.DataFrame,
    svr_metrics: Dict,
    lstm_metrics: Dict
) -> None:
    '''
    Plota os valores reais vs previstos pelos modelos para uma
    estação, com os subgráficos lado a lado.

    Args:
        station:
            Nome da estação.

        svr_df:
            DataFrame com os valores reais e previstos pelo SVR.

        lstm_df:
            DataFrame com os valores reais e previstos pelo LSTM.

        svr_metrics:
            Dicionário com as métricas do SVR para a estação.

        lstm_metrics:
            Dicionário com as métricas do LSTM para a estação.

    Retorna:
        None
    '''

    history = load_history(station)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
    fig.suptitle(station, fontweight='bold', fontsize=13)

    for ax, df, label, color, metrics in [
        (axes[0], svr_df, 'SVR',  COLOR_SVR,  svr_metrics),
        (axes[1], lstm_df, 'LSTM', COLOR_LSTM, lstm_metrics)
    ]:
        ax.scatter(history.index, history.values, color=COLOR_REAL, s=10, alpha=0.5, label='Observado')
        ax.plot(df.index, df['tbseco_previsto'], color=color, lw=1.5, label='Previsto')
        ax.set_title(f'{label} | R2: {metrics.get("r2", 0):.2f} | RMSE: {metrics.get("rmse", 0):.2f} °C', pad=12)
        ax.set_xlabel('Tempo (dias)')
        ax.set_ylabel('Temperatura média do ar (°C)')
        ax.legend(fontsize=9)
        ax.tick_params(axis='x', rotation=30)
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%Y-%m'))
        ax.spines[['top', 'right']].set_visible(False)

    fig.tight_layout()
    _save(fig, 'series', f'series_{_slug(station)}.png')



def plot_metrics_bar(
    stations: List[str],
    svr_all: Dict,
    lstm_all: Dict
) -> None:
    '''
    Plota gráficos de barras comparativos de R2 e RMSE para todas as
    estações em uma única figura com dois subgráficos.

    Args:
        stations:
            Lista de nomes das estações.

        svr_all:
            Dicionário com as métricas do SVR por estação.

        lstm_all:
            Dicionário com as métricas do LSTM por estação.

    Retorna:
        None
    '''

    labels = stations
    x = np.arange(len(stations))
    width = 0.35

    for metric, ylabel, title, ylim, filename in [
        ('r2', 'R2', 'Coeficiente de determinação (R2)', (0, 1.1), 'r2_by_station.png'),
        ('rmse', 'RMSE (°C)', 'Raiz do erro quadrático médio (RMSE)', None, 'rmse_by_station.png')
    ]:
        fig, ax = plt.subplots(figsize=(12, 5))

        svr_values = [svr_all[station][metric]  for station in stations]
        lstm_values = [lstm_all[station][metric] for station in stations if station in lstm_all]

        bars_svr = ax.bar(x - width/2, svr_values, width, label='SVR', color=COLOR_SVR, alpha=0.85)
        bars_lstm = ax.bar(x + width/2, lstm_values, width, label='LSTM', color=COLOR_LSTM, alpha=0.85)

        for bar in list(bars_svr) + list(bars_lstm):
            ax.text(
                bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.01,
                f'{bar.get_height():.2f}',
                ha='center', va='bottom', fontsize=8, color=TEXT_COLOR
            )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha='right')
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight='bold', pad=12)
        ax.legend()
        ax.spines[['top', 'right']].set_visible(False)

        if ylim:
            ax.set_ylim(*ylim)

        fig.tight_layout()
        _save(fig, 'r2_rmse', filename)



def plot_erp_scatter(
    station: str,
    svr_df: pd.DataFrame,
    lstm_df: pd.DataFrame
) -> None:
    '''
    Plota o erro relativo percentual em função da temperatura real para
    SVR e LSTM lado a lado.

    Args:
        station:
            Nome da estação.

        svr_df:
            DataFrame com os valores reais e previstos pelo SVR.

        lstm_df:
            DataFrame com os valores reais e previstos pelo LSTM.

    Retorna:
        None
    '''

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    fig.suptitle(f'Erro relativo percentual: {station}', fontweight='bold', fontsize=13)

    for ax, df, label, color in [
        (axes[0], svr_df, 'SVR', COLOR_SVR),
        (axes[1], lstm_df, 'LSTM', COLOR_LSTM)
    ]:
        erp = _erp(df).dropna()
        ax.scatter(df['tbseco'].dropna(), erp, color=color, s=8, alpha=0.4)
        ax.axhline(0, color=TEXT_COLOR, linewidth=0.8, linestyle='--')
        ax.set_title(label, pad=12)
        ax.set_xlabel('Temperatura média do ar (°C)')
        ax.set_ylabel('Erro relativo (%)')
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
        ax.spines[['top', 'right']].set_visible(False)

    fig.tight_layout()
    _save(fig, 'erp_scatter', f'erp_scatter_{_slug(station)}.png')



def plot_erp_hist(
    station: str,
    svr_df: pd.DataFrame,
    lstm_df: pd.DataFrame
) -> None:
    '''
    Plota a distribuição do erro relativo percentual para SVR e LSTM
    lado a lado.

    Args:
        station:
            Nome da estação.

        svr_df:
            DataFrame com os valores reais e previstos pelo SVR.

        lstm_df:
            DataFrame com os valores reais e previstos pelo LSTM.

    Retorna:
        None
    '''

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    fig.suptitle(f'Distribuição do erro relativo: {station}', fontweight='bold', fontsize=13)

    svr_erp = _erp(svr_df).dropna()
    lstm_erp = _erp(lstm_df).dropna()
    x_min = min(svr_erp.min(), lstm_erp.min())
    x_max = max(svr_erp.max(), lstm_erp.max())

    for ax, erp, label, color in [
        (axes[0], svr_erp, 'SVR',  COLOR_SVR),
        (axes[1], lstm_erp, 'LSTM', COLOR_LSTM)
    ]:
        ax.hist(erp, bins=50, color=color, alpha=0.85, edgecolor='white', range=(x_min, x_max))
        ax.axvline(erp.mean(), color=TEXT_COLOR, linewidth=1.2, linestyle='--',
                   label=f'Média: {erp.mean():.2f}%')
        
        ax.set_title(label, pad=12)
        ax.set_xlabel('Erro relativo (%)')
        ax.set_ylabel('Frequência')
        ax.set_xlim(x_min, x_max)
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
        ax.legend(fontsize=9)
        ax.spines[['top', 'right']].set_visible(False)

    fig.tight_layout()
    _save(fig, 'erp_hist', f'erp_hist_{_slug(station)}.png')



def plot_erp_scatter_global(
    svr_results: Dict[str, pd.DataFrame],
    lstm_results: Dict[str, pd.DataFrame],
    stations: List[str]
) -> None:
    '''
    Plota o erro relativo percentual em função da temperatura real para
    todos os dados consolidados de SVR e LSTM lado a lado.

    Args:
        svr_results:
            Dicionário com os DataFrames de previsão do SVR por estação.

        lstm_results:
            Dicionário com os DataFrames de previsão do LSTM por estação.

        stations:
            Lista de nomes das estações.

    Retorna:
        None
    '''

    svr_temp,  svr_erp_values = [], []
    lstm_temp, lstm_erp_values = [], []

    for station in stations:
        svr_df = svr_results.get(station)
        lstm_df = lstm_results.get(station)

        if svr_df is not None:
            erp = _erp(svr_df).dropna()
            svr_temp.extend(svr_df['tbseco'].dropna().values)
            svr_erp_values.extend(erp.values)

        if lstm_df is not None:
            erp = _erp(lstm_df).dropna()
            lstm_temp.extend(lstm_df['tbseco'].dropna().values)
            lstm_erp_values.extend(erp.values)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    fig.suptitle('Erro relativo percentual: todas as estações', fontweight='bold', fontsize=13)

    for ax, temp, erp, label, color in [
        (axes[0], svr_temp,  svr_erp_values, 'SVR', COLOR_SVR),
        (axes[1], lstm_temp, lstm_erp_values, 'LSTM', COLOR_LSTM)
    ]:
        ax.scatter(temp, erp, color=color, s=4, alpha=0.3)
        ax.axhline(0, color=TEXT_COLOR, linewidth=0.8, linestyle='--')
        ax.set_title(label, pad=12)
        ax.set_xlabel('Temperatura média do ar (°C)')
        ax.set_ylabel('Erro relativo (%)')
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
        ax.spines[['top', 'right']].set_visible(False)

    fig.tight_layout()
    _save(fig, 'erp_scatter', 'erp_scatter_global.png')



def plot_erp_hist_global(
    svr_results: Dict[str, pd.DataFrame],
    lstm_results: Dict[str, pd.DataFrame],
    stations: List[str]
) -> None:
    '''
    Plota a distribuição do erro relativo percentual para todos os dados
    consolidados de SVR e LSTM lado a lado.

    Args:
        svr_results:
            Dicionário com os DataFrames de previsão do SVR por estação.

        lstm_results:
            Dicionário com os DataFrames de previsão do LSTM por estação.

        stations:
            Lista de nomes das estações.

    Retorna:
        None
    '''

    svr_erp_values, lstm_erp_values = [], []

    for station in stations:
        svr_df = svr_results.get(station)
        lstm_df = lstm_results.get(station)

        if svr_df is not None:
            svr_erp_values.extend(_erp(svr_df).dropna().values)
        if lstm_df is not None:
            lstm_erp_values.extend(_erp(lstm_df).dropna().values)

    svr_erp = np.array(svr_erp_values)
    lstm_erp = np.array(lstm_erp_values)
    x_min = min(svr_erp.min(), lstm_erp.min())
    x_max = max(svr_erp.max(), lstm_erp.max())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    fig.suptitle('Distribuição do erro relativo: todas as estações', fontweight='bold', fontsize=13)

    for ax, erp, label, color in [
        (axes[0], svr_erp, 'SVR', COLOR_SVR),
        (axes[1], lstm_erp, 'LSTM', COLOR_LSTM)
    ]:
        ax.hist(erp, bins=50, color=color, alpha=0.85, edgecolor='white', range=(x_min, x_max))
        ax.axvline(erp.mean(), color=TEXT_COLOR, linewidth=1.2, linestyle='--',
                   label=f'Média: {erp.mean():.2f}%')
        
        ax.set_title(label, pad=12)
        ax.set_xlabel('Erro relativo (%)')
        ax.set_ylabel('Frequência')
        ax.set_xlim(x_min, x_max)
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
        ax.legend(fontsize=9)
        ax.spines[['top', 'right']].set_visible(False)

    fig.tight_layout()
    _save(fig, 'erp_hist', 'erp_hist_global.png')



def main():
    _setup_style()

    svr_params = load_params(SVR_PARAMS_PATH)
    lstm_params = load_params(LSTM_PARAMS_PATH)

    svr_all = svr_params.get('metrics_by_station', {})
    lstm_all = lstm_params.get('metrics_by_station', {})
    stations = sorted(svr_all.keys())

    svr_results = load_results(SVR_RESULTS_DIR, 'svr', stations)
    lstm_results = load_results(LSTM_RESULTS_DIR, 'lstm', stations)

    print('Gerando gráficos de barras...')
    plot_metrics_bar(stations, svr_all, lstm_all)

    print('Gerando gráficos globais de ERP...')
    plot_erp_scatter_global(svr_results, lstm_results, stations)
    plot_erp_hist_global(svr_results, lstm_results, stations)

    for station in stations:
        svr_df  = svr_results.get(station)
        lstm_df = lstm_results.get(station)

        if svr_df is None or lstm_df is None:
            print(f' {station}: dados não encontrados, pulando.')
            continue

        print(f'\n Gerando gráficos: {station}...')
        plot_series(station, svr_df, lstm_df, svr_all[station], lstm_all.get(station, {}))
        plot_erp_scatter(station, svr_df, lstm_df)
        plot_erp_hist(station, svr_df, lstm_df)

    print(f'\n Todos os gráficos salvos em {OUTPUT_DIR}.')



if __name__ == '__main__':
    main()