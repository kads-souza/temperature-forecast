import numpy as np
import pandas as pd
from pathlib import Path

RAW_DIR = Path('datasets/raw')
OUTPUT_PATH = Path('datasets/processed/processed_data.csv')

# Os códigos, nomes das estações de interesse nos arquivos .csv e o
# nome das estações formatados.
STATIONS = {
    'A771': ('sao_paulo_interlagos', 'São Paulo (Interlagos)'),
    'A701': ('sao_paulo_mirante', 'São Paulo (Mirante)'),
    'A652': ('rio_forte_copacabana', 'Rio de Janeiro (Forte de Copacabana)'),
    'A636': ('rio_jacarepagua', 'Rio de Janeiro (Jacarepaguá)'),
    'A621': ('rio_vila_militar', 'Rio de Janeiro (Vila Militar)'),
    'A602': ('rio_marambaia', 'Rio de Janeiro (Marambaia)'),
    'A001': ('brasilia', 'Brasília'),
    'A305': ('fortaleza', 'Fortaleza'),
    'A401': ('salvador_zoobotanico', 'Salvador (Parque Zoobotânico Getúlio Vargas)'),
    'A456': ('salvador_radio_farol', 'Salvador (Rádio Farol)')
}

# As colunas que permanecerão no conjunto de dados após a mudança de frequência
# temporal.
DAILY_COLUMNS = {
    'precipitacao': 'precipitacao',
    'radiacao': 'radiacao',
    'tbseco': 'tbseco',
    'torvalho': 'torvalho',
    'patm': 'patm',
    'ur': 'ur',
    'vnt': 'vnt'
}

# Temperaturas mínimas e máximas histórias no país (°C)
TEMP_MAX = 44.8
TEMP_MIN = -14.0

SEPARATOR = ';'
DECIMAL = ','

# Cutoff para a extração de dados
DATE_CUTOFF = '2025-02-28'



def load_station(
    code: str, 
    file_stem: str
) -> pd.DataFrame|None:
    '''
    Lê o arquivo .csv de uma estação e retorna um DataFrame.

    As colunas já estão padronizadas pelo extract_csv.py, portanto
    nenhuma renomeação é necessária nesta etapa.

    Args:
        code:
            Código da estação meteorológica.

        file_stem:
            Sufixo do nome do arquivo em datasets/raw/
            (ex: 'brasilia' -> 'A001_brasilia.csv').

    Retorna:
        DataFrame com os dados da estação, ou None se o arquivo não
        for encontrado.
    '''

    path = RAW_DIR/f'{code}_{file_stem}.csv'

    if not path.exists():
        print(f' Arquivo não encontrado: {path}')
        return None

    df = pd.read_csv(path, sep=SEPARATOR, decimal=DECIMAL, encoding='utf-8-sig', low_memory=False)

    numeric_columns = [column for column in df.columns if column not in ('data', 'hora')]
    df[numeric_columns] = df[numeric_columns].apply(pd.to_numeric, errors='coerce')

    return df



def replace_missing(
    df: pd.DataFrame
) -> pd.DataFrame:
    '''
    Substitui as observações com valores iguais a -9999 por nulos.

    Args:
        df:
            DataFrame com os dados brutos da estação.

    Retorna:
        DataFrame com os valores -9999 substituídos por NaN.
    '''

    return df.replace(-9999.0, np.nan)



def remove_outliers(
    df: pd.DataFrame
) -> pd.DataFrame:
    '''
    Remove observações com temperatura do ar fora dos extremos históricos
    registrados no Brasil.

    Args:
        df:
            DataFrame com os dados brutos da estação.

    Retorna:
        DataFrame sem as observações com temperatura discrepante.
    '''

    if 'tbs' not in df.columns:
        return df

    before = len(df)
    df = df[~((df['tbs'] > TEMP_MAX) | (df['tbs'] < TEMP_MIN))]
    removed = before - len(df)

    if removed > 0:
        print(f' {removed} observações discrepantes removidas.')

    return df



def aggregate_daily(
    df: pd.DataFrame
) -> pd.DataFrame:
    '''
    Agrega os dados de frequência horária para diária calculando a média
    das leituras horárias de cada variável.

    As variáveis de mínimo e máximo da hora anterior e a direção do vento
    são descartadas, pois perdem o sentido após a mudança de frequência
    temporal.

    Args:
        df:
            DataFrame com os dados na frequência horária, com coluna
            'data' e as colunas definidas em DAILY_COLUMNS.

    Retorna:
        DataFrame indexado pela data com uma linha por dia e as colunas
        definidas em DAILY_COLUMNS.
    '''

    df['data'] = pd.to_datetime(df['data'], errors='coerce')
    df = df.set_index('data')
    df.rename(columns={'tbs': 'tbseco', 'torv': 'torvalho', 'vnt_vel': 'vnt'}, inplace=True)

    available = [column for column in DAILY_COLUMNS.keys() if column in df.columns]
    missing = set(DAILY_COLUMNS.keys()) - set(available)

    if missing:
        print(f' Colunas não encontradas e ignoradas: {missing}')

    grouped = df.groupby(pd.Grouper(freq='D'))
    daily = grouped[available].mean()
    return daily



def add_temporal_features(
    df: pd.DataFrame
) -> pd.DataFrame:
    '''
    Adiciona variáveis temporais ao DataFrame diário.

    O ano é incluído como valor inteiro. O mês e o dia são transformados
    em encodings cíclicos com as funções seno e cosseno, de forma a
    preservar a continuidade entre os extremos do ciclo e melhorar a 
    convergência dos modelos durante o treinamento.

    Args:
        df:
            DataFrame indexado pela data, em frequência diária.

    Retorna:
        DataFrame com as colunas 'ano', 'mes_cos', 'mes_sin', 'dia_cos'
        e 'dia_sin' adicionadas.
    '''

    df['ano'] = df.index.year

    df['mes_cos'] = np.cos(df.index.month*2*np.pi/12)
    df['mes_sin'] = np.sin(df.index.month*2*np.pi/12)

    df['dia_cos'] = np.cos(df.index.day*2*np.pi/30)
    df['dia_sin'] = np.sin(df.index.day*2*np.pi/30)

    return df



def dummify(
    df: pd.DataFrame
) -> pd.DataFrame:
    '''
    Cria variáveis dummy para a coluna categórica 'estacao' e as
    concatena ao DataFrame.

    Todas as categorias são mantidas. A coluna original é mantida 
    para facilitar filtros e análises posteriores.

    Args:
        df:
            DataFrame consolidado com a coluna 'estacao'.

    Retorna:
        DataFrame com as colunas dummy de estação adicionadas antes da
        coluna 'estacao' original.
    '''

    dummies = pd.get_dummies(df['estacao'], prefix='estacao')
    df = pd.concat([df.drop(columns=['estacao']), dummies, df[['estacao']]], axis=1)
    return df



def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    station_dataframes = []

    for code, (file_stem, display_name) in STATIONS.items():
        print(f'Processando {display_name} ({code})...')

        df = load_station(code, file_stem)
        if df is None:
            continue

        df = replace_missing(df)
        df = remove_outliers(df)
        df = aggregate_daily(df)
        df = add_temporal_features(df)

        df = df[df.index <= DATE_CUTOFF]
        df.dropna(inplace=True)

        df['estacao'] = display_name
        station_dataframes.append(df)

        print(f' {len(df):,} observações diárias.')

    if not station_dataframes:
        print('Nenhum dado encontrado. Verifique o caminho configurado em RAW_DIR.')
        return

    consolidated = pd.concat(station_dataframes)
    consolidated = consolidated.reset_index()
    consolidated = dummify(consolidated)

    consolidated.to_csv(OUTPUT_PATH, index=False, sep=SEPARATOR, encoding='utf-8-sig')

    print(f'\n {len(consolidated):,} observações totais salvas em {OUTPUT_PATH}.')
    print('Pré-processamento concluído!')



if __name__ == '__main__':
    main()