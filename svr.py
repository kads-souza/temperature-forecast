import os
import json
import random
import numpy as np
import pandas as pd
from typing import Tuple, Dict

from functools import partial
from pathlib import Path
from hyperopt.pyll.base import scope
from hyperopt import hp, fmin, tpe, STATUS_OK, space_eval
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, root_mean_squared_error

import warnings
warnings.filterwarnings('ignore')

DATA_PATH = Path('datasets/processed/processed_data.csv')
OUTPUT_DIR = Path('models/svr')

TARGET = 'tbseco'

# Número de dias utilizados na sliding window
WINDOW_LENGTH = 7

# Número de folds utilizados na validação cruzada
FOLDS = 5

# Número de iterações utilizados na otimização
MAX_EVALS = 100

SEPARATOR = ';'

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)

TEMPORAL_COLUMNS = [
    'ano', 
    'mes_cos', 
    'mes_sin', 
    'dia_cos', 
    'dia_sin'
]

# Prefixos de colunas que não recebem lag: colunas temporais e dummies de estação.
# Elas são informações contextuais independentes do histórico recente.
NO_LAG_PREFIXES = tuple(TEMPORAL_COLUMNS) + ('estacao_',)

KERNELS = [
    'linear', 
    'poly', 
    'rbf', 
    'sigmoid'
]

GAMMAS  = [
    'scale', 
    'auto'
]

# Espaço de busca definido para a otimização dos hiperparâmetros
SPACE = {
    'kernel_params': hp.choice('kernel_type', [
        {
            'kernel': KERNELS[0],
            'degree_linear': hp.choice('degree_linear', [3]),
            'coef0_linear': hp.choice('coef0_linear', [0]),
            'gamma_linear': hp.choice('gamma_linear', GAMMAS)
        },
        {
            'kernel': KERNELS[1],
            'degree_poly': scope.int(hp.quniform('degree_poly', 2, 6, 1)),
            'coef0_poly': hp.uniform('coef0_poly', -10, 10),
            'gamma_poly': hp.choice('gamma_poly', GAMMAS)
        },
        {
            'kernel': KERNELS[2],
            'degree_rbf': hp.choice('degree_rbf', [3]),
            'coef0_rbf': hp.choice('coef0_rbf', [0]),
            'gamma_rbf': hp.choice('gamma_rbf', GAMMAS)
        },
        {
            'kernel': KERNELS[3],
            'degree_sigmoid': hp.choice('degree_sigmoid', [3]),
            'coef0_sigmoid': hp.uniform('coef0_sigmoid', -10, 10),
            'gamma_sigmoid': hp.choice('gamma_sigmoid', GAMMAS)
        }
    ]),
    'c': hp.loguniform('c', np.log(1), np.log(100)),
    'epsilon': hp.loguniform('epsilon', np.log(1e-3), np.log(3))
}



def add_lags(
    df: pd.DataFrame
) -> pd.DataFrame:
    '''
    Cria variáveis lag para todas as colunas que não são temporais.

    Para cada coluna e para cada lag de 1 até WINDOW_LENGTH, cria
    uma nova coluna com o sufixo '_N', onde N é o número de dias de
    lag. Linhas com valores nulos resultantes desse processo são 
    removidas

    Args:
        df:
            DataFrame diário com as variáveis preditoras e o alvo.

    Retorna:
        DataFrame com as variáveis lag adicionadas.
    '''

    lag_columns = [
        column for column in df.columns
        if not any(column.startswith(prefix) for prefix in NO_LAG_PREFIXES)
    ]

    for column in lag_columns:
        for lag in range(1, WINDOW_LENGTH + 1):
            df[f'{column}_{lag}'] = df[column].shift(lag)
    return df.dropna()



def scale_and_split(
    df: pd.DataFrame,
    train_end: float
) -> Tuple:
    '''
    Divide o DataFrame em treino e teste, ajusta o StandardScaler no
    treino e aplica a transformação em ambos os conjuntos.

    Args:
        df:
            DataFrame com as variáveis explicativas e o target.

        train_end:
            Proporção do DataFrame a usar como treino.

    Retorna:
        Uma tupla com os arrays X_train, y_train, X_test, y_test, scaler e o DataFrame test_s
        padronizado.
    '''

    split = int(train_end*len(df))
    train, test = df.iloc[:split], df.iloc[split:]

    scaler = StandardScaler().fit(train)
    train_s = pd.DataFrame(scaler.transform(train), index=train.index, columns=df.columns)
    test_s = pd.DataFrame(scaler.transform(test),  index=test.index,  columns=df.columns)

    X_train, y_train = train_s.drop(columns=[TARGET]).values, train_s[TARGET].values
    X_test,  y_test = test_s.drop(columns=[TARGET]).values, test_s[TARGET].values

    return X_train, y_train, X_test, y_test, scaler, test_s



def inverse_scale(
    scaler: StandardScaler,
    n_columns: int,
    target_index: int,
    y_scaled: np.ndarray
) -> np.ndarray:
    '''
    Reverte a padronização de um array.

    Args:
        scaler:
            StandardScaler ajustado no conjunto de treino.

        n_columns:
            Número total de colunas do DataFrame original.

        target_index:
            Índice do target no DataFrame original.

        y_scaled:
            Array padronizado.

    Retorna:
        Array com os valores na escala original.
    '''

    repeated = np.repeat(y_scaled.reshape(-1, 1), n_columns, axis=1)
    return scaler.inverse_transform(repeated)[:, target_index]



def build_svr(
    params: Dict
) -> SVR:
    '''
    Constrói um modelo SVR com os hiperparâmetros especificados.

    Os parâmetros específicos de cada kernel (degree, coef0, gamma) são
    incluídos apenas quando aplicáveis ao kernel selecionado.

    Args:
        params:
            Dicionário de hiperparâmetros no formato retornado por
            decode_params().

    Retorna:
        Instância do modelo SVR.
    '''

    kernel = params['kernel']

    kwargs = {
        'kernel': kernel,
        'C': params['c'],
        'epsilon': params['epsilon'],
        'tol': 1e-6,
        'max_iter': 1000
    }

    if kernel in ('poly', 'sigmoid'):
        kwargs['coef0'] = params['coef0']

    if kernel != 'linear':
        kwargs['gamma'] = params['gamma']
        
    if kernel == 'poly':
        kwargs['degree'] = params['degree']

    return SVR(**kwargs)



def decode_params(
    best: Dict
) -> Dict:
    '''
    Converte o dicionário de índices retornado pelo hyperopt para um
    dicionário com os valores reais dos hiperparâmetros.

    Args:
        best:
            Dicionário de índices retornado por space_eval(SPACE, fmin(...)).

    Retorna:
        Dicionário com os hiperparâmetros prontos para uso em
        build_svr().
    '''

    kp = best['kernel_params']
    kernel = kp['kernel']

    return {
        'kernel': kernel,
        'c': best['c'],
        'epsilon': best['epsilon'],
        'degree': int(kp.get(f'degree_{kernel}', 3)),
        'coef0': kp.get(f'coef0_{kernel}', 0),
        'gamma': kp.get(f'gamma_{kernel}', 'scale')
    }



def evaluate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict:
    '''
    Calcula as métricas de avaliação do modelo.

    Args:
        y_true:
            Array com os valores reais na escala original.

        y_pred:
            Array com os valores previstos na escala original.

    Retorna:
        Dicionário com R2, RMSE e MSE.
    '''

    return {
        'r2': round(r2_score(y_true, y_pred), 4),
        'rmse': round(root_mean_squared_error(y_true, y_pred), 4),
        'mse': round(mean_squared_error(y_true, y_pred), 4)
    }



def evaluate_station(
    test_df: pd.DataFrame,
    model: SVR,
    scaler: StandardScaler,
    n_columns: int,
    target_index: int,
    station: str,
    results_dir: Path
) -> Dict:
    '''
    Avalia o modelo no subconjunto de teste de uma estação e salva as
    previsões em um arquivo .csv.

    Args:
        test_df:
            Subconjunto do conjunto com os dados de teste padronizados 
            da estação.

        model:
            Modelo SVR treinado.

        scaler:
            StandardScaler ajustado no conjunto de treino.

        n_columns:
            Número total de colunas do DataFrame de modelagem.

        target_index:
            Índice do target no DataFrame de modelagem.

        station:
            Nome da estação, sem o prefixo 'estacao_'.

        results_dir:
            Diretório onde o arquivo .csv de previsões será salvo.

    Retorna:
        Dicionário com as métricas R2, RMSE e MSE da estação.
    '''

    X = test_df.drop(columns=[TARGET]).values
    y = test_df[TARGET].values

    y_pred = inverse_scale(scaler, n_columns, target_index, model.predict(X))
    y_true = inverse_scale(scaler, n_columns, target_index, y)
    metrics = evaluate_metrics(y_true, y_pred)

    slug = station.lower().replace(' ', '_').replace('(', '').replace(')', '')

    pd.DataFrame(
        {'tbseco': y_true, 'tbseco_previsto': y_pred},
        index=test_df.index
    ).rename_axis('data').to_csv(
        results_dir/f'svr_{slug}.csv',
        sep=SEPARATOR,
        encoding='utf-8-sig'
    )

    return metrics


def objective(
    raw_params: Dict,
    df: pd.DataFrame,
    run_state: Dict
) -> Dict:
    '''
    Função objetivo a ser minimizada pelo algoritmo TPE.

    Avalia o modelo SVR com validação cruzada forward-chaining e imprime
    os parâmetros sempre que um novo mínimo em termos de MSE é encontrado.

    Args:
        raw_params:
            Dicionário de hiperparâmetros proposto pelo hyperopt.

        df:
            DataFrame completo com lags.

        run_state:
            Dicionário que rastreia o número de execuções e o
            melhor MSE encontrado até o momento.

    Retorna:
        Dicionário com as chaves 'loss', 'loss_variance' e 'status'.
    '''

    params = decode_params(raw_params)
    model = build_svr(params)
    percentage = np.arange(0, 1, FOLDS**(-1)) + FOLDS**(-1)
    n_columns = df.shape[1]
    target_idx = df.columns.get_loc(TARGET)
    mse_list = []

    for i in range(len(percentage) - 1):
        X_train, y_train, X_test, y_test, scaler, _ = scale_and_split(df, percentage[i])
        model.fit(X_train, y_train)
        y_pred = inverse_scale(scaler, n_columns, target_idx, model.predict(X_test))
        y_true = inverse_scale(scaler, n_columns, target_idx, y_test)
        mse_list.append(mean_squared_error(y_true, y_pred))

    loss = np.mean(mse_list)
    var = np.var(mse_list)
    run_state['run'] += 1

    if loss < run_state['best_loss']:
        run_state['best_loss'] = loss
        print(f' run {run_state['run']:>3} | MSE: {loss:.4f} | var: {var:.4f} | {params}')

    return {
        'loss': loss, 
        'loss_variance': var, 
        'status': STATUS_OK
    }



def main():
    params_dir = OUTPUT_DIR/'params'
    results_dir = OUTPUT_DIR/'results'
    params_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    df = (
        pd.read_csv(DATA_PATH, sep=SEPARATOR, encoding='utf-8-sig')
        .assign(data=lambda x: pd.to_datetime(x['data']))
        .set_index('data')
        .drop(columns=['estacao'])
    )

    dummy_columns = [column for column in df.columns if column.startswith('estacao_')]
    stations = [column.replace('estacao_', '') for column in dummy_columns]
    train_percentage = 1 - 1/FOLDS

    # Aplica add_lags por estação para evitar que o shift() crie lags
    # com dados de outras estações. Faz o split e concatena treino e
    # teste separadamente, garantindo que cada estação contribua com
    # seus próprios 80%/20%.
    train_dataframes, test_dataframes = [], []
    for station in stations:
        station_df = add_lags(df[df[f'estacao_{station}'] == True].copy())
        split = int(train_percentage*len(station_df))
        train_dataframes.append(station_df.iloc[:split])
        test_dataframes.append(station_df.iloc[split:])

    train_df = pd.concat(train_dataframes)
    test_df = pd.concat(test_dataframes)

    n_columns = train_df.shape[1]
    target_index = train_df.columns.get_loc(TARGET)

    scaler = StandardScaler().fit(train_df)
    train_s = pd.DataFrame(scaler.transform(train_df), index=train_df.index, columns=train_df.columns)
    test_s = pd.DataFrame(scaler.transform(test_df),  index=test_df.index,  columns=train_df.columns)

    X_train = train_s.drop(columns=[TARGET]).values
    y_train = train_s[TARGET].values

    print('\n Otimizando hiperparâmetros...')
    run_state = {'run': 0, 'best_loss': 1e10}

    best_raw = fmin(
        fn=partial(objective, df=train_df, run_state=run_state),
        space=SPACE,
        algo=partial(tpe.suggest, gamma=0.2),
        max_evals=MAX_EVALS,
        rstate=np.random.default_rng(SEED),
        verbose=False
    )

    params = decode_params(space_eval(SPACE, best_raw))
    print(f'\n Melhores hiperparâmetros: {params}')

    print('\n Treinando modelo final...')
    model = build_svr(params)
    model.fit(X_train, y_train)

    print('\n Avaliando por estação...')
    all_metrics = {}

    for station in stations:
        station_mask = test_df[f'estacao_{station}'] == True
        station_test = test_s[station_mask]

        if station_test.empty:
            print(f' {station}: sem dados no conjunto de teste.')
            continue

        metrics = evaluate_station(
            station_test, model, scaler, n_columns,
            target_index, station, results_dir
        )

        all_metrics[station] = metrics
        print(f'\n {station}')
        print(f" R2: {metrics['r2']}")
        print(f" RMSE: {metrics['rmse']} °C")
        print(f" MSE: {metrics['mse']}")

    with open(params_dir/'svr_params.json', 'w', encoding='utf-8') as f:
        json.dump({**params, 'metrics_by_station': all_metrics}, f, indent=4, ensure_ascii=False)

    print('\n Treinamento concluído!')



if __name__ == '__main__':
    main()