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
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, root_mean_squared_error

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, InputLayer
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

import warnings
warnings.filterwarnings('ignore')

DATA_PATH  = Path('datasets/processed/processed_data.csv')
OUTPUT_DIR = Path('models/lstm')

TARGET = 'tbseco'

# Número de dias utilizados na sliding window
WINDOW_LENGTH = 7
DELAY = 1

# Número de folds utilizados na validação cruzada
FOLDS = 5

# Número de iterações utilizados na otimização
MAX_EVALS = 100

SEPARATOR = ';'

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
tf.random.set_seed(SEED)
tf.config.experimental.enable_op_determinism()

# Configurações do modelo
EPOCHS = 200
BATCH_SIZE = 64
VALIDATION_SPLIT = .2
INITIALIZER = tf.keras.initializers.GlorotUniform(seed=SEED)

# Funções de ativação utilizadas
ACTIVATIONS = [
    'linear', 
    'tanh', 
    'relu'
]

# Espaço de busca definido para a otimização dos hiperparâmetros
SPACE = {
    'lstm': hp.choice('n_lstm_layers', [
        {'layers': 1, 'units': scope.int(hp.quniform('units_1', 32, 128, 16))},
        {'layers': 2, 'units': scope.int(hp.quniform('units_2', 32, 128, 16))}
    ]),
    'dense': hp.choice('n_dense_layers', [
        {'layers': 0, 'units': 0},
        {'layers': 1, 'units': scope.int(hp.quniform('dense_units_1', 64, 256, 32))},
        {'layers': 2, 'units': scope.int(hp.quniform('dense_units_2', 64, 256, 32))}
    ]),
    'lstm_activation': hp.choice('lstm_activation',  ACTIVATIONS),
    'dense_activation': hp.choice('dense_activation', ACTIVATIONS),
    'learning_rate': hp.loguniform('learning_rate', np.log(1e-5), np.log(1e-2)),
    'dropout_rate': hp.quniform('dropout_rate', 0.2, 0.6, 0.1)
}

CALLBACKS = [
    EarlyStopping(
        monitor='val_loss',
        patience=30,
        restore_best_weights=True
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=.25,
        patience=15
    )
]



def format_data(
    df: pd.DataFrame,
    target: str,
    window_length: int,
    delay: int
) -> Tuple[np.ndarray, np.ndarray]:
    '''
    Utiliza uma sliding window para formatar os dados.

    Para cada instante i, cria uma janela com as window_length linhas
    anteriores como features e o valor do target no instante
    (i + window_length + delay - 1) como alvo.

    Args:
        df:
            DataFrame com as variáveis explicativas e o target.

        target:
            Nome da coluna alvo.

        window_length:
            Número de passos temporais por janela.

        delay:
            Número de dias à frente a prever.

    Retorna:
        Tupla (X, y) onde X tem shape (amostras, window_length, n_features)
        e y tem shape (amostras,).
    '''

    X, y = [], []
    for i in range(len(df) - window_length - delay + 1):
        X.append(df.iloc[i:i + window_length].values)
        y.append(df.iloc[i + window_length + delay - 1][target])
    return np.array(X), np.array(y)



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
            Proporção do DataFrame que será utilizado como treino.

    Retorna:
        Tupla (train_s, test_s, scaler) com os DataFrames padronizados e
        o scaler ajustado no treino.
    '''

    split = int(train_end*len(df))
    train = df.iloc[:split]
    test = df.iloc[split:]

    scaler = StandardScaler().fit(train)
    train_s = pd.DataFrame(scaler.transform(train), index=train.index, columns=df.columns)
    test_s = pd.DataFrame(scaler.transform(test),  index=test.index,  columns=df.columns)

    return train_s, test_s, scaler



def inverse_scale(
    scaler: StandardScaler,
    n_columns: int,
    target_index: int,
    y_scaled: np.ndarray
) -> np.ndarray:
    '''
    Aplica a transformação inversa em um array padronizado.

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



def build_lstm(
    params: Dict,
    n_features: int
) -> Sequential:
    '''
    Constrói e compila um modelo LSTM com os hiperparâmetros especificados.

    Args:
        params:
            Dicionário de hiperparâmetros no formato retornado por
            decode_params().

        n_features:
            Número de features de entrada (dimensão da janela temporal).

    Retorna:
        Modelo LSTM compilado.
    '''

    n_lstm_layers = params['lstm']['layers']
    lstm_units = params['lstm']['units']
    n_dense_layers = params['dense']['layers']
    dense_units = params['dense']['units']

    model = Sequential()
    model.add(InputLayer(shape=(DELAY, n_features)))

    for i in range(n_lstm_layers):
        model.add(LSTM(
            units=lstm_units,
            activation=params['lstm_activation'],
            kernel_initializer=INITIALIZER,
            return_sequences=(i < n_lstm_layers - 1)
        ))
        model.add(Dropout(rate=params['dropout_rate']))

    for _ in range(n_dense_layers):
        model.add(Dense(
            units=dense_units,
            activation=params['dense_activation'],
            kernel_initializer=INITIALIZER
        ))
        model.add(Dropout(rate=params['dropout_rate']))

    model.add(Dense(units=1, kernel_initializer=INITIALIZER))

    model.compile(
        loss='mse',
        metrics=['r2_score'],
        optimizer=Adam(learning_rate=params['learning_rate'])
    )
    return model



def decode_params(
    best: Dict
) -> Dict:
    '''
    Converte o dicionário retornado pelo hyperopt para um dicionário
    com os valores reais dos hiperparâmetros.

    Args:
        best:
            Dicionário retornado por space_eval(SPACE, fmin(...)).

    Retorna:
        Dicionário com os hiperparâmetros prontos para uso em
        build_lstm().
    '''

    return {
        'lstm': best['lstm'],
        'dense': best['dense'],
        'lstm_activation': ACTIVATIONS[best['lstm_activation']] if isinstance(best['lstm_activation'], int) else best['lstm_activation'],
        'dense_activation': ACTIVATIONS[best['dense_activation']] if isinstance(best['dense_activation'], int) else best['dense_activation'],
        'learning_rate': best['learning_rate'],
        'dropout_rate': best['dropout_rate']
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
    model: Sequential,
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
            Modelo LSTM treinado.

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

    X, y = format_data(test_df, TARGET, WINDOW_LENGTH, DELAY)
    y_pred = inverse_scale(scaler, n_columns, target_index, model.predict(X, verbose=False).flatten())
    y_true = inverse_scale(scaler, n_columns, target_index, y)
    metrics = evaluate_metrics(y_true, y_pred)

    slug = station.lower().replace(' ', '_').replace('(', '').replace(')', '')
    pd.DataFrame(
        {'tbseco': y_true, 'tbseco_previsto': y_pred},
        index=test_df.index[WINDOW_LENGTH + DELAY - 1:]
    ).rename_axis('data').to_csv(
        results_dir/f'lstm_{slug}.csv',
        sep=SEPARATOR,
        encoding='utf-8-sig'
    )

    return metrics



def objective(
    raw_params: Dict,
    train_df: pd.DataFrame,
    n_features: int,
    n_columns: int,
    target_index: int,
    scaler: StandardScaler,
    run_state: Dict
) -> Dict:
    '''
    Função objetivo minimizada pelo algoritmo TPE.

    Avalia o modelo LSTM com validação cruzada forward-chaining e imprime
    os parâmetros sempre que um novo mínimo em termos de MSE é encontrado.

    Args:
        raw_params:
            Dicionário de hiperparâmetros proposto pelo hyperopt.

        train_df:
            DataFrame de treino escalado, pronto para modelagem.

        n_features:
            Número de features de entrada.

        n_columns:
            Número total de colunas do DataFrame de modelagem.

        target_index:
            Índice do target no DataFrame de modelagem.

        scaler:
            StandardScaler ajustado no conjunto de treino completo.

        run_state:
            Dicionário mutável que rastreia o número de execuções e o
            melhor MSE encontrado até o momento.

    Retorna:
        Dicionário com as chaves 'loss', 'loss_variance' e 'status'.
    '''

    params = decode_params(raw_params)
    percentage = np.arange(0, 1, FOLDS**(-1)) + FOLDS**(-1)
    mse_list = []

    for i in range(len(percentage) - 1):
        split = int(percentage[i] * len(train_df))
        fold_train = train_df.iloc[:split]
        fold_val = train_df.iloc[split:int(percentage[i + 1]*len(train_df))]

        X_train, y_train = format_data(fold_train, TARGET, WINDOW_LENGTH, DELAY)
        X_val, y_val = format_data(fold_val, TARGET, WINDOW_LENGTH, DELAY)

        model = build_lstm(params, n_features)
        model.fit(
            X_train, y_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            validation_data=(X_val, y_val),
            callbacks=CALLBACKS,
            verbose=False
        )

        y_pred = inverse_scale(scaler, n_columns, target_index, model.predict(X_val, verbose=False).flatten())
        y_true = inverse_scale(scaler, n_columns, target_index, y_val)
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
    weights_dir = OUTPUT_DIR/'weights'
    params_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    df = (
        pd.read_csv(DATA_PATH, sep=SEPARATOR, encoding='utf-8-sig')
        .assign(data=lambda x: pd.to_datetime(x['data']))
        .set_index('data')
        .drop(columns=['estacao'])
    )

    dummy_columns = [column for column in df.columns if column.startswith('estacao_')]
    stations = [column.replace('estacao_', '') for column in dummy_columns]
    train_percentage = 1 - 1/FOLDS

    # Split por estação para garantir que cada uma contribua com seus
    # próprios 80%/20%.
    train_dataframes, test_dataframes = [], []
    for station in stations:
        station_df = df[df[f'estacao_{station}'] == True].copy()
        split = int(train_percentage*len(station_df))
        train_dataframes.append(station_df.iloc[:split])
        test_dataframes.append(station_df.iloc[split:])

    train_df = pd.concat(train_dataframes)
    test_df = pd.concat(test_dataframes)

    n_columns = train_df.shape[1]
    target_index = train_df.columns.get_loc(TARGET)
    n_features = n_columns

    scaler = StandardScaler().fit(train_df)
    train_s = pd.DataFrame(scaler.transform(train_df), index=train_df.index, columns=train_df.columns)
    test_s = pd.DataFrame(scaler.transform(test_df),  index=test_df.index,  columns=train_df.columns)

    X_train, y_train = format_data(train_s, TARGET, WINDOW_LENGTH, DELAY)

    print('\n Otimizando hiperparâmetros...')
    run_state = {'run': 0, 'best_loss': 1e10}

    best_raw = fmin(
        fn=partial(
            objective,
            train_df=train_s,
            n_features=n_features,
            n_columns=n_columns,
            target_index=target_index,
            scaler=scaler,
            run_state=run_state
        ),
        space=SPACE,
        algo=partial(tpe.suggest, gamma=0.2),
        max_evals=MAX_EVALS,
        rstate=np.random.default_rng(SEED),
        verbose=True
    )

    params = decode_params(space_eval(SPACE, best_raw))
    print(f'\n Melhores hiperparâmetros: {params}')

    print('\n Treinando modelo final...')
    model = build_lstm(params, n_features)
    model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        callbacks=CALLBACKS,
        verbose=True
    )

    model.save_weights(str(weights_dir/'lstm_weights.weights.h5'))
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

    params_serializable = {
        'lstm_layers': params['lstm']['layers'],
        'lstm_units': params['lstm']['units'],
        'dense_layers': params['dense']['layers'],
        'dense_units': params['dense']['units'],
        'lstm_activation': params['lstm_activation'],
        'dense_activation': params['dense_activation'],
        'learning_rate': params['learning_rate'],
        'dropout_rate': params['dropout_rate'],
        'metrics_by_station': all_metrics
    }

    with open(params_dir/'lstm_params.json', 'w', encoding='utf-8') as f:
        json.dump(params_serializable, f, indent=4, ensure_ascii=False)

    print('\n Treinamento concluído!')



if __name__ == '__main__':
    main()