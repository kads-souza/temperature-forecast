import re
import zipfile
import pandas as pd
from typing import List, Dict
from pathlib import Path
from io import StringIO

ZIP_DIR = Path('datasets/zips')
OUTPUT_DIR = Path('datasets/raw')

# Os códigos e nomes das estações de interesse
STATIONS = {
    'A771': 'sao_paulo_interlagos',
    'A701': 'sao_paulo_mirante',
    'A652': 'rio_forte_copacabana',
    'A636': 'rio_jacarepagua',
    'A621': 'rio_vila_militar',
    'A602': 'rio_marambaia',
    'A001': 'brasilia',
    'A305': 'fortaleza',
    'A401': 'salvador_zoobotanico',
    'A456': 'salvador_radio_farol'
}

YEARS = range(2000, 2025 + 1)

SEPARATOR = ';'
MAX_HEADER_LINES = 15

COLUMN_NAMES = [
    'data',
    'hora',
    'precipitacao',
    'patm',
    'patm_max',
    'patm_min',
    'radiacao',
    'tbs',
    'torv',
    'tbs_max',
    'tbs_min',
    'torv_max',
    'torv_min',
    'ur_max',
    'ur_min',
    'ur',
    'vnt_dir',
    'vnt_raj',
    'vnt_vel'
]



def find_header_row(
    lines: List[str]
) -> int:
    '''
    Detecta a linha onde os dados tabulares começam.
    
    A linha de cabeçalho deve conter as palavras 'Data' e
    'Hora'.

    Args:
        lines:
            Lista de strings com as linhas do arquivo .csv.

    Retorna:
        O índice da linha de cabeçalho das colunas.
    '''

    for i, line in enumerate(lines[:MAX_HEADER_LINES]):
        upper = line.upper()
        if "DATA" in upper and "HORA" in upper:
            return i
        
    # Fallback: opta pela nona linha, que é o padrão observado
    # na maior parte dos arquivos .csv advindos do INMET
    return 8



def read_inmet_csv(
    raw_bytes: bytes, 
    sep: str = ";"
) -> pd.DataFrame:
    '''
    Lê o conteúdo bruto de um .csv, deixando de lado o cabeçalho.

    Algumas observações omitem o zero à esquerda em caso de decimais
    menores que 1. Isso acabou por corromper algumas observações. Logo,
    é necessário inserir o zero ausente antes do separador decimal em
    cada campo.

    Args:
        raw_bytes:
            Conteúdo bruto do arquivo .csv em bytes.

        sep:
            Separador de colunas utilizado no arquivo. O padrão do INMET
            é ponto e vírgula.

    Retorna:
        DataFrame com os dados do arquivo, sem as linhas de metadados e
        sem colunas totalmente vazias.
    '''

    try:
        text = raw_bytes.decode('latin-1')
    except UnicodeDecodeError:
        text = raw_bytes.decode('utf-8', errors='replace')

    lines = text.splitlines()
    header_row = find_header_row(lines)

    data_lines = lines[header_row:]

    # re.sub(pattern, substituto, string)
    # É utilizado para substituir todas as ocorrências de pattern na
    # string por um substituto. É composto por:
    #
    # pattern: r'(?<=[;\n]),(\d)'
    #
    #   lookbehind: '(?<=[...])'
    #       Significa o que vier antes deve ser igual a [...],
    #       sendo que o conjunto de caracteres de interesse deve estar dentro 
    #       dos colchetes.
    #
    #   separador decimal: ','
    #       É o separador decimal que não possui um zero que o preceda.
    #
    #   grupo capturado: '(\d)'
    #       Captura qualquer dígito. Pode ser trocado por /d+ ou
    #       /d{n, m} para capturar um ou mais dígitos ou dígitos entre n e m, 
    #       respectivamente.
    #
    # substituto: r'0,\1'
    #
    #   a string a ser inserida: '0,'
    #       Insere o zero e a vírgula nos casos que satisfazem os critérios
    #
    #  o grupo a ser inserido: '\1'
    #       Insere o conteúdo capturado pelo '(\d)', ou seja, os dígitos
    #       originais.
    #
    # re.escape()
    # É utilizado para transformar todos os caracteres de uma string em literais,
    # evitando bugs a partir de caracteres que possuem uma funcionalidade específica
    # em regular expression (regex). 

    data_lines = [
        re.sub(rf'(?<=[{re.escape(sep)}\n]),(\d)', r'0,\1', line)
        for line in data_lines
    ]
    
    data_text = '\n'.join(data_lines)

    df = pd.read_csv(
        StringIO(data_text),
        sep=sep,
        encoding='utf-8',
        decimal=',',
        low_memory=False,
    )

    df = df.dropna(axis=1, how='all')

    n = min(len(df.columns), len(COLUMN_NAMES))
    df.columns = COLUMN_NAMES[:n] + list(df.columns[n:])
    df['data'] = pd.to_datetime(df['data'], errors='coerce').dt.strftime('%Y-%m-%d')
    return df



def extract_station_from_zip(
    zip_path: Path, 
    code: str
) -> pd.DataFrame|None:
    '''
    Abre um ZIP anual e retorna o DataFrame da estação cujo código
    aparece no nome do arquivo .csv.

    Se houver múltiplos arquivos para o mesmo código, todos são lidos,
    concatenados e as duplicadas são removidas com base nas chaves de  
    DATA e HORA, evitando a perda de informações.

    Args:
        zip_path:
            Caminho para o arquivo ZIP anual.

        code:
            Código da estação meteorológica automática.

    Retorna:
        DataFrame consolidado com os dados da estação, ou None se nenhum
        arquivo correspondente ao código for encontrado.
    '''

    with zipfile.ZipFile(zip_path, 'r') as zf:
        matches = [name for name in zf.namelist() if code in name and name.upper().endswith('.CSV')]

        if not matches:
            return None

        dataframes = []
        for match in matches:
            raw_bytes = zf.read(match)
            df = read_inmet_csv(raw_bytes, sep=SEPARATOR)
            df['_source_file'] = match
            dataframes.append(df)

        if len(matches) > 1:
            print(f'{code}: {len(matches)} arquivos encontrados em {zip_path.name}. Consolidando e removendo duplicatas.')

        combined = pd.concat(dataframes, ignore_index=True)

        # As colunas de data e hora são as duas primeiras do dataframe
        date_column = combined.columns[0]
        hour_column = combined.columns[1]

        before = len(combined)

        # São removidas as observações que possuem a mesma combinação de data e hora. Dessa forma,
        # caso existam dois arquivos para a mesma estação, o resultado é a união de ambos (A U B)
        combined = combined.drop_duplicates(subset=[date_column, hour_column], keep='first')
        removed = before - len(combined)

        if removed > 0:
            print(f'{removed} linhas duplicadas removidas.')

        return combined



def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    station_dataframes: Dict[str, List[pd.DataFrame]] = {code: [] for code in STATIONS}
    station_found: Dict[str, int] = {code: 0 for code in STATIONS}

    zip_files = sorted(ZIP_DIR.glob('*.zip'))

    if not zip_files:
        print(f"Nenhum arquivo .zip encontrado em '{ZIP_DIR}'.")
        return

    print(f'{len(zip_files)} arquivo(s) ZIP encontrado(s). \n')

    for zip_path in zip_files:

        # Retorna o nome do arquivo sem a sua extensão.
        # Como os arquivos são YYYY.zip, retorna YYYY
        year = zip_path.stem

        print(f'Processando {zip_path.name}...')

        for code, name in STATIONS.items():
            df = extract_station_from_zip(zip_path, code)

            if df is not None and not df.empty:
                df['_year'] = year
                station_dataframes[code].append(df)
                station_found[code] += 1

                print(f' {code} ({name}): {len(df)} linhas')
            else:
                print(f' {code} ({name}): não encontrada')

    print('\n Salvando arquivos consolidados...\n')

    for code, name in STATIONS.items():
        dataframes = station_dataframes[code]

        if not dataframes:
            print(f' {code} ({name}): nenhum dado encontrado em nenhum ano.')
            continue

        consolidated = pd.concat(dataframes, ignore_index=True)
        consolidated = consolidated.drop(columns=['_source_file', '_year'], errors='ignore')

        output_path = OUTPUT_DIR/f'{code}_{name}.csv'
        consolidated.to_csv(output_path, index=False, sep=';', encoding='utf-8-sig')

        print(f' {code} ({name}): {len(consolidated):,} linhas totais ({station_found[code]} anos).')

    print('\n Extração concluída!')



if __name__ == '__main__':
    main()