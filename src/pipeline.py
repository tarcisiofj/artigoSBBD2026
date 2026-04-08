import pandas as pd
import numpy as np
from sklearn.datasets import load_iris


# ==========================================
# 1. CARREGAMENTO DOS DADOS
# ==========================================
def carregar_base_iris():
    """
    Carrega a base de dados Iris.
    Retorna um DataFrame completo com as features e a coluna 'cluster'.
    """
    iris = load_iris()
    # Criamos o DataFrame com as colunas (features)
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    # Adicionamos a classe original, que o artigo trata como o "cluster" já formado
    df["cluster"] = iris.target
    return df


# ==========================================
# 2. MÉTODOS DE DISCRETIZAÇÃO
# ==========================================
def discretizar_ewd(df, colunas, R):
    """
    Equal Width Discretization (EWD) - Larguras Iguais.
    Divide o intervalo de valores entre o mínimo e o máximo em 'R' faixas de tamanhos iguais.
    """
    df_disc = df.copy()
    intervalos = {}  # Para guardarmos os valores reais de cada faixa depois

    for col in colunas:
        # pd.cut divide os dados em larguras iguais
        # retbins=True nos devolve os pontos de corte reais (para montar o rótulo final)
        df_disc[col], bins = pd.cut(df[col], bins=R, labels=False, retbins=True)
        intervalos[col] = bins

    return df_disc, intervalos


def discretizar_efd(df, colunas, R):
    """
    Equal Frequency Discretization (EFD) - Frequências Iguais.
    Divide os dados de forma que cada faixa tenha aproximadamente a mesma quantidade de elementos.
    """
    df_disc = df.copy()
    intervalos = {}

    for col in colunas:
        # pd.qcut divide os dados em quantis (frequências iguais)
        # duplicates='drop' evita erros caso muitos valores numéricos sejam idênticos
        df_disc[col], bins = pd.qcut(
            df[col], q=R, labels=False, retbins=True, duplicates="drop"
        )
        intervalos[col] = bins

    return df_disc, intervalos


# --- Testando a nossa primeira etapa ---
if __name__ == "__main__":
    # Carrega os dados
    df_iris = carregar_base_iris()
    colunas_atributos = df_iris.columns[
        :-1
    ]  # Pega todas as colunas, exceto o 'cluster'

    # O artigo testa com diferentes números de faixas (R). Ex: R=3.
    R = 3

    # Aplicando EWD
    df_discretizado, limites_faixas = discretizar_ewd(df_iris, colunas_atributos, R)

    print("Base Discretizada (EWD):")
    print(df_discretizado.head())
    print("\nLimites da primeira coluna (sepal length (cm)):")
    print(limites_faixas["sepal length (cm)"])
