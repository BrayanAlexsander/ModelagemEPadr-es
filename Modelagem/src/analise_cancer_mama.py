"""
Teste de execução do script analise_cancer_mama.py
Sistema de análise e classificação de padrões em citologia de mama.

Dataset: Breast Cancer Wisconsin (Diagnostic), distribuído com o scikit-learn
e originalmente publicado por Street, Wolberg e Mangasarian (UCI, 1995).

O que este script faz, na ordem do ciclo pedido na disciplina:
1. Carrega e descreve a base (EDA).
2. Separa treino e teste antes de ajustar qualquer transformador.
3. Padroniza os atributos e aplica PCA e LDA.
4. Treina regressão logística (supervisionado), K-Means (não supervisionado)
   e uma MLP (deep learning), com busca de hiperparâmetros nos dois últimos
   modelos que possuem rótulo.
5. Avalia com métricas próprias de cada paradigma e salva figuras e tabelas.

Uso, a partir da raiz do projeto:
    python src/analise_cancer_mama.py

Aviso: os números produzidos descrevem este conjunto histórico de 569 exames.
Eles não autorizam uso clínico nem substituem o patologista.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_predict, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
DIR_FIGURAS = RAIZ / "relatorio" / "figuras"
DIR_RESULTADOS = RAIZ / "resultados"
DIR_MODELOS = DIR_RESULTADOS / "modelos"

SEMENTE = 42
# No scikit-learn, 0 = maligno e 1 = benigno. A classe de interesse clínico é o maligno.
CLASSE_MALIGNO = 0
ROTULOS = {0: "maligno", 1: "benigno"}

TRADUCAO = {
    "mean radius": "raio médio",
    "mean texture": "textura média",
    "mean perimeter": "perímetro médio",
    "mean area": "área média",
    "mean smoothness": "suavidade média",
    "mean compactness": "compacidade média",
    "mean concavity": "concavidade média",
    "mean concave points": "pontos côncavos médios",
    "mean symmetry": "simetria média",
    "mean fractal dimension": "dimensão fractal média",
    "radius error": "erro do raio",
    "texture error": "erro da textura",
    "perimeter error": "erro do perímetro",
    "area error": "erro da área",
    "smoothness error": "erro da suavidade",
    "compactness error": "erro da compacidade",
    "concavity error": "erro da concavidade",
    "concave points error": "erro dos pontos côncavos",
    "symmetry error": "erro da simetria",
    "fractal dimension error": "erro da dimensão fractal",
    "worst radius": "pior raio",
    "worst texture": "pior textura",
    "worst perimeter": "pior perímetro",
    "worst area": "pior área",
    "worst smoothness": "pior suavidade",
    "worst compactness": "pior compacidade",
    "worst concavity": "pior concavidade",
    "worst concave points": "piores pontos côncavos",
    "worst symmetry": "pior simetria",
    "worst fractal dimension": "pior dimensão fractal",
}

COR_MALIGNO = "#b03a2e"
COR_BENIGNO = "#1f618d"


def configurar_estilo() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 160,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
        }
    )


def garantir_pastas() -> None:
    DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    DIR_MODELOS.mkdir(parents=True, exist_ok=True)


def salvar_figura(nome: str) -> None:
    caminho = DIR_FIGURAS / nome
    plt.tight_layout()
    plt.savefig(caminho, bbox_inches="tight")
    plt.close()
    print(f"  figura: {caminho.name}")


def carregar_dados() -> tuple[pd.DataFrame, pd.Series]:
    from sklearn.datasets import load_breast_cancer

    bunch = load_breast_cancer(as_frame=True)
    dados = bunch.frame.copy()
    X = dados.drop(columns=["target"])
    y = dados["target"].astype(int)
    return X, y


def analise_exploratoria(X: pd.DataFrame, y: pd.Series) -> dict:
    """Descreve a base inteira. Esta etapa não ajusta modelo."""
    contagem = y.value_counts().sort_index()
    maligno = int(contagem.get(CLASSE_MALIGNO, 0))
    benigno = int(contagem.get(1, 0))

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    barras = ax.bar(
        ["Maligno", "Benigno"],
        [maligno, benigno],
        color=[COR_MALIGNO, COR_BENIGNO],
    )
    for barra, valor in zip(barras, [maligno, benigno]):
        ax.text(
            barra.get_x() + barra.get_width() / 2,
            valor + 4,
            f"{valor}\n({valor / len(y):.1%})",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    ax.set_ylabel("Número de exames")
    ax.set_title("Distribuição dos diagnósticos")
    ax.set_ylim(0, max(maligno, benigno) * 1.25)
    salvar_figura("01_distribuicao_classes.png")

    # Correlação com a classe maligna (1 = maligno), para a leitura ficar clínica.
    y_maligno = (y == CLASSE_MALIGNO).astype(int)
    correlacoes = X.apply(lambda coluna: coluna.corr(y_maligno)).sort_values(
        key=np.abs, ascending=False
    )
    matriz = X.corr(numeric_only=True)
    rotulos = [TRADUCAO.get(nome, nome) for nome in matriz.columns]

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        matriz,
        ax=ax,
        cmap="RdBu_r",
        center=0,
        xticklabels=rotulos,
        yticklabels=rotulos,
        cbar_kws={"label": "Correlação de Pearson"},
    )
    ax.set_title("Correlação entre os 30 atributos nucleares")
    ax.tick_params(axis="both", labelsize=7)
    salvar_figura("02_correlacao.png")

    pares_altos = []
    colunas = list(matriz.columns)
    for i in range(len(colunas)):
        for j in range(i + 1, len(colunas)):
            valor = float(matriz.iloc[i, j])
            if abs(valor) >= 0.95:
                pares_altos.append(
                    {
                        "a": TRADUCAO.get(colunas[i], colunas[i]),
                        "b": TRADUCAO.get(colunas[j], colunas[j]),
                        "correlacao": round(valor, 3),
                    }
                )

    principais = list(correlacoes.head(6).index)
    fig, eixos = plt.subplots(2, 3, figsize=(12, 7))
    for eixo, atributo in zip(eixos.ravel(), principais):
        quadro = pd.DataFrame(
            {
                "valor": X[atributo],
                "diagnóstico": y.map(ROTULOS),
            }
        )
        sns.boxplot(
            data=quadro,
            x="diagnóstico",
            y="valor",
            hue="diagnóstico",
            palette={"maligno": COR_MALIGNO, "benigno": COR_BENIGNO},
            legend=False,
            ax=eixo,
        )
        eixo.set_title(TRADUCAO.get(atributo, atributo))
        eixo.set_xlabel("")
        eixo.set_ylabel("")
    fig.suptitle("Atributos mais associados ao diagnóstico maligno", y=1.02)
    salvar_figura("03_boxplots.png")

    resumo_atributos = X.describe().T
    resumo_atributos.to_csv(DIR_RESULTADOS / "estatisticas_atributos.csv", encoding="utf-8")

    return {
        "n_amostras": int(len(X)),
        "n_atributos": int(X.shape[1]),
        "valores_ausentes": int(X.isna().sum().sum()),
        "malignos": maligno,
        "benignos": benigno,
        "proporcao_maligno": round(maligno / len(y), 4),
        "correlacao_com_maligno": {
            TRADUCAO.get(nome, nome): round(float(valor), 3)
            for nome, valor in correlacoes.head(8).items()
        },
        "pares_correlacao_acima_095": pares_altos,
    }


def projetar_pca_lda(
    X_treino: pd.DataFrame, X_teste: pd.DataFrame, y_treino: pd.Series, y_teste: pd.Series
) -> dict:
    """PCA e LDA ajustados só no treino. As figuras mostram o conjunto de teste."""
    escala = StandardScaler().fit(X_treino)
    treino_z = escala.transform(X_treino)
    teste_z = escala.transform(X_teste)

    pca_completo = PCA(random_state=SEMENTE).fit(treino_z)
    variancia = pca_completo.explained_variance_ratio_
    acumulada = np.cumsum(variancia)
    n_95 = int(np.searchsorted(acumulada, 0.95) + 1)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.bar(np.arange(1, len(variancia) + 1), variancia, color="#5d6d7e", label="Individual")
    ax.plot(np.arange(1, len(acumulada) + 1), acumulada, color="#b03a2e", marker="o", label="Acumulada")
    ax.axhline(0.95, color="#1f618d", linestyle="--", linewidth=1, label="95%")
    ax.set_xlabel("Componente principal")
    ax.set_ylabel("Proporção da variância")
    ax.set_title("Variância explicada pelo PCA (ajuste no treino)")
    ax.legend()
    salvar_figura("04_pca_variancia.png")

    pca_2d = PCA(n_components=2, random_state=SEMENTE).fit(treino_z)
    projecao = pca_2d.transform(teste_z)
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    for classe, cor, nome in (
        (CLASSE_MALIGNO, COR_MALIGNO, "Maligno"),
        (1, COR_BENIGNO, "Benigno"),
    ):
        mascara = y_teste.to_numpy() == classe
        ax.scatter(
            projecao[mascara, 0],
            projecao[mascara, 1],
            c=cor,
            label=nome,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.4,
            s=46,
        )
    ax.set_xlabel(f"PC1 ({pca_2d.explained_variance_ratio_[0]:.1%} da variância)")
    ax.set_ylabel(f"PC2 ({pca_2d.explained_variance_ratio_[1]:.1%} da variância)")
    ax.set_title("Teste projetado nos dois primeiros componentes")
    ax.legend()
    salvar_figura("05_pca_2d.png")

    # Com duas classes, a LDA tem no máximo um eixo discriminante.
    lda = LinearDiscriminantAnalysis(n_components=1).fit(treino_z, y_treino)
    eixo = lda.transform(teste_z).ravel()
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for classe, cor, nome in (
        (CLASSE_MALIGNO, COR_MALIGNO, "Maligno"),
        (1, COR_BENIGNO, "Benigno"),
    ):
        mascara = y_teste.to_numpy() == classe
        ax.hist(eixo[mascara], bins=18, alpha=0.65, color=cor, label=nome)
    ax.set_xlabel("Componente discriminante (LDA)")
    ax.set_ylabel("Exames no teste")
    ax.set_title("Separação das classes no único eixo da LDA")
    ax.legend()
    salvar_figura("06_lda_1d.png")

    return {
        "pca_componentes_para_95": n_95,
        "pca_variancia_2_componentes": round(float(pca_2d.explained_variance_ratio_.sum()), 4),
        "pca_variancia_pc1": round(float(pca_2d.explained_variance_ratio_[0]), 4),
        "pca_variancia_pc2": round(float(pca_2d.explained_variance_ratio_[1]), 4),
        "lda_variancia_explicada": round(float(lda.explained_variance_ratio_[0]), 4),
        "variancia_acumulada": [round(float(v), 4) for v in acumulada[:15]],
    }


def _metricas_classificacao(y_verdadeiro, y_previsto, proba_maligno) -> dict:
    return {
        "acuracia": round(float(accuracy_score(y_verdadeiro, y_previsto)), 4),
        "precisao_maligno": round(
            float(precision_score(y_verdadeiro, y_previsto, pos_label=CLASSE_MALIGNO, zero_division=0)),
            4,
        ),
        "recall_maligno": round(
            float(recall_score(y_verdadeiro, y_previsto, pos_label=CLASSE_MALIGNO, zero_division=0)),
            4,
        ),
        "f1_maligno": round(
            float(f1_score(y_verdadeiro, y_previsto, pos_label=CLASSE_MALIGNO, zero_division=0)),
            4,
        ),
        "auc_maligno": round(float(roc_auc_score(y_verdadeiro == CLASSE_MALIGNO, proba_maligno)), 4),
        "matriz_confusao": confusion_matrix(
            y_verdadeiro, y_previsto, labels=[CLASSE_MALIGNO, 1]
        ).tolist(),
    }


def _plotar_matriz(matriz: np.ndarray, titulo: str, nome_arquivo: str) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(
        matriz,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Maligno", "Benigno"],
        yticklabels=["Maligno", "Benigno"],
        ax=ax,
    )
    ax.set_xlabel("Predição")
    ax.set_ylabel("Diagnóstico real")
    ax.set_title(titulo)
    salvar_figura(nome_arquivo)


def _escolher_limiar(y_verdadeiro, proba_maligno, recall_minimo: float = 0.95) -> dict:
    """Escolhe o limiar só com previsões fora da amostra do treino.

    Prioridade: recall de maligno de pelo menos 95%. Entre os limiares que
    atingem esse piso, fica o de maior precisão. Se nenhum atingir, fica o
    de maior F1 do maligno.
    """
    candidatos = []
    for limiar in np.round(np.linspace(0.05, 0.95, 91), 4):
        predito = np.where(proba_maligno >= limiar, CLASSE_MALIGNO, 1)
        recall = recall_score(y_verdadeiro, predito, pos_label=CLASSE_MALIGNO, zero_division=0)
        precisao = precision_score(y_verdadeiro, predito, pos_label=CLASSE_MALIGNO, zero_division=0)
        f1 = f1_score(y_verdadeiro, predito, pos_label=CLASSE_MALIGNO, zero_division=0)
        candidatos.append(
            {
                "limiar": float(limiar),
                "recall_maligno": float(recall),
                "precisao_maligno": float(precisao),
                "f1_maligno": float(f1),
            }
        )
    quadro = pd.DataFrame(candidatos)
    elegiveis = quadro[quadro["recall_maligno"] >= recall_minimo]
    if len(elegiveis):
        escolhido = elegiveis.sort_values(
            ["precisao_maligno", "f1_maligno", "limiar"], ascending=[False, False, True]
        ).iloc[0]
        regra = f"maior precisão entre limiares com recall maligno >= {recall_minimo:.0%} no treino (OOF)"
    else:
        escolhido = quadro.sort_values(["f1_maligno", "limiar"], ascending=[False, True]).iloc[0]
        regra = "maior F1 do maligno no treino (OOF); o piso de recall não foi atingido"
    return {
        "limiar": round(float(escolhido["limiar"]), 4),
        "regra": regra,
        "recall_oof": round(float(escolhido["recall_maligno"]), 4),
        "precisao_oof": round(float(escolhido["precisao_maligno"]), 4),
        "f1_oof": round(float(escolhido["f1_maligno"]), 4),
        "curva": quadro,
    }


def treinar_e_avaliar(X: pd.DataFrame, y: pd.Series) -> dict:
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=SEMENTE,
    )
    print(
        f"Divisão estratificada: treino={len(X_treino)} | teste={len(X_teste)} | "
        f"malignos no teste={(y_teste == CLASSE_MALIGNO).sum()}"
    )

    reducao = projetar_pca_lda(X_treino, X_teste, y_treino, y_teste)
    f1_maligno = make_scorer(f1_score, pos_label=CLASSE_MALIGNO)

    busca_lr = GridSearchCV(
        Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=SEMENTE,
                    ),
                ),
            ]
        ),
        param_grid={"clf__C": [0.01, 0.1, 1.0, 10.0, 100.0]},
        scoring=f1_maligno,
        cv=5,
        n_jobs=-1,
        refit=True,
    )
    busca_lr.fit(X_treino, y_treino)

    busca_lr_pca = GridSearchCV(
        Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=0.95, random_state=SEMENTE)),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=SEMENTE,
                    ),
                ),
            ]
        ),
        param_grid={"clf__C": [0.01, 0.1, 1.0, 10.0, 100.0]},
        scoring=f1_maligno,
        cv=5,
        n_jobs=-1,
        refit=True,
    )
    busca_lr_pca.fit(X_treino, y_treino)

    busca_mlp = GridSearchCV(
        Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        activation="relu",
                        solver="adam",
                        max_iter=500,
                        early_stopping=False,
                        random_state=SEMENTE,
                    ),
                ),
            ]
        ),
        param_grid={
            "clf__hidden_layer_sizes": [(32,), (64,), (64, 32)],
            "clf__alpha": [1e-4, 1e-3, 1e-2],
        },
        scoring=f1_maligno,
        cv=5,
        n_jobs=-1,
        refit=True,
    )
    print("Treinando a MLP (busca em grade). Isso leva cerca de um minuto...")
    busca_mlp.fit(X_treino, y_treino)

    modelos = {
        "regressao_logistica": busca_lr,
        "regressao_logistica_pca": busca_lr_pca,
        "mlp": busca_mlp,
    }
    metricas = {}
    curvas_roc = {}
    for nome, busca in modelos.items():
        proba = busca.predict_proba(X_teste)
        indice_maligno = list(busca.best_estimator_.named_steps["clf"].classes_).index(CLASSE_MALIGNO)
        proba_maligno = proba[:, indice_maligno]
        predito = busca.predict(X_teste)
        metricas[nome] = _metricas_classificacao(y_teste, predito, proba_maligno)
        metricas[nome]["melhores_parametros"] = {
            chave.replace("clf__", ""): valor for chave, valor in busca.best_params_.items()
        }
        metricas[nome]["f1_maligno_cv"] = round(float(busca.best_score_), 4)
        curvas_roc[nome] = (y_teste, proba_maligno)
        print(f"\n{nome}")
        print(classification_report(y_teste, predito, target_names=["maligno", "benigno"], digits=3))

    _plotar_matriz(
        np.array(metricas["regressao_logistica"]["matriz_confusao"]),
        "Regressão logística — teste, limiar 0,50",
        "07_matriz_logistica.png",
    )
    _plotar_matriz(
        np.array(metricas["mlp"]["matriz_confusao"]),
        "MLP — teste, limiar 0,50",
        "08_matriz_mlp.png",
    )

    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    estilos = {
        "regressao_logistica": ("Regressão logística", "#b03a2e"),
        "regressao_logistica_pca": ("Logística + PCA 95%", "#1f618d"),
        "mlp": ("MLP", "#117a65"),
    }
    for nome, (legenda, cor) in estilos.items():
        y_real, proba_maligno = curvas_roc[nome]
        fpr, tpr, _ = roc_curve(y_real == CLASSE_MALIGNO, proba_maligno)
        auc = metricas[nome]["auc_maligno"]
        ax.plot(fpr, tpr, color=cor, linewidth=2, label=f"{legenda} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#7f8c8d", linewidth=1)
    ax.set_xlabel("Taxa de falso maligno")
    ax.set_ylabel("Recall do maligno")
    ax.set_title("Curvas ROC no conjunto de teste")
    ax.legend(loc="lower right", fontsize=9)
    salvar_figura("09_roc.png")

    # Limiar clínico escolhido só com validação cruzada no treino.
    proba_oof = cross_val_predict(
        busca_lr.best_estimator_,
        X_treino,
        y_treino,
        cv=5,
        method="predict_proba",
        n_jobs=-1,
    )
    classes_lr = list(busca_lr.best_estimator_.named_steps["clf"].classes_)
    proba_oof_maligno = proba_oof[:, classes_lr.index(CLASSE_MALIGNO)]
    decisao = _escolher_limiar(y_treino, proba_oof_maligno)
    curva = decisao.pop("curva")

    proba_teste_lr = busca_lr.predict_proba(X_teste)[:, classes_lr.index(CLASSE_MALIGNO)]
    predito_limiar = np.where(proba_teste_lr >= decisao["limiar"], CLASSE_MALIGNO, 1)
    metricas_limiar = _metricas_classificacao(y_teste, predito_limiar, proba_teste_lr)
    _plotar_matriz(
        np.array(metricas_limiar["matriz_confusao"]),
        f"Regressão logística — teste, limiar {decisao['limiar']:.2f}",
        "10_matriz_logistica_limiar.png",
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(curva["limiar"], curva["recall_maligno"], color=COR_MALIGNO, label="Recall do maligno")
    ax.plot(curva["limiar"], curva["precisao_maligno"], color=COR_BENIGNO, label="Precisão do maligno")
    ax.axvline(0.5, color="#7f8c8d", linestyle="--", linewidth=1, label="Limiar 0,50")
    ax.axvline(decisao["limiar"], color="#117a65", linestyle=":", linewidth=2, label="Limiar escolhido no treino")
    ax.set_xlabel("Limiar da probabilidade de maligno")
    ax.set_ylabel("Métrica no treino (fora da amostra)")
    ax.set_title("Efeito do limiar na regressão logística")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.7, 1.01)
    ax.legend(fontsize=9)
    salvar_figura("11_limiar.png")

    # K-Means não vê o rótulo. A escala é ajustada só no treino.
    escala = StandardScaler().fit(X_treino)
    treino_z = escala.transform(X_treino)
    teste_z = escala.transform(X_teste)
    silhuetas = []
    for k in range(2, 9):
        agrupador = KMeans(n_clusters=k, n_init=20, random_state=SEMENTE)
        rotulos_k = agrupador.fit_predict(treino_z)
        silhuetas.append(
            {
                "k": k,
                "silhouette": round(float(silhouette_score(treino_z, rotulos_k)), 4),
                "inercia": round(float(agrupador.inertia_), 2),
            }
        )
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(
        [item["k"] for item in silhuetas],
        [item["silhouette"] for item in silhuetas],
        marker="o",
        color="#6c3483",
    )
    ax.set_xlabel("Número de grupos (k)")
    ax.set_ylabel("Silhouette no treino")
    ax.set_title("Escolha de k pelo coeficiente de silhueta")
    ax.set_xticks(range(2, 9))
    salvar_figura("12_silhouette.png")

    kmeans = KMeans(n_clusters=2, n_init=20, random_state=SEMENTE).fit(treino_z)
    grupos_treino = kmeans.labels_
    grupos_teste = kmeans.predict(teste_z)
    mapa = {}
    for grupo in np.unique(grupos_treino):
        rotulos_do_grupo = y_treino.to_numpy()[grupos_treino == grupo]
        valores, frequencias = np.unique(rotulos_do_grupo, return_counts=True)
        mapa[int(grupo)] = int(valores[np.argmax(frequencias)])
    predito_kmeans = np.array([mapa[int(grupo)] for grupo in grupos_teste])
    matriz_kmeans = confusion_matrix(y_teste, predito_kmeans, labels=[CLASSE_MALIGNO, 1])
    _plotar_matriz(
        matriz_kmeans,
        "K-Means (k=2) após alinhar grupos no treino",
        "13_matriz_kmeans.png",
    )

    pca_plot = PCA(n_components=2, random_state=SEMENTE).fit(treino_z)
    projecao = pca_plot.transform(teste_z)
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    for grupo, cor in ((0, "#6c3483"), (1, "#d68910")):
        mascara = grupos_teste == grupo
        ax.scatter(
            projecao[mascara, 0],
            projecao[mascara, 1],
            c=cor,
            label=f"Grupo {grupo}",
            alpha=0.85,
            edgecolors="white",
            linewidths=0.4,
            s=46,
        )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Grupos do K-Means no teste (projeção PCA)")
    ax.legend()
    salvar_figura("14_kmeans_pca.png")

    coeficientes = busca_lr.best_estimator_.named_steps["clf"].coef_.ravel()
    # coef_[classe 0] não existe: o coef_ da regressão binária é da classe positiva classes_[1].
    # Se classes_[1] é benigno (1), o sinal positivo empurra para benigno.
    # Convertendo para "efeito sobre ser maligno": inverte se a classe positiva do coef for benigno.
    classe_positiva = int(busca_lr.best_estimator_.named_steps["clf"].classes_[1])
    efeito_maligno = coeficientes if classe_positiva == CLASSE_MALIGNO else -coeficientes
    ordem = np.argsort(np.abs(efeito_maligno))[::-1]
    importancia = [
        {
            "atributo": TRADUCAO.get(X.columns[i], X.columns[i]),
            "coeficiente_para_maligno": round(float(efeito_maligno[i]), 3),
        }
        for i in ordem[:10]
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    top = importancia[:8][::-1]
    cores = [COR_MALIGNO if item["coeficiente_para_maligno"] > 0 else COR_BENIGNO for item in top]
    ax.barh(
        [item["atributo"] for item in top],
        [item["coeficiente_para_maligno"] for item in top],
        color=cores,
    )
    ax.axvline(0, color="#2c3e50", linewidth=0.8)
    ax.set_xlabel("Coeficiente padronizado (direção: maligno)")
    ax.set_title("Atributos de maior peso na regressão logística")
    salvar_figura("15_coeficientes.png")

    comparacao = pd.DataFrame(
        [
            {
                "modelo": "Regressão logística",
                "acuracia": metricas["regressao_logistica"]["acuracia"],
                "precisao_maligno": metricas["regressao_logistica"]["precisao_maligno"],
                "recall_maligno": metricas["regressao_logistica"]["recall_maligno"],
                "f1_maligno": metricas["regressao_logistica"]["f1_maligno"],
            },
            {
                "modelo": "Logística + PCA 95%",
                "acuracia": metricas["regressao_logistica_pca"]["acuracia"],
                "precisao_maligno": metricas["regressao_logistica_pca"]["precisao_maligno"],
                "recall_maligno": metricas["regressao_logistica_pca"]["recall_maligno"],
                "f1_maligno": metricas["regressao_logistica_pca"]["f1_maligno"],
            },
            {
                "modelo": "MLP",
                "acuracia": metricas["mlp"]["acuracia"],
                "precisao_maligno": metricas["mlp"]["precisao_maligno"],
                "recall_maligno": metricas["mlp"]["recall_maligno"],
                "f1_maligno": metricas["mlp"]["f1_maligno"],
            },
            {
                "modelo": "K-Means (k=2, alinhado)",
                "acuracia": round(float(accuracy_score(y_teste, predito_kmeans)), 4),
                "precisao_maligno": round(
                    float(precision_score(y_teste, predito_kmeans, pos_label=CLASSE_MALIGNO, zero_division=0)),
                    4,
                ),
                "recall_maligno": round(
                    float(recall_score(y_teste, predito_kmeans, pos_label=CLASSE_MALIGNO, zero_division=0)),
                    4,
                ),
                "f1_maligno": round(
                    float(f1_score(y_teste, predito_kmeans, pos_label=CLASSE_MALIGNO, zero_division=0)),
                    4,
                ),
            },
        ]
    )
    comparacao.to_csv(DIR_RESULTADOS / "comparacao_modelos.csv", index=False, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    comparacao.set_index("modelo")[["recall_maligno", "precisao_maligno", "f1_maligno"]].plot(
        kind="bar",
        ax=ax,
        color=["#b03a2e", "#1f618d", "#117a65"],
        rot=0,
    )
    ax.set_xticklabels(["Regressão\nlogística", "Logística\n+ PCA 95%", "MLP", "K-Means\n(k=2)"])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Valor no teste")
    ax.set_xlabel("")
    ax.set_title("Comparação na classe maligna")
    ax.legend(["Recall", "Precisão", "F1"], fontsize=9, loc="upper right")
    salvar_figura("16_comparacao.png")

    # Perfil dos erros da regressão logística no limiar padrão.
    predito_lr = busca_lr.predict(X_teste)
    quadro_teste = X_teste.copy()
    quadro_teste["real"] = y_teste.to_numpy()
    quadro_teste["previsto"] = predito_lr
    falso_negativo = quadro_teste[
        (quadro_teste["real"] == CLASSE_MALIGNO) & (quadro_teste["previsto"] != CLASSE_MALIGNO)
    ]
    atributos_foco = [
        "worst concave points",
        "worst radius",
        "mean concave points",
        "worst perimeter",
    ]
    perfil = {
        "falso_negativo": _media_grupo(falso_negativo, atributos_foco),
        "maligno_correto": _media_grupo(
            quadro_teste[
                (quadro_teste["real"] == CLASSE_MALIGNO) & (quadro_teste["previsto"] == CLASSE_MALIGNO)
            ],
            atributos_foco,
        ),
        "benigno_correto": _media_grupo(
            quadro_teste[(quadro_teste["real"] == 1) & (quadro_teste["previsto"] == 1)],
            atributos_foco,
        ),
        "n_falsos_negativos": int(len(falso_negativo)),
        "n_falsos_positivos": int(
            (
                (quadro_teste["real"] == 1) & (quadro_teste["previsto"] == CLASSE_MALIGNO)
            ).sum()
        ),
    }

    joblib.dump(busca_lr.best_estimator_, DIR_MODELOS / "regressao_logistica.joblib")
    joblib.dump(busca_mlp.best_estimator_, DIR_MODELOS / "mlp.joblib")
    joblib.dump(kmeans, DIR_MODELOS / "kmeans.joblib")
    joblib.dump(escala, DIR_MODELOS / "scaler_kmeans.joblib")

    k_silhouette = max(silhuetas, key=lambda item: item["silhouette"])
    return {
        "divisao": {
            "treino": int(len(X_treino)),
            "teste": int(len(X_teste)),
            "malignos_treino": int((y_treino == CLASSE_MALIGNO).sum()),
            "benignos_treino": int((y_treino == 1).sum()),
            "malignos_teste": int((y_teste == CLASSE_MALIGNO).sum()),
            "benignos_teste": int((y_teste == 1).sum()),
            "proporcao_teste": 0.2,
            "estratificado": True,
            "semente": SEMENTE,
        },
        "reducao": reducao,
        "modelos": metricas,
        "limiar_logistica": {
            **decisao,
            "teste": metricas_limiar,
        },
        "kmeans": {
            "k_operacional": 2,
            "silhouette_treino_k2": next(item["silhouette"] for item in silhuetas if item["k"] == 2),
            "k_maior_silhouette": k_silhouette,
            "silhouette_por_k": silhuetas,
            "ari_teste": round(float(adjusted_rand_score(y_teste, grupos_teste)), 4),
            "nmi_teste": round(float(normalized_mutual_info_score(y_teste, grupos_teste)), 4),
            "mapa_grupo_para_classe_aprendido_no_treino": {str(k): ROTULOS[v] for k, v in mapa.items()},
            "concordancia_teste_apos_alinhamento": comparacao.iloc[3].to_dict(),
        },
        "coeficientes_logistica": importancia,
        "erros_logistica_limiar_050": perfil,
    }


def _media_grupo(quadro: pd.DataFrame, atributos: list[str]) -> dict:
    if quadro.empty:
        return {"n": 0}
    return {
        "n": int(len(quadro)),
        **{TRADUCAO.get(atributo, atributo): round(float(quadro[atributo].mean()), 3) for atributo in atributos},
    }


def main() -> None:
    configurar_estilo()
    garantir_pastas()
    print("Carregando Breast Cancer Wisconsin (Diagnostic)...")
    X, y = carregar_dados()
    exploracao = analise_exploratoria(X, y)
    modelagem = treinar_e_avaliar(X, y)

    relatorio = {
        "dataset": "Breast Cancer Wisconsin (Diagnostic)",
        "origem": "UCI / scikit-learn load_breast_cancer",
        "exploracao": exploracao,
        "modelagem": modelagem,
    }
    destino = DIR_RESULTADOS / "metricas.json"
    destino.write_text(json.dumps(relatorio, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nMétricas salvas em {destino}")


if __name__ == "__main__":
    main()
