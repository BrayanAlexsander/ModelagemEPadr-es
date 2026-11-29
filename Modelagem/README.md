# Classificação de padrões em citologia de mama

Projeto final da disciplina **Modelagem de Análise e Aquisição de Padrões em IA** (Sistemas de Informação, UniSales). O sistema compara três paradigmas na base Breast Cancer Wisconsin (Diagnostic): regressão logística, K-Means e uma MLP.

Os atributos vêm de imagens de punção aspirativa, mas o modelo **não** vê a imagem e **não** serve para diagnóstico. O relatório em `relatorio/main.tex` registra esse limite.

## Resultados principais (teste, 114 exames, semente 42)

| Modelo | Acurácia | Recall do maligno | F1 do maligno |
| --- | ---: | ---: | ---: |
| Regressão logística (C = 0,1) | 0,965 | 0,976 | 0,954 |
| Logística + PCA 95% | 0,956 | 0,976 | 0,943 |
| MLP (64 neurônios) | 0,956 | 0,976 | 0,943 |
| K-Means (k = 2, alinhado no treino) | 0,930 | 0,881 | 0,902 |

A regressão logística, no limiar 0,50, erra 1 maligno e 3 benignos. O caso maligno perdido tem morfologia intermediária entre as duas classes.

## Como reproduzir o Projeto

Na raiz do projeto, com Python 3.12:

```powershell
python -m pip install -r requirements.txt
python src/analise_cancer_mama.py
```

O script gera de novo as figuras em `relatorio/figuras/` e as métricas em `resultados/metricas.json`. A execução da busca da MLP leva cerca de um minuto.

## Relatório

O arquivo para o Overleaf é `relatorio/main.tex`, com as figuras na pasta `relatorio/figuras/`. O autor já está identificado como Brayan Alexsander Caldeira de Oliveira. Suba a pasta `relatorio` inteira (tex + figuras). O compilador é pdfLaTeX.

Se o plano de ensino exigir um livro da bibliografia básica que não esteja nas referências, inclua a entrada correspondente no final de `main.tex`.

## O que dizer na apresentação

Um roteiro de 8 a 10 minutos, na ordem em que o código roda:

1. **Problema.** Classificar 30 medidas do núcleo celular em maligno ou benigno. A base tem 569 punções, 212 malignas, nenhuma célula vazia, e vem de Wisconsin (anos 1990). Não é mamografia de rastreamento.
2. **Exploração.** Maligno é minoria (37%). Tamanho e irregularidade do contorno sobem com a classe maligna. Raio, perímetro e área são quase a mesma informação (correlação acima de 0,95).
3. **Cuidado com vazamento.** A divisão 80/20 é estratificada, semente 42. Padronização, PCA, LDA e modelos são ajustados só no treino.
4. **PCA e LDA.** Duas componentes guardam 63% da variância; 10 componentes guardam 95%. A LDA, com duas classes, tem um eixo só e foi usada para visualizar, não para treinar a rede.
5. **Três modelos.** Logística com peso de classe e busca de `C` pelo F1 do maligno. MLP com grade de arquitetura; a vencedora tem uma camada de 64, e a rede de duas camadas perdeu na validação. K-Means não vê o rótulo; k = 2 também é o melhor pela silhueta (0,35, separação só moderada).
6. **Resultado.** Logística na frente, com um falso negativo de núcleo “no meio” das duas médias. MLP quase empata e é menos explicável. K-Means acha os grupos, mas deixa passar 5 malignos. PCA de 95% quase não muda a logística.
7. **Ética.** Acurácia alta nesta base é resultado conhecido, não produto de saúde. Sem idade e sem raça não dá para auditar viés. Uso diagnóstico real cairia na RDC 657/2022. O sistema não fecha laudo.

Os coeficientes que valem citar: pior textura, piores pontos côncavos e pior raio, todos empurrando para maligno.

## Estrutura

```
src/analise_cancer_mama.py   ciclo completo, comentado
relatorio/main.tex           relatório acadêmico
relatorio/figuras/           gráficos citados no texto
resultados/metricas.json     números usados no relatório
requirements.txt
```
