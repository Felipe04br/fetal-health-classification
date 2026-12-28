# 🩺 Classificação de Saúde Fetal

![Python](https://img.shields.io/badge/python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-2E7D32?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-8E24AA?style=for-the-badge)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

Comparação de modelos de machine learning para classificar a saúde fetal a partir de dados de cardiotocografia (CTG), com e sem balanceamento das classes.

> Projeto de estudo. Os modelos não foram validados clinicamente e não devem ser usados para apoiar decisões sobre pacientes.

## 🗂️ Dados

[Fetal Health Classification](https://www.kaggle.com/datasets/andrewmvd/fetal-health-classification) (Kaggle): 2.126 exames, 21 variáveis numéricas e o alvo `fetal_health`. Há 13 linhas duplicadas, removidas antes da divisão entre treino e teste (restam 2.113).

| Classe original | Proporção (antes de remover duplicatas) |
|---|---|
| 1 - Normal | 77,8% |
| 2 - Suspeito | 13,9% |
| 3 - Patológico | 8,3% |

## 🧠 Abordagem

São dois problemas:

1. **Multiclasse:** Normal, Suspeito e Patológico.
2. **Binário:** Normal contra Analisar (Suspeito + Patológico).

Em ambos:

- divisão estratificada 80/20 (`random_state=42`) e padronização com `StandardScaler` ajustado só no treino;
- cinco modelos com abordagens diferentes, mais um `StackingClassifier` com os cinco (meta-modelo: regressão logística):
  - Random Forest (árvores, *bagging*)
  - LightGBM (árvores, *boosting*)
  - MLP (rede neural)
  - SVM com kernel RBF (margem máxima)
  - KNN com 5 vizinhos (distância)
- `random_state=42` na divisão, no RUS e nos modelos que aceitam esse parâmetro (o KNN não tem sorteio);
- cada modelo é treinado com os dados originais e com `RandomUnderSampler` (RUS), aplicado só no treino.

## 🔍 Análise exploratória

- Não há valores nulos.
- Variáveis mais correlacionadas com a classe: desacelerações prolongadas (0,48), variabilidade de curto prazo anormal (0,47), percentual do tempo com variabilidade de longo prazo anormal (0,43) e acelerações (-0,36).
- Média, mediana e moda do histograma são muito relacionadas entre si (0,89 a 0,95).
- Suspeito e Patológico têm mais variabilidade de curto prazo anormal e quase nenhuma aceleração.

## 📊 Resultados no conjunto de teste

F1 é a média macro. O recall é o da classe que mais importa não deixar passar.

### 🚦 Multiclasse (423 exames, 35 patológicos)

| Modelo | F1 original | Recall Patológico | F1 com RUS | Recall Patológico com RUS |
|---|---|---|---|---|
| LightGBM | 0,940 | 1,000 | 0,859 | 0,943 |
| Stacking | 0,914 | 0,943 | 0,873 | 0,943 |
| Random Forest | 0,910 | 0,914 | 0,858 | 0,971 |
| MLP | 0,850 | 0,829 | 0,803 | 0,857 |
| SVM | 0,808 | 0,800 | 0,764 | 0,829 |
| KNN | 0,772 | 0,657 | 0,773 | 0,800 |

### ⚖️ Binário (423 exames, 93 para analisar)

| Modelo | F1 original | Recall Analisar | F1 com RUS | Recall Analisar com RUS |
|---|---|---|---|---|
| Stacking | 0,965 | 0,914 | 0,925 | 0,968 |
| LightGBM | 0,965 | 0,914 | 0,938 | 0,968 |
| Random Forest | 0,954 | 0,903 | 0,913 | 0,946 |
| MLP | 0,921 | 0,828 | 0,889 | 0,903 |
| SVM | 0,896 | 0,785 | 0,856 | 0,968 |
| KNN | 0,891 | 0,774 | 0,853 | 0,903 |

## 🔁 Validação cruzada

Seções 5.1 (multiclasse) e 7.4.1 (binária) do notebook. São 5 partes estratificadas, **só com o conjunto de treino**, com padronização e RUS dentro de um `Pipeline`. O modelo deve ser escolhido por aqui, e o teste serve para a avaliação final.

### 📋 Sem RUS (média ± desvio padrão)

| Modelo | F1 multiclasse | Recall Patológico | F1 binário | Recall Analisar |
|---|---|---|---|---|
| Stacking | 0,894 ± 0,015 | 0,871 ± 0,036 | 0,911 ± 0,020 | 0,832 ± 0,045 |
| LightGBM | 0,890 ± 0,022 | 0,879 ± 0,036 | 0,922 ± 0,010 | 0,837 ± 0,033 |
| Random Forest | 0,881 ± 0,016 | 0,886 ± 0,042 | 0,914 ± 0,013 | 0,816 ± 0,040 |
| MLP | 0,859 ± 0,020 | 0,843 ± 0,080 | 0,889 ± 0,018 | 0,808 ± 0,052 |
| SVM | 0,817 ± 0,020 | 0,750 ± 0,060 | 0,882 ± 0,019 | 0,770 ± 0,043 |
| KNN | 0,789 ± 0,016 | 0,721 ± 0,061 | 0,860 ± 0,013 | 0,722 ± 0,026 |

Com RUS, o recall das classes de risco sobe em todos os modelos e o F1 cai. No LightGBM, o recall vai a 0,957 (Patológico) e 0,923 (Analisar).

## ✅ Conclusões

- **Multiclasse:** Stacking e LightGBM estão empatados na validação cruzada. No teste, ficaram com F1 de 0,914 e 0,940.
- **Binária:** o LightGBM teve a maior média na validação cruzada (F1 0,922) e 0,965 no teste, com Random Forest e Stacking próximos.
- Os modelos de árvore se saíram melhor nestes dados. MLP, SVM e KNN ficaram abaixo, com os parâmetros usados (sem ajuste).
- O stacking não trouxe ganho claro sobre o LightGBM sozinho, e custa mais para treinar.
- Sem RUS, Suspeito é a classe mais difícil no teste (recall de 0,52 a 0,76).
- O RUS aumenta o recall das classes de risco, ao preço de mais falsos alertas.
- A divisão de teste é favorável: na validação cruzada, o recall das classes de risco dos melhores modelos fica abaixo do observado no teste.

## 💡 Explicabilidade

Seção 8 do notebook. Os modelos são analisados com o treino original (sem RUS).

- **SHAP** no LightGBM: visão geral e um exame na classificação binária, e a classe Patológico na multiclasse.
- **Importância por permutação** nos cinco modelos individuais: queda no recall de Analisar.

### 🧩 O que os modelos usam

- A **variabilidade de curto prazo anormal** é a variável de maior peso na permutação em quatro dos cinco modelos (no KNN fica em segundo, por pouco).
- No LightGBM, **poucas acelerações** e **alta variabilidade de curto prazo anormal** empurram a decisão para Analisar.
- Para a classe Patológico, o SHAP destaca a variabilidade de curto prazo anormal, a mediana e a média do histograma e o percentual do tempo com variabilidade de longo prazo anormal.
- A ordem das demais variáveis muda bastante de um modelo para outro.

## ⚠️ Limitações

**Das explicações:**
- descrevem o comportamento do modelo, não a causa clínica;
- variáveis correlacionadas (como média, moda e mediana do histograma) podem dividir a importância entre si e parecer menos relevantes do que são;
- os valores SHAP do LightGBM estão em log-odds, não em probabilidade;
- usam uma única divisão de teste, pequena para as classes de risco (93 exames para Analisar, 35 patológicos), e a ordem das variáveis pode mudar com outra divisão;
- não cobrem os modelos treinados com RUS nem o stacking;
- não devem ser usadas para escolher variáveis e reavaliar no mesmo teste.

**Dos gráficos e tabelas:**
- o mapa de calor de correlação (Pearson) mede só relações lineares, não indica causa e trata as classes 1, 2 e 3 como números igualmente espaçados;
- os boxplots mostram apenas as 6 variáveis mais correlacionadas com a classe;
- a análise exploratória usa os 2.126 exames, antes de remover duplicatas e separar o teste;
- os gráficos de comparação têm o eixo a partir de 0,80, o que amplia as diferenças, e não mostram a variação entre divisões;
- o mapa de calor da permutação mostra só a média de 10 embaralhamentos, das 8 variáveis de maior peso, na classificação binária;
- a multiclasse tem explicabilidade parcial: apenas o SHAP da classe Patológico.

**Do estudo:**
- há poucos exames das classes de risco no teste, e o RUS descarta dados de treino;
- a validação cruzada usa uma única repetição de 5 partes;
- um único conjunto de dados, sem validação externa ou clínica;
- parâmetros dos modelos sem ajuste.

## 🚀 Como executar

O notebook foi escrito para o Google Colab:

1. Abra `Comparacao_Modelos_Fetal_Health.ipynb` no Colab.
2. Execute todas as células e autorize o acesso ao Google Drive.
3. Na primeira execução, o dataset é baixado com `kagglehub` e salvo em `MyDrive/Dataset`.
---
Para rodar fora do Colab, instale as dependências, remova o `from google.colab import drive` e troque a célula de carregamento pela leitura local do `fetal_health.csv`.

```bash
pip install kagglehub pandas numpy matplotlib seaborn scikit-learn imbalanced-learn lightgbm shap
```

As versões das bibliotecas não estão fixadas, então os números podem variar um pouco entre execuções em ambientes diferentes.

## 🛣️ Próximos passos

- Repetir a validação cruzada várias vezes para medir melhor a variação.
- Ajustar os parâmetros do SVM (`C`, `gamma`) e do KNN (número de vizinhos).
- Ajustar o limiar de decisão para priorizar o recall das classes de risco.
- Testar `class_weight` como alternativa ao RUS, que descarta dados de treino.
- Repetir a análise de importância em várias divisões dos dados.
