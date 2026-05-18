# Bike Sharing Demand — Análise e Modelo de Regressão

Projeto end-to-end de regressão para prever a demanda horária de aluguel de bicicletas, baseado no dataset da competição Kaggle [Bike Sharing Demand](https://www.kaggle.com/c/bike-sharing-demand). Pipeline completo com EDA narrada, identificação de data leakage, transformação log do target e modelagem com Random Forest.

## Problema

Prever a quantidade de aluguéis de bicicletas por hora (`count`) com base em features de clima, calendário e horário. A métrica oficial da competição é **RMSLE** (Root Mean Squared Logarithmic Error), que avalia em log-space e penaliza subprevisões.

## Decisões técnicas principais

- **Log transform do target**: `count` tem distribuição enviesada à direita. Como o RMSLE já opera em log-space, o modelo é treinado em `log1p(count)` e as previsões são convertidas de volta com `expm1` na avaliação.
- **Drop de `casual` e `registered`**: `casual + registered = count` — usar essas colunas como features seria data leakage direto. Ambas foram excluídas.
- **Tratamento do `weather=4`**: essa categoria (chuva forte/tempestade) tem apenas 1 registro no dataset de treino, impossibilitando qualquer conclusão estatística. Foi ignorada nas análises e conclusões.

## Resultados

| Métrica | Baseline (média) | Random Forest |
|---------|-----------------|---------------|
| MAE     | 143.06          | **45.90**     |
| RMSE    | 204.40          | **70.67**     |
| R²      | -0.27           | **0.8487**    |

O modelo reduziu o erro em **~68% em relação ao baseline**, com R² de 0.85 usando apenas features de clima e hora do dia — sem feature engineering adicional.

## Como reproduzir

1. Clone este repositório:
   ```bash
   git clone https://github.com/matheusnevesds/bike-sharing-regression.git
   cd bike-sharing-regression
   ```

2. Baixe o arquivo `train.csv` em: https://www.kaggle.com/c/bike-sharing-demand/data  
   Coloque o arquivo na raiz do repositório (mesmo nível do `notebook.ipynb`).

3. Instale as dependências:
   ```bash
   pip install pandas numpy matplotlib scikit-learn jupyter
   ```

4. Abra e execute o notebook:
   ```bash
   jupyter notebook notebook.ipynb
   ```

## Stack

- **Python** — linguagem principal
- **pandas** — manipulação e análise dos dados
- **NumPy** — operações numéricas e transformações log
- **Matplotlib** — visualizações na EDA
- **scikit-learn** — modelagem (Random Forest, métricas, train/test split)

## Próximos passos

- Adicionar features de tempo: `month`, `dayofweek`, `year`
- Tuning de hiperparâmetros (GridSearchCV / RandomizedSearchCV)
- Testar outros modelos: Gradient Boosting, XGBoost, LightGBM
- Avaliar impacto de cada feature via importância do Random Forest
