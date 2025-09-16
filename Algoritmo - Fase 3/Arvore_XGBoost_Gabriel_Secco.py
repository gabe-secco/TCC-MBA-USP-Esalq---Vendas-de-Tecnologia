# -*- coding: utf-8 -*-
"""
Created on Wed May 21 2025

@author: Gabriel
"""

#%% Instalação dos pacotes requeridos
!pip install numpy
!pip install pandas
!pip install matplotlib
!pip install seaborn
!pip install scikit-learn
!pip install lightgbm
!pip install xgboost
!pip install shap

#%% Importação dos pacotes Utilizados
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
import xgboost
from sklearn.metrics import roc_auc_score, roc_curve, r2_score
import matplotlib.pyplot as plt
import matplotlib.pylab as pl
import seaborn as sns
import shap
import time

#%% Leitura da Base de Dados

vendas = pd.read_csv("Dados vendas tecnologia.csv")

#%% Dropando coluna de concordancia em participar

vendas = vendas.drop(columns=['concordancia_participacao'])

#%% Adicionando Dummies para as variáveis qualitativas

vendas_dummies = pd.get_dummies(vendas, drop_first=True).astype(int)

print(vendas_dummies.head())

#%% Separando treino e teste (80%/20%)

X = vendas_dummies.drop('sucesso_venda_Sim', axis=1)
y = vendas_dummies['sucesso_venda_Sim']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

print(X_train.shape)
print(y_train.shape)
print(X_test.shape)
print(y_test.shape)

#%% Verificando numero de amostras de cada classe da variável resposta

print(y.value_counts())

#%% Utilizando KFold estratificado para manter o equilíbrio, pois a base de dados é pequena 

cv = StratifiedKFold(n_splits=3, random_state=42, shuffle=True)

#%% Setando parâmetros do GridSearchCV

param_grid = {'n_estimators': [30, 50, 100],
              'max_depth': [2, 3, 4],
              'learning_rate': [0.05, 0.1],
              'subsample': [0.6, 0.8, 1.0],
              'colsample_bytree': [0.5, 0.7, 1.0],
              'gamma': [0, 0.1, 0.2],
              'reg_alpha': [0, 0.01, 0.1],
              'reg_lambda': [0.5, 1, 2]}

#%% Instanciando a classe do XGBoosting

xgb = xgboost.XGBClassifier(objective='binary:logistic', random_state=42)
arvore = GridSearchCV(estimator=xgb, 
                      param_grid=param_grid, 
                      scoring='roc_auc', 
                      cv=cv, 
                      verbose=0, 
                      n_jobs=-1)

#%% Treinando o XGBoost e calculando tempo de execução

tempo_ini = time.time()

arvore.fit(X_train, y_train)

tempo_fim = time.time()
print(f"Tempo de execução: {tempo_fim - tempo_ini} segundos")

#%% Avaliando o modelo de XGBoosting

def avalia(model, X_train, y_train, X_test, y_test):
    p_train = model.predict_proba(X_train)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]

    auc_train = roc_auc_score(y_train, p_train)
    auc_test = roc_auc_score(y_test, p_test)
    
    print(f'Avaliação base de treino: AUC = {auc_train:.2f}')
    print(f'Avaliação base de teste: AUC = {auc_test:.2f}')
    
    fpr_train, tpr_train, _ = roc_curve(y_train, p_train)
    fpr_test, tpr_test, _ = roc_curve(y_test, p_test)
    
    plt.figure(figsize=(10, 6))
    plt.plot(fpr_train, tpr_train, color='red', label=f'Treino AUC = {auc_train:.2f}')
    plt.plot(fpr_test, tpr_test, color='blue', label=f'Teste AUC = {auc_test:.2f}')
    plt.plot([0, 1], [0, 1], color='black', linestyle='--')
    plt.xlabel('Falso Positivo')
    plt.ylabel('Verdadeiro Positivo')
    plt.title('Curva ROC')
    plt.legend()
    plt.show()

melhor_arvore = arvore.best_estimator_
avalia(melhor_arvore, X_train, y_train, X_test, y_test)

#%% Verificando a importância das variáveis no modelo via plot do XGBoost

xgboost.plot_importance(melhor_arvore)
pl.title("xgboost.plot_importance(arvore)")
pl.show()

#%% Fazendo o cálculo dos valores SHAP para o conjunto de dados completo

explica = shap.TreeExplainer(melhor_arvore)
shap_values = explica.shap_values(X)

#%% Plotando o gráfico SHAP para um valor individual

graf_shap_individual = shap.force_plot(explica.expected_value, 
                                       shap_values[0, :], 
                                       X.iloc[0, :])

shap.save_html("force_plot_shap_individual_XGB.html", graf_shap_individual)

#%% Plotando o gráfico SHAP para o conjunto completo de dados

graf_shap_total = shap.force_plot(explica.expected_value, 
                                  shap_values, 
                                  X)
shap.save_html("force_plot_shap_total_XGB.html", graf_shap_total)

#%% Plotando gráfico beeswarm para o conjunto de dados

shap.summary_plot(shap_values, X)

#%% SHAP waterfall de uma amostra individual

shap.waterfall_plot(shap.Explanation(values=shap_values[0], 
                                     base_values=explica.expected_value, 
                                     data=X.iloc[0], 
                                     feature_names=X.columns))

#%% Exemplo - Transformação da previsão final para valores interpretáveis de probabilidade para o caso individual plotado

previsao_final = 1.05
probabilidade_final = 1 / (1 + np.exp(-previsao_final))

print(f"Probabilidade final ajustada: {probabilidade_final:.2%}")
