# -*- coding: utf-8 -*-
"""
Created on Mon Sep 09 2025

@author: Gabriel
"""

#%% Instalação dos pacotes requeridos
!pip install numpy
!pip install pandas
!pip install matplotlib
!pip install seaborn
!pip install scikit-learn
!pip install shap

#%% Importação dos pacotes Utilizados
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import time

#%% Leitura da Base de Dados
vendas = pd.read_csv("Dados vendas tecnologia.csv")

#%% Dropando coluna de concordancia em participar
vendas = vendas.drop(columns=['concordancia_participacao'])

#%% Adicionando Dummies para as variáveis qualitativas
vendas_dummies = pd.get_dummies(vendas, drop_first=True).astype(int)

#%% Separando treino e teste (90%/10%)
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
cv = StratifiedKFold(n_splits=5, random_state=42, shuffle=True)

#%% Setando parâmetros do RandomizedSearchCV
param_grid= {'n_estimators': [100, 200, 300, 500],
             'max_depth': [3, 4, 5, None],
             'min_samples_split': [2, 5, 10],
             'min_samples_leaf': [1, 2, 4],
             'max_features': ['sqrt', 'log2', 0.5],
             'bootstrap': [True, False]}

#%% Inicializando classe do Random Forest
arvore = RandomizedSearchCV(estimator=RandomForestClassifier(class_weight='balanced', random_state=42),
                            param_distributions=param_grid,
                            n_iter=20,
                            scoring='roc_auc',
                            cv=cv,
                            random_state=42,
                            n_jobs=-1)

#%% Treinando o Random Forest e calculando tempo de execução
tempo_ini = time.time()

arvore.fit(X_train, y_train)

tempo_fim = time.time()
print(f"Tempo de execução: {tempo_fim - tempo_ini:.2f} segundos")

#%% Avaliando o modelo de Random Forest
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

#%% Fazendo o cálculo dos valores SHAP para o conjunto de dados completo
explica = shap.TreeExplainer(melhor_arvore)
shap_values = explica(X)

#%% Plotando SHAP beeswarm para o conjunto de dados
shap_values_sim = shap_values[..., 1]
shap.plots.beeswarm(shap_values_sim, max_display=X.shape[1])

#%% Plotando SHAP waterfall para ama amostra individual
shap.plots.waterfall(shap_values_sim[0])

#%% Plotando SHAP force plot para o conjunto total de amostras
graf_force_shap_tot = shap.force_plot(explica.expected_value[1],
                                      shap_values_sim.values,
                                      X)  

shap.save_html("force_plot_shap_total_RF.html", graf_force_shap_tot)

#%% Plotando SHAP force plot para uma amostra específica
graf_force_shap_ind = shap.force_plot(explica.expected_value[1],
                                      shap_values_sim[0].values,
                                      X_test.iloc[0])  

shap.save_html("force_plot_shap_individual_RF.html", graf_force_shap_ind)
