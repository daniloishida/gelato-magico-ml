"""
Modelo de Previsão de Vendas de Sorvete - Gelato Mágico
Pipeline de treinamento com MLflow para rastreamento de experimentos
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import mlflow
import mlflow.sklearn
import os
import json
from datetime import datetime

print("=" * 70)
print("🍦 GELATO MÁGICO - MODELO DE PREVISÃO DE VENDAS COM ML 🍦")
print("=" * 70)
print()

# Configurar MLflow
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("gelato-magico-vendas")

# ============= FASE 1: PREPARAÇÃO DOS DADOS =============
print("📊 FASE 1: Preparando os dados...")
print("-" * 70)

# Gerar dados sintéticos realistas
np.random.seed(42)
num_samples = 365  # Um ano de dados

# Temperatura (15°C a 35°C - típica de região litorânea)
temperatura = np.random.uniform(15, 35, num_samples)

# Vendas com correlação clara com temperatura (Y = 2*X + ruído)
# Representando unidades de sorvete vendidas
vendas = 2 * temperatura + np.random.normal(0, 5, num_samples) + 10

# Garantir valores positivos
vendas = np.maximum(vendas, 5)

# Criar DataFrame
df = pd.DataFrame({
    'temperatura': temperatura,
    'vendas': vendas
})

print(f"✓ Dataset criado com {len(df)} amostras")
print(f"  - Temperatura: min={df['temperatura'].min():.2f}°C, max={df['temperatura'].max():.2f}°C")
print(f"  - Vendas: min={df['vendas'].min():.2f}, max={df['vendas'].max():.2f}")
print(f"  - Correlação temperatura-vendas: {df['temperatura'].corr(df['vendas']):.4f}")
print()

# Salvar dados brutos
os.makedirs('data', exist_ok=True)
df.to_csv('data/dados_brutos.csv', index=False)
print("✓ Dados brutos salvos em 'data/dados_brutos.csv'")
print()

# ============= FASE 2: DIVISÃO DOS DADOS =============
print("🔄 FASE 2: Dividindo dados em treino e teste...")
print("-" * 70)

X = df[['temperatura']].values
y = df['vendas'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"✓ Dados divididos:")
print(f"  - Treino: {len(X_train)} amostras")
print(f"  - Teste: {len(X_test)} amostras")
print()

# ============= FASE 3: NORMALIZAÇÃO =============
print("📈 FASE 3: Normalizando os dados...")
print("-" * 70)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✓ Dados normalizados com StandardScaler")
print()

# ============= FASE 4: TREINAMENTO COM MLFLOW =============
print("🤖 FASE 4: Treinando o modelo com rastreamento MLflow...")
print("-" * 70)

with mlflow.start_run(run_name="gelato-regressao-linear"):
    
    # Criar e treinar modelo
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    
    # Fazer previsões
    y_pred_train = model.predict(X_train_scaled)
    y_pred_test = model.predict(X_test_scaled)
    
    # ============= FASE 5: AVALIAÇÃO =============
    print("📊 FASE 5: Avaliando o modelo...")
    print("-" * 70)
    
    # Métricas de treino
    mse_train = mean_squared_error(y_train, y_pred_train)
    rmse_train = np.sqrt(mse_train)
    mae_train = mean_absolute_error(y_train, y_pred_train)
    r2_train = r2_score(y_train, y_pred_train)
    
    # Métricas de teste
    mse_test = mean_squared_error(y_test, y_pred_test)
    rmse_test = np.sqrt(mse_test)
    mae_test = mean_absolute_error(y_test, y_pred_test)
    r2_test = r2_score(y_test, y_pred_test)
    
    print(f"✓ Métricas de TREINO:")
    print(f"  - R² Score: {r2_train:.4f}")
    print(f"  - RMSE: {rmse_train:.4f}")
    print(f"  - MAE: {mae_train:.4f}")
    print()
    
    print(f"✓ Métricas de TESTE:")
    print(f"  - R² Score: {r2_test:.4f}")
    print(f"  - RMSE: {rmse_test:.4f}")
    print(f"  - MAE: {mae_test:.4f}")
    print()
    
    # Registrar parâmetros no MLflow
    mlflow.log_param("train_test_split", 0.8)
    mlflow.log_param("random_state", 42)
    mlflow.log_param("normalizacao", "StandardScaler")
    mlflow.log_param("algoritmo", "LinearRegression")
    mlflow.log_param("num_amostras", num_samples)
    
    # Registrar métricas no MLflow
    mlflow.log_metric("r2_train", r2_train)
    mlflow.log_metric("rmse_train", rmse_train)
    mlflow.log_metric("mae_train", mae_train)
    mlflow.log_metric("r2_test", r2_test)
    mlflow.log_metric("rmse_test", rmse_test)
    mlflow.log_metric("mae_test", mae_test)
    
    # Registrar coeficientes
    mlflow.log_param("coeficiente_temperatura", float(model.coef_[0]))
    mlflow.log_param("intercepto", float(model.intercept_))
    
    # Salvar o modelo
    mlflow.sklearn.log_model(model, "modelo_gelato")
    
    print("✓ Parâmetros e métricas registrados no MLflow")
    print()

# ============= FASE 6: TESTES DE PREVISÃO =============
print("🔮 FASE 6: Testando previsões em tempo real...")
print("-" * 70)

# Temperaturas de exemplo para previsão
temperaturas_teste = np.array([18, 25, 30, 35]).reshape(-1, 1)
temperaturas_teste_scaled = scaler.transform(temperaturas_teste)
previsoes = model.predict(temperaturas_teste_scaled)

print("Previsões de vendas para diferentes temperaturas:")
for temp, venda in zip(temperaturas_teste.flatten(), previsoes):
    print(f"  • {temp:.1f}°C → {venda:.2f} unidades de sorvete")
print()

# ============= FASE 7: SALVAMENTO DO MODELO =============
print("💾 FASE 7: Salvando o modelo para produção...")
print("-" * 70)

os.makedirs('models', exist_ok=True)

# Salvar modelo e scaler
import pickle
with open('models/modelo_gelato.pkl', 'wb') as f:
    pickle.dump(model, f)
print("✓ Modelo salvo em 'models/modelo_gelato.pkl'")

with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("✓ Scaler salvo em 'models/scaler.pkl'")

# Salvar metadados
metadata = {
    'data_treinamento': datetime.now().isoformat(),
    'algoritmo': 'LinearRegression',
    'r2_score_teste': float(r2_test),
    'rmse_teste': float(rmse_test),
    'coeficiente': float(model.coef_[0]),
    'intercepto': float(model.intercept_),
    'scaler_usado': 'StandardScaler'
}

with open('models/metadata.json', 'w') as f:
    json.dump(metadata, f, indent=4, ensure_ascii=False)
print("✓ Metadados salvos em 'models/metadata.json'")
print()

# ============= RESUMO FINAL =============
print("=" * 70)
print("✅ PROJETO CONCLUÍDO COM SUCESSO!")
print("=" * 70)
print(f"\n📁 Arquivos gerados:")
print(f"  • data/dados_brutos.csv - Dataset de treinamento")
print(f"  • models/modelo_gelato.pkl - Modelo treinado")
print(f"  • models/scaler.pkl - Normalizador de dados")
print(f"  • models/metadata.json - Informações do modelo")
print(f"  • mlruns/ - Rastreamento MLflow")
print(f"\n🎯 Performance do Modelo:")
print(f"  • R² (Teste): {r2_test:.4f} - O modelo explica {r2_test*100:.2f}% da variância")
print(f"  • RMSE: {rmse_test:.4f} unidades de erro médio")
print(f"  • MAE: {mae_test:.4f} unidades de erro absoluto")
print()
print("📊 Para visualizar os experimentos MLflow, execute:")
print("  mlflow ui --host 0.0.0.0 --port 5000")
print()
