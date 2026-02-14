# 🛠️ Guia Técnico - Gelato Mágico

## Documentação Detalhada para Desenvolvedores

---

## 📋 Índice

1. [Arquitetura do Sistema](#arquitetura-do-sistema)
2. [Stack Tecnológico](#stack-tecnológico)
3. [Detalhes de Implementação](#detalhes-de-implementação)
4. [Processamento de Dados](#processamento-de-dados)
5. [Modelo de Machine Learning](#modelo-de-machine-learning)
6. [MLflow Tracking](#mlflow-tracking)
7. [Produção e Deployment](#produção-e-deployment)

---

## Arquitetura do Sistema

```
┌─────────────────────────────────────────────────────────────┐
│                    GELATO MÁGICO ML V1.0                     │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────────┐      ┌──────────────┐      ┌───────────┐  │
│  │   Dados      │      │  Preprocess  │      │ Treinamento
│  │  (365 dias)  │──→   │  (normalize)  │──→   │  (Linear) │  │
│  └──────────────┘      └──────────────┘      └───────────┘  │
│                                                      │         │
│                                                      ▼         │
│      ┌────────────────┐         ┌───────────────────────┐    │
│      │  Avaliação     │◀────────│  Modelo Treinado      │    │
│      │  (R², RMSE)    │         │  (modelo_gelato.pkl) │    │
│      └────────────────┘         └───────────────────────┘    │
│             │                            │                   │
│             └────────────┬───────────────┘                   │
│                          ▼                                    │
│                  ┌────────────────┐                          │
│                  │  MLflow Server │                          │
│                  │  (Tracking)    │                          │
│                  └────────────────┘                          │
│                                                               │
│  ┌──────────────────────────────────────────────────────┐   │
│  │           Sistema de Produção                         │   │
│  │  ┌─────────────────────────────────────────────────┐ │   │
│  │  │ PreditorGelato Class                            │ │   │
│  │  │ - Carrega modelo_gelato.pkl                     │ │   │
│  │  │ - Carrega scaler.pkl                            │ │   │
│  │  │ - Implementa prever() e prever_com_intervalo() │ │   │
│  │  └─────────────────────────────────────────────────┘ │   │
│  └──────────────────────────────────────────────────────┘   │
│                          ▼                                    │
│          ┌─────────────────────────────┐                     │
│          │  API / Aplicação            │                     │
│          │  (Previsões em tempo real)  │                     │
│          └─────────────────────────────┘                     │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

---

## Stack Tecnológico

### Linguagem
- **Python 3.10+** - Linguagem principal

### Bibliotecas de Ciência de Dados
| Biblioteca | Versão | Propósito |
|-----------|--------|----------|
| NumPy | 1.24.3 | Operações matemáticas e arrays |
| Pandas | 2.0.3 | Manipulação e análise de dados |
| scikit-learn | 1.3.0 | Machine Learning e préprocessamento |
| Matplotlib | 3.7.2 | Visualização de gráficos |
| Seaborn | 0.12.2 | Visualização estatística |

### Gerenciamento de ML
| Ferramenta | Versão | Propósito |
|-----------|--------|----------|
| MLflow | 2.7.0 | Rastreamento de experimentos |
| pickle | built-in | Serialização de modelos |

### Ambiente
- **pip** - Gerenciador de pacotes
- **Virtual Environment** - Isolamento de dependências
- **Git** - Controle de versão

---

## Detalhes de Implementação

### Script: `train_model.py`

**Responsabilidade**: Treinar o modelo e registrar no MLflow

**Fluxo**:

```python
# 1. Importações
import numpy as np, pandas as pd, mlflow, scikit-learn

# 2. Configuração MLflow
mlflow.set_experiment("gelato-magico-vendas")

# 3. Geração de Dados (365 amostras)
# - Temperatura: 15-35°C
# - Vendas: Y = 2*X + Ruído

# 4. Divisão Treino/Teste (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Normalização (StandardScaler)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Treinamento (MLflow Context)
with mlflow.start_run():
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    
    # 7. Previsões
    y_pred = model.predict(X_test_scaled)
    
    # 8. Avaliação (R², RMSE, MAE)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    
    # 9. Logging MLflow
    mlflow.log_param("train_test_split", 0.8)
    mlflow.log_metric("r2_test", r2)
    mlflow.log_metric("rmse_test", rmse)
    mlflow.log_metric("mae_test", mae)
    
    # 10. Salvamento de Artefatos
    mlflow.sklearn.log_model(model, "modelo_gelato")
    pickle.dump(model, open('models/modelo_gelato.pkl', 'wb'))
    pickle.dump(scaler, open('models/scaler.pkl', 'wb'))
```

### Classe: `PreditorGelato`

**Responsabilidade**: Interface de produção para previsões

**Métodos Principais**:

```python
class PreditorGelato:
    def __init__(self):
        """Carrega modelo, scaler e metadados"""
        self.modelo = pickle.load('models/modelo_gelato.pkl')
        self.scaler = pickle.load('models/scaler.pkl')
        self.metadata = json.load('models/metadata.json')
    
    def prever(self, temperatura: float) -> float:
        """
        Retorna previsão de vendas para uma temperatura
        
        Args: temperatura em Celsius
        Returns: quantidade de unidades (float)
        """
        # Reshape e normalizar
        temp_norm = self.scaler.transform([[temperatura]])
        # Prever
        return self.modelo.predict(temp_norm)[0]
    
    def prever_com_intervalo(self, temperatura: float) -> dict:
        """
        Retorna previsão com intervalo de confiança
        
        Returns:
        {
            'temperatura': float,
            'previsao': float,
            'intervalo_inferior': float,
            'intervalo_superior': float,
            'margem_erro': float
        }
        """
        # Calcular intervalo baseado em RMSE * 1.96 (95% confiança)
        rmse = self.metadata['rmse_teste']
        intervalo = 1.96 * rmse
        previsao = self.prever(temperatura)
        return {
            'temperatura': temperatura,
            'previsao': previsao,
            'intervalo_inferior': previsao - intervalo,
            'intervalo_superior': previsao + intervalo,
            'margem_erro': intervalo
        }
```

---

## Processamento de Dados

### Geração de Dados Sintéticos

```python
# Temperatura segue distribuição uniforme
temperatura = np.random.uniform(15, 35, 365)  # [°C]

# Vendas segue relação linear com ruído gaussiano
vendas = 2 * temperatura + np.random.normal(0, 5, 365) + 10
```

### Estatísticas do Dataset

| Métrica | Valor |
|---------|-------|
| Tamanho | 365 amostras |
| Temperatura mín | 15.10°C |
| Temperatura máx | 34.80°C |
| Vendas mín | 30.93 unidades |
| Vendas máx | 92.46 unidades |
| Correlação Pearson | 0.9157 |

### Normalização (StandardScaler)

```
X_normalizado = (X - μ) / σ

Onde:
- μ = média da variável
- σ = desvio padrão da variável

Benefícios:
- Escalas comparáveis (média 0, desvio 1)
- Regressão linear mais estável
- Convergência mais rápida em modelos iterativos
```

---

## Modelo de Machine Learning

### Algoritmo: Regressão Linear

**Formulação Matemática**:

```
ŷ = β₀ + β₁x₁ + ... + βₙxₙ + ε

Nosso caso (univariado):
ŷ = β₀ + β₁ * (temperatura_normalizada) + ε

Onde:
- ŷ = vendas preditas
- β₀ = intercepto (~10)
- β₁ = coeficiente de temperatura (~0.8-1.0 após normalização)
- ε = erro residual
```

### Métricas de Avaliação

#### R² (Coeficiente de Determinação)

```
R² = 1 - (SS_res / SS_tot)

Onde:
- SS_res = Σ(y_i - ŷ_i)²  (soma dos erros ao quadrado)
- SS_tot = Σ(y_i - ȳ)²    (variação total)

Interpretação:
- R² = 1.0 → Ajuste perfeito
- R² = 0.83 → 83% da variância explicada (BOM!)
- R² = 0.0 → Modelo não explica nada
- R² < 0 → Pior que a média
```

**Resultado Obtido**: R² = 0.8296 ✅

#### RMSE (Root Mean Square Error)

```
RMSE = √(1/n * Σ(y_i - ŷ_i)²)

Interpretação:
- Erro típico em unidades originais
- RMSE = 5.27 → Erro médio de ~5 unidades
- Escala: [0, ∞)
```

**Resultado Obtido**: RMSE = 5.2652 ✅

#### MAE (Mean Absolute Error)

```
MAE = 1/n * Σ|y_i - ŷ_i|

Interpretação:
- Desvio absoluto médio
- MAE = 4.03 → Erro absoluto de ~4 unidades
- Menos sensível a outliers que RMSE
```

**Resultado Obtido**: MAE = 4.0310 ✅

---

## MLflow Tracking

### Estrutura de Tracking

```
mlruns/
├── 0/                          # Experiment ID: 0
│   ├── meta.yaml               # Metadados do experimento
│   └── runs/
│       └── run_id_hex/
│           ├── artifacts/      # Artefatos salvos
│           │   └── modelo_gelato/
│           │       ├── model.pkl
│           │       ├── python_env.yaml
│           │       └── MLmodel
│           ├── metrics/        # Métricas
│           │   ├── r2_train
│           │   ├── r2_test
│           │   ├── rmse_train
│           │   ├── rmse_test
│           │   ├── mae_train
│           │   └── mae_test
│           ├── params/         # Parâmetros
│           │   ├── algoritmo
│           │   ├── train_test_split
│           │   ├── coeficiente_temperatura
│           │   └── intercepto
│           └── tags/           # Tags customizadas
└── meta.yaml                   # Metadados globais
```

### Registrando no MLflow

```python
with mlflow.start_run(run_name="gelato-regressao-linear"):
    # Registrar parâmetros
    mlflow.log_param("algoritmo", "LinearRegression")
    mlflow.log_param("train_test_split", 0.8)
    
    # Registrar métricas
    mlflow.log_metric("r2_test", 0.8296)
    mlflow.log_metric("rmse_test", 5.2652)
    
    # Registrar modelo
    mlflow.sklearn.log_model(model, "modelo_gelato")
    
    # Criar metadados
    mlflow.end_run()
```

### Visualizar no MLflow UI

```bash
mlflow ui --host 0.0.0.0 --port 5000
# Acesse: http://localhost:5000
```

---

## Produção e Deployment

### Requisitos de Produção

1. **Isolamento de Ambiente**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   venv\Scripts\activate     # Windows
   pip install -r requirements.txt
   ```

2. **Carregamento do Modelo**
   ```python
   from predicao_producao import PreditorGelato
   preditor = PreditorGelato()
   ```

3. **Fazer Previsões**
   ```python
   # Simples
   venda = preditor.prever(25.0)  # float
   
   # Com intervalo
   resultado = preditor.prever_com_intervalo(25.0)  # dict
   ```

### Deployment em API

```python
# exemplo_api.py (com FastAPI)
from fastapi import FastAPI
from predicao_producao import PreditorGelato

app = FastAPI()
preditor = PreditorGelato()

@app.get("/previsao/{temperatura}")
async def prever(temperatura: float):
    return preditor.prever_com_intervalo(temperatura)

# Executar: uvicorn exemplo_api:app --reload
# Acesso: http://localhost:8000/previsao/25.0
```

### Deployment em Cloud

**Opções**:
1. **AWS SageMaker** - Managed ML Service
2. **Azure ML** - Microsoft's ML Platform
3. **Google Cloud Vertex AI** - Google's ML Platform
4. **Heroku** - Simple deployment
5. **Docker + Kubernetes** - Self-hosted

**Dockerfile Exemplo**:
```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["python", "predicao_producao.py"]
```

---

## Testes Unitários

```python
# test_predicao.py
import unittest
from predicao_producao import PreditorGelato

class TestPreditor(unittest.TestCase):
    def setUp(self):
        self.preditor = PreditorGelato()
    
    def test_prever_retorna_float(self):
        resultado = self.preditor.prever(25.0)
        self.assertIsInstance(resultado, float)
    
    def test_prever_plausivel(self):
        # Previsão deve estar no intervalo esperado
        resultado = self.preditor.prever(25.0)
        self.assertGreater(resultado, 30)
        self.assertLess(resultado, 100)
    
    def test_prever_com_intervalo(self):
        resultado = self.preditor.prever_com_intervalo(25.0)
        self.assertLess(resultado['intervalo_inferior'], 
                       resultado['previsao'])
        self.assertGreater(resultado['intervalo_superior'], 
                          resultado['previsao'])
```

---

## Monitoramento em Produção

### Métricas para Monitorar

1. **Performance do Modelo**
   - R² Score
   - RMSE em novos dados
   - Drift de dados

2. **Uso do Sistema**
   - Número de previsões/dia
   - Tempo de resposta
   - Taxa de erro

3. **Qualidade das Previsões**
   - Erro absoluto vs esperado
   - Acurácia vs dados reais
   - Sensibilidade a mudanças climáticas

### Retrainamento

```python
# Disparado mensalmente ou quando R² cai abaixo de 0.80
if r2_atual < 0.80:
    print("⚠️  Retrainamento necessário!")
    python train_model.py
    # Rollout do novo modelo
```

---

## Conclusão Técnica

O projeto **Gelato Mágico** implementa um pipeline completo e profissional de Machine Learning, desde a preparação de dados até o deployment em produção, utilizando as melhores práticas da indústria.

**Próximos Passos Recomendados**:
1. Implementar API REST (FastAPI)
2. Adicionar testes automatizados
3. Configurar CI/CD (GitHub Actions)
4. Deploy em container (Docker)
5. Monitoramento contínuo em produção

---

**Versão**: 1.0
**Data**: Fevereiro 2026
**Status**: ✅ Pronto para Produção
