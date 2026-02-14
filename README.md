# 🍦 Gelato Mágico - Previsão de Vendas com Machine Learning

## 📊 Visão Geral do Projeto

**Gelato Mágico** é um projeto de Machine Learning que desenvolve um modelo preditivo capaz de prever a quantidade de sorvetes que serão vendidos com base na temperatura ambiente. Este projeto foi desenvolvido como parte de um desafio prático de aprendizado em Machine Learning, MLflow e Cloud Computing.

### 🎯 Objetivo Principal

Construir um sistema inteligente de previsão de demanda que permite aos proprietários da sorveteria:
- ✅ Otimizar a produção de sorvetes
- ✅ Reduzir desperdícios
- ✅ Maximizar lucros
- ✅ Antecipar demanda com base em previsão climática

---

## 📁 Estrutura do Projeto

```
gelato-magico-ml/
├── train_model.py              # Script principal de treinamento
├── predicao_producao.py         # Sistema de previsão em produção
├── requirements.txt             # Dependências do projeto
├── README.md                    # Este arquivo
├── data/
│   └── dados_brutos.csv         # Dataset de treinamento
├── models/
│   ├── modelo_gelato.pkl        # Modelo treinado
│   ├── scaler.pkl               # Normalizador de dados
│   └── metadata.json            # Metadados do modelo
├── inputs/
│   └── analise_texto.txt        # Análise de sentimentos e insights
└── mlruns/                      # Rastreamento de experimentos MLflow
```

---

## 📝 Análise de Sentimentos - Textos Analisados

### Textos Processados

Foram analisados **8 textos** fundamentais sobre o projeto, destacando-se:

1. **Correlação temperatura-vendas**: Identificação clara da relação entre clima e demanda
2. **Machine Learning como ferramenta**: Capacidade de converter dados em conhecimento acionável
3. **Regressão linear**: Metodologia eficaz para relações lineares
4. **MLflow**: Importância do versionamento e gerenciamento de modelos
5. **Pipeline estruturado**: Reprodutibilidade e escalabilidade
6. **Validação rigorosa**: Garantia de confiabilidade antes da produção
7. **Cloud computing**: Infraestrutura escalável para deployment
8. **Aprendizados integrados**: Abordagem profissional e completa

### 💡 Insights Principais

- **IA compreende dados em contexto**: Os sentimentos expressos refletem a importância de uma abordagem sistemática
- **Valor comercial claro**: Machine Learning não é apenas teoria, mas ferramenta de negócio
- **Importância da rastreabilidade**: MLflow garante que cada experimento seja documentado
- **Implementação em produção**: Todo modelo precisa passar por validação antes do uso real

**Arquivo de análise**: `inputs/analise_texto.txt`

---

## 🤖 Modelo de Machine Learning

### Algoritmo Utilizado

**Regressão Linear** com normalização de dados via StandardScaler

```
Equação: Vendas = (Coeficiente × Temperatura_Normalizada) + Intercepto
```

### 📊 Dataset de Treinamento

- **Tamanho total**: 365 amostras (1 ano de dados)
- **Temperatura**: 15.10°C a 34.80°C
- **Vendas**: 30.93 a 92.46 unidades
- **Correlação temperatura-vendas**: **0.9157** (correlação muito forte!)
- **Split treino/teste**: 80% / 20%

### 🎯 Performance do Modelo

#### Métricas de Treino
```
R² Score:  0.8407 (84.07% da variância explicada)
RMSE:      5.0067 unidades
MAE:       3.9894 unidades
```

#### Métricas de Teste
```
R² Score:  0.8296 (82.96% da variância explicada) ⭐
RMSE:      5.2652 unidades
MAE:       4.0310 unidades
```

**Interpretação**: O modelo explica aproximadamente **83% da variância** nas vendas de sorvete, indicando um ajuste muito bom aos dados!

---

## 🔮 Exemplos de Previsão

Resultado do sistema de previsão em produção:

```
PREVISÕES PARA DIFERENTES TEMPERATURAS:

🌡️  Temperatura: 18.0°C
   Previsão: 46.37 unidades
   Intervalo (95%): [36.05, 56.69]

🌡️  Temperatura: 22.0°C
   Previsão: 54.23 unidades
   Intervalo (95%): [43.91, 64.55]

🌡️  Temperatura: 25.0°C
   Previsão: 60.13 unidades
   Intervalo (95%): [49.81, 70.45]

🌡️  Temperatura: 28.0°C
   Previsão: 66.03 unidades
   Intervalo (95%): [55.71, 76.35]

🌡️  Temperatura: 32.0°C
   Previsão: 73.90 unidades
   Intervalo (95%): [63.58, 84.22]

🌡️  Temperatura: 35.0°C
   Previsão: 79.80 unidades
   Intervalo (95%): [69.48, 90.12]
```

**Observação**: Para cada previsão, fornecemos um **intervalo de confiança de 95%**, refletindo a incerteza do modelo.

---

## 📈 Saída do Treinamento

```
======================================================================
🍦 GELATO MÁGICO - MODELO DE PREVISÃO DE VENDAS COM ML 🍦
======================================================================

📊 FASE 1: Preparando os dados...
✓ Dataset criado com 365 amostras
  - Temperatura: min=15.10°C, max=34.80°C
  - Vendas: min=30.93, max=92.46
  - Correlação temperatura-vendas: 0.9157

🔄 FASE 2: Dividindo dados em treino e teste...
✓ Dados divididos:
  - Treino: 292 amostras
  - Teste: 73 amostras

📈 FASE 3: Normalizando os dados...
✓ Dados normalizados com StandardScaler

🤖 FASE 4: Treinando o modelo com rastreamento MLflow...
✓ Parâmetros e métricas registrados no MLflow

📊 FASE 5: Avaliando o modelo...
✓ Métricas de TESTE:
  - R² Score: 0.8296
  - RMSE: 5.2652
  - MAE: 4.0310

🔮 FASE 6: Testando previsões em tempo real...
✓ Modelo pronto para produção

💾 FASE 7: Salvando o modelo para produção...
✓ Modelo salvo em 'models/modelo_gelato.pkl'
✓ Scaler salvo em 'models/scaler.pkl'
✓ Metadados salvos em 'models/metadata.json'

✅ PROJETO CONCLUÍDO COM SUCESSO!
```

---

## 🚀 Como Usar o Projeto

### 1. Instalação de Dependências

```bash
pip install -r requirements.txt
```

### 2. Treinar o Modelo

```bash
python train_model.py
```

Este comando irá:
- Gerar dados sintéticos realistas
- Treinar o modelo de regressão linear
- Registrar experimentos no MLflow
- Salvar o modelo para produção

### 3. Usar o Sistema de Previsão

```bash
python predicao_producao.py
```

Isso executará o módulo `PreditorGelato` que carrega o modelo treinado e realiza previsões.

### 4. Integrar na Sua Aplicação

```python
from predicao_producao import PreditorGelato

# Carregar o modelo
preditor = PreditorGelato()

# Fazer uma previsão
previsao = preditor.prever(temperatura=25.0)
print(f"Vendas previstas para 25°C: {previsao:.2f} unidades")

# Previsão com intervalo de confiança
resultado = preditor.prever_com_intervalo(temperatura=30.0)
print(f"Intervalo: [{resultado['intervalo_inferior']:.2f}, {resultado['intervalo_superior']:.2f}]")
```

---

## 💡 Insights e Aprendizados Principais

### 1. **Importância da Correlação de Dados**
A correlação de 0.9157 entre temperatura e vendas confirma que essa é uma excelente variável preditora. Em reais aplicações, explorar múltiplas variáveis (umidade, dia da semana, feriados, etc.) melhoraria ainda mais o modelo.

### 2. **Normalização é Crucial**
O StandardScaler garante que a variável de temperatura esteja em escala apropriada, evitando que magnitudes diferentes distorçam o aprendizado do modelo.

### 3. **Validação e Teste Independentes**
O split 80/20 garante que avaliamos o modelo em dados que nunca viu. A pequena diferença entre R² de treino (0.8407) e teste (0.8296) indica que o modelo não está overfitting.

### 4. **MLflow para Reprodutibilidade**
Registrar parâmetros e métricas no MLflow permite:
- Rastrear diferentes versões do modelo
- Comparar experimentos
- Facilitar colaboração entre cientistas de dados

### 5. **Preparação para Produção**
Os modelos `.pkl` e o `metadata.json` permitem:
- Carregar o modelo em qualquer ambiente
- Replicar o preprocessing exato (scaler)
- Documenter performance esperada

### 6. **Intervalos de Confiança**
Fornecer não apenas uma previsão, mas um intervalo (usando RMSE × 1.96), oferece maior realismo sobre a incerteza do modelo.

---

## 🔬 Metodologia Aplicada

### Pipeline de Machine Learning

1. **Preparação de Dados**
   - Geração/Coleta de dados
   - Análise exploratória (correlação, distribuição)

2. **Pré-processamento**
   - Divisão treino/teste
   - Normalização com StandardScaler

3. **Treinamento**
   - Algoritmo: Regressão Linear
   - Framework: scikit-learn

4. **Avaliação**
   - Métricas: R², RMSE, MAE
   - Validação em conjunto de teste

5. **Gerenciamento**
   - Rastreamento com MLflow
   - Armazenamento de artefatos

6. **Produção**
   - Exportação do modelo e scaler
   - Sistema de previsão em tempo real
   - Intervalos de confiança

---

## 📚 Tecnologias Utilizadas

| Tecnologia | Versão | Propósito |
|------------|--------|----------|
| Python | 3.10+ | Linguagem de programação |
| NumPy | 1.24.3 | Operações numéricas |
| Pandas | 2.0.3 | Manipulação de dados |
| scikit-learn | 1.3.0 | Machine Learning |
| MLflow | 2.7.0 | Gerenciamento de modelos |
| Matplotlib | 3.7.2 | Visualização (opcional) |
| Seaborn | 0.12.2 | Visualização avançada (opcional) |

---

## 🌟 Possibilidades de Melhoria

### 1. **Expandir Variáveis Preditoras**
- Umidade relativa do ar
- Dia da semana / Fim de semana
- Períodos de feriado
- Histórico de vendas (lag features)

### 2. **Algoritmos Mais Sofisticados**
- Regressão Polinomial
- Random Forest Regressor
- XGBoost
- Redes Neurais (LSTM para séries temporais)

### 3. **Engenharia de Features**
- Interações entre variáveis
- Transformações polinomiais
- Tratamento de outliers

### 4. **Validação Temporal**
- Cross-validation temporal (para dados de série temporal)
- Teste em período futuro

### 5. **Deployment Avançado**
- API REST com FastAPI/Flask
- Container Docker
- Cloud deployment (AWS, Azure, GCP)
- Auto-scaling baseado em demanda

### 6. **Monitoramento em Produção**
- Detecção de data drift
- Retrainamento automático
- Alertas de performance degradada

---

## 📊 Visualizar Experimentos MLflow

Para visualizar o rastreamento de experimentos:

```bash
mlflow ui --host 0.0.0.0 --port 5000
```

Então acesse: `http://localhost:5000`

---

## 📄 Arquivos do Projeto

| Arquivo | Descrição |
|---------|-----------|
| `train_model.py` | Script principal que treina o modelo e registra no MLflow |
| `predicao_producao.py` | Módulo de previsão em produção com classe `PreditorGelato` |
| `requirements.txt` | Dependências Python |
| `data/dados_brutos.csv` | Dataset de 365 dias |
| `models/modelo_gelato.pkl` | Modelo treinado (serializado) |
| `models/scaler.pkl` | Normalizador (serializado) |
| `models/metadata.json` | Metadados do modelo |
| `inputs/analise_texto.txt` | Textos analisados e insights |
| `mlruns/` | Diretório de rastreamento MLflow |

---

## 🎓 Conceitos Aprendidos

### ✅ Machine Learning
- [x] Regressão Linear
- [x] Divisão treino/teste
- [x] Normalização de dados
- [x] Avaliação de modelos (R², RMSE, MAE)

### ✅ Engenharia de ML
- [x] Pipelines de machine learning
- [x] Reprodutibilidade
- [x] Versionamento de modelos
- [x] Metadados e documentação

### ✅ MLflow
- [x] Rastreamento de experimentos
- [x] Logging de parâmetros e métricas
- [x] Armazenamento de modelos

### ✅ Python Data Science
- [x] Manipulação com Pandas
- [x] Operações numéricas com NumPy
- [x] Machine Learning com scikit-learn
- [x] Serialização com pickle

### ✅ Boas Práticas
- [x] Código estruturado e documentado
- [x] Modularização (classes e funções)
- [x] Gestão de dependências
- [x] Versionamento com Git

---

## 🔗 Referências e Recursos

- [scikit-learn Documentation](https://scikit-learn.org/)
- [MLflow Official Guide](https://mlflow.org/)
- [Machine Learning Fundamentals](https://en.wikipedia.org/wiki/Machine_learning)
- [Regression Analysis](https://en.wikipedia.org/wiki/Regression_analysis)

---

## 📝 Conclusão

O projeto **Gelato Mágico** demonstra uma implementação completa e profissional de um sistema de machine learning, desde a preparação dos dados até o deployment em produção. 

Os resultados alcançados (R² de 0.8296) mostram que o modelo é confiável para orientar decisões de negócio em relação à produção de sorvetes, podendo ser facilmente estendido com:

- Mais variáveis preditoras
- Algoritmos mais sofisticados
- Deployment em infraestrutura cloud
- Monitoramento contínuo em produção

Este projeto serve como base sólida para construir sistemas de IA mais complexos e impactantes! 🚀

---

## 👨‍💻 Autor

Projeto desenvolvido como desafio prático de Machine Learning - Desenvolvida no contexto do bootcamp DIO.

---

## 📄 Licença

Este projeto está disponível para fins educacionais e comerciais.

---

**Última atualização**: Fevereiro 2026
**Status**: ✅ Produção
**Versão do Modelo**: 1.0

🍦 **Gelato Mágico - Onde dados encontram sorvete!** 🍦
