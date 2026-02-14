# 📦 Guia de Instalação - Gelato Mágico

## Pré-requisitos

### Sistema Operacional
- Windows 10/11, macOS 10.14+ ou Linux (Ubuntu 20.04+)

### Software Necessário
- **Python 3.10+** - [Baixar](https://www.python.org/downloads/)
- **Git** - [Baixar](https://git-scm.com/download)
- **Pip** - Geralmente já vem com Python

### Verificar Instalação

```bash
python --version       # Deve ser 3.10+
git --version         # Deve ser 2.0+
pip --version         # Qualquer versão recente
```

---

## 🚀 Instalação Rápida (5 minutos)

### 1. Clonar o Repositório

```bash
# HTTPS
git clone https://github.com/seu-usuario/gelato-magico-ml.git
cd gelato-magico-ml

# OU SSH
git clone git@github.com:seu-usuario/gelato-magico-ml.git
cd gelato-magico-ml
```

### 2. Criar Ambiente Virtual

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

Você saberá que está ativado quando ver `(venv)` no início do prompt.

### 3. Instalar Dependências

```bash
pip install -r requirements.txt
```

Isso instalará:
- numpy
- pandas
- scikit-learn
- mlflow
- matplotlib
- seaborn

### 4. Pronto! 🎉

O ambiente está configurado. Agora você pode executar o projeto.

---

## 📊 Usar o Projeto

### Treinar o Modelo

```bash
python train_model.py
```

**O que acontece:**
- Gera dados sintéticos (365 amostras)
- Treina modelo de regressão linear
- Registra métricas no MLflow
- Salva arquivos em `models/` e `data/`
- Exibe performance do modelo

**Tempo esperado**: 5-10 segundos

### Fazer Previsões

```bash
python predicao_producao.py
```

**Resultado:**
- Carrega modelo treinado
- Apresenta previsões para 6 cenários de temperatura
- Mostra intervalos de confiança (95%)

### Ver Exemplos de Uso

```bash
python exemplo_uso.py
```

**Exemplos inclusos:**
1. Previsão simples para uma temperatura
2. Previsão com intervalo de confiança
3. Múltiplos cenários
4. Sistema de recomendação de produção

### Visualizar MLflow

```bash
mlflow ui --host 0.0.0.0 --port 5000
```

Então acesse: **http://localhost:5000**

(Pressione Ctrl+C para parar)

---

## 📁 Estrutura de Arquivos

Após a instalação e primeiro treinamento, você terá:

```
gelato-magico-ml/
├── venv/                    # Ambiente virtual (ignorado no git)
├── .git/                    # Repositório Git
├── .gitignore              # Arquivos a ignorar
│
├── README.md               # Documentação principal
├── TECHNICAL.md            # Documentação técnica
├── INSTALLATION.md         # Este arquivo
│
├── train_model.py          # Script de treinamento ⭐
├── predicao_producao.py    # Sistema de previsão ⭐
├── exemplo_uso.py          # Exemplos de uso
├── requirements.txt        # Dependências
│
├── data/
│   └── dados_brutos.csv    # Dataset (365 linhas)
│
├── models/                 # 🔑 Arquivos críticos
│   ├── modelo_gelato.pkl   # Modelo serializado
│   ├── scaler.pkl          # Normalizador serializado
│   └── metadata.json       # Informações do modelo
│
├── inputs/
│   └── analise_texto.txt   # Textos analisados
│
└── mlruns/                 # Rastreamento MLflow
    └── 0/                  # Experimento 0
        └── runs/           # Runs armazenados
```

---

## ✅ Verificar Instalação

Execute este script para verificar se tudo está ok:

```bash
python -c "
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import mlflow
print('✓ NumPy:', np.__version__)
print('✓ Pandas:', pd.__version__)
print('✓ scikit-learn:', '\033[92mOK\033[0m')
print('✓ MLflow:', mlflow.__version__)
print('\n🎉 Todas as dependências estão instaladas!')
"
```

---

## 🔧 Troubleshooting

### Problema: "ModuleNotFoundError: No module named 'pandas'"

**Solução 1**: Certifique-se que o ambiente virtual está ativado
```bash
# Windows
venv\Scripts\activate

# macOS/Linux  
source venv/bin/activate
```

**Solução 2**: Reinstale as dependências
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Problema: "python: command not found" ou "python não é reconhecido"

**Windows**: Use `python` ou `py`
```bash
python --version
py --version
```

**macOS/Linux**: Use `python3`
```bash
python3 --version
```

E execute:
```bash
python3 -m venv venv
source venv/bin/activate
```

### Problema: Permissão negada em scripts

**macOS/Linux**: 
```bash
chmod +x train_model.py
chmod +x predicao_producao.py
```

### Problema: MLflow porta 5000 já em uso

**Mudar porta**:
```bash
mlflow ui --host 0.0.0.0 --port 5001
```

---

## 🐍 Versões Testadas

| Componente | Testado | Status |
|-----------|---------|--------|
| Python | 3.10.11 | ✅ OK |
| Python | 3.11.x | ✅ OK |
| Python | 3.12.x | ✅ OK |
| NumPy | 1.24.3 | ✅ OK |
| Pandas | 2.0.3 | ✅ OK |
| scikit-learn | 1.3.0 | ✅ OK |
| MLflow | 2.7.0+ | ✅ OK |
| Windows | 10/11 | ✅ OK |
| macOS | 11+ | ✅ OK |
| Linux | Ubuntu 20.04+ | ✅ OK |

---

## 💻 Próximos Passos

Após a instalação bem-sucedida:

1. **Leia o README.md** - Visão geral do projeto
2. **Execute exemplo_uso.py** - Veja exemplos práticos
3. **Leia TECHNICAL.md** - Entenda a arquitetura
4. **Explore o código** - Estude train_model.py e predicao_producao.py
5. **Customize** - Adapte para seus dados

---

## 📚 Recursos Adicionais

- [Python Documentation](https://docs.python.org/3/)
- [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [Pandas Documentation](https://pandas.pydata.org/docs/)

---

## 🆘 Suporte

Se encontrar problemas:

1. Verifique se Python 3.10+ está instalado
2. Certifique-se que o ambiente virtual está ativado
3. Reinstale as dependências: `pip install -r requirements.txt --upgrade`
4. Abra uma issue no GitHub com detalhes do erro
5. Consulte TECHNICAL.md para troubleshooting avançado

---

## ✨ Instalaçã Confirmada!

Se você chegou aqui, significa que:
- ✅ Python está instalado
- ✅ Pip está funcionando
- ✅ You're ready to build ML models! 🚀

**Próximo comando:**
```bash
python train_model.py
```

---

**Versão**: 1.0
**Data**: Fevereiro 2026
**Status**: ✅ Testado e Aprovado
