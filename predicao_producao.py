"""
Módulo de Previsão em Produção - Gelato Mágico
Carrega o modelo treinado e realiza previsões em tempo real
"""

import pickle
import json
import numpy as np
from typing import Union, List

class PreditorGelato:
    """Classe para realizar previsões de vendas de sorvete em produção"""
    
    def __init__(self, caminho_modelo: str = 'models/modelo_gelato.pkl',
                 caminho_scaler: str = 'models/scaler.pkl',
                 caminho_metadata: str = 'models/metadata.json'):
        """
        Inicializa o preditor carregando o modelo e metadados
        
        Args:
            caminho_modelo: Caminho para o arquivo do modelo
            caminho_scaler: Caminho para o arquivo do scaler
            caminho_metadata: Caminho para o arquivo de metadados
        """
        # Carregar modelo
        with open(caminho_modelo, 'rb') as f:
            self.modelo = pickle.load(f)
        
        # Carregar scaler
        with open(caminho_scaler, 'rb') as f:
            self.scaler = pickle.load(f)
        
        # Carregar metadados
        with open(caminho_metadata, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)
        
        print("✓ Modelo carregado com sucesso!")
        print(f"  R² (Teste): {self.metadata['r2_score_teste']:.4f}")
        print(f"  RMSE: {self.metadata['rmse_teste']:.4f}")
        print()
    
    def prever(self, temperatura: Union[float, List[float]]) -> Union[float, np.ndarray]:
        """
        Realiza previsão de vendas de sorvete
        
        Args:
            temperatura: Temperatura em Celsius (número ou lista de números)
        
        Returns:
            Previsão de vendas (número ou array)
        """
        # Converter para array se necessário
        if isinstance(temperatura, (int, float)):
            temperatura = np.array([[temperatura]])
            retornar_escalar = True
        else:
            temperatura = np.array(temperatura).reshape(-1, 1)
            retornar_escalar = False
        
        # Normalizar
        temperatura_normalizada = self.scaler.transform(temperatura)
        
        # Prever
        previsao = self.modelo.predict(temperatura_normalizada)
        
        # Retornar formato apropriado
        if retornar_escalar:
            return float(previsao[0])
        return previsao
    
    def prever_com_intervalo(self, temperatura: float, margem_erro: float = 1.96) -> dict:
        """
        Realiza previsão com intervalo de confiança
        
        Args:
            temperatura: Temperatura em Celsius
            margem_erro: Múltiplo do RMSE para intervalo (default: 1.96 para 95%)
        
        Returns:
            Dicionário com previsão e intervalo de confiança
        """
        previsao = self.prever(temperatura)
        rmse = self.metadata['rmse_teste']
        intervalo = margem_erro * rmse
        
        return {
            'temperatura': temperatura,
            'previsao': float(previsao),
            'intervalo_inferior': float(previsao - intervalo),
            'intervalo_superior': float(previsao + intervalo),
            'margem_erro': float(intervalo)
        }


def exemplo_uso():
    """Demonstra o uso do preditor em produção"""
    print("=" * 70)
    print("🍦 GELATO MÁGICO - SISTEMA DE PREVISÃO EM PRODUÇÃO")
    print("=" * 70)
    print()
    
    # Carregar modelo
    preditor = PreditorGelato()
    
    # Exemplos de previsão
    print("📊 PREVISÕES PARA DIFERENTES TEMPERATURAS:")
    print("-" * 70)
    
    temperaturas = [18, 22, 25, 28, 32, 35]
    
    for temp in temperaturas:
        resultado = preditor.prever_com_intervalo(temp)
        print(f"\n🌡️  Temperatura: {resultado['temperatura']:.1f}°C")
        print(f"   Previsão: {resultado['previsao']:.2f} unidades")
        print(f"   Intervalo (95%): [{resultado['intervalo_inferior']:.2f}, {resultado['intervalo_superior']:.2f}]")
    
    print("\n" + "=" * 70)
    print("✓ Sistema de previsão operacional!")
    print("=" * 70)


if __name__ == "__main__":
    exemplo_uso()
