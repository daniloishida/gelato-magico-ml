#!/usr/bin/env python
"""
Script de Exemplo - Como usar o Gelato Magico em sua aplicação
"""

from predicao_producao import PreditorGelato

def main():
    print("=" * 70)
    print("🍦 EXEMPLO DE INTEGRAÇÃO - GELATO MÁGICO 🍦")
    print("=" * 70)
    print()
    
    # Carregar o preditor
    print("📦 Carregando modelo treinado...")
    preditor = PreditorGelato()
    print()
    
    # Exemplo 1: Previsão simples
    print("=" * 70)
    print("Exemplo 1: Previsão Simples")
    print("=" * 70)
    
    temperatura_dia = 28.5
    vendas_esperadas = preditor.prever(temperatura_dia)
    
    print(f"\nSe a temperatura for {temperatura_dia}°C:")
    print(f"  💰 Espera-se vender: {vendas_esperadas:.2f} unidades de sorvete")
    print(f"  📊 Isso representa um nível de demanda MÉDIO-ALTO")
    print()
    
    # Exemplo 2: Previsão com intervalo de confiança
    print("=" * 70)
    print("Exemplo 2: Previsão com Intervalo de Confiança")
    print("=" * 70)
    
    resultado = preditor.prever_com_intervalo(30.0)
    
    print(f"\nPara temperatura de {resultado['temperatura']}°C:")
    print(f"  🎯 Previsão central: {resultado['previsao']:.2f} unidades")
    print(f"  📉 Intervalo inferior: {resultado['intervalo_inferior']:.2f} unidades")
    print(f"  📈 Intervalo superior: {resultado['intervalo_superior']:.2f} unidades")
    print(f"  ⚠️  Margem de erro (95% confiança): ±{resultado['margem_erro']:.2f} unidades")
    print()
    
    # Exemplo 3: Múltiplas previsões
    print("=" * 70)
    print("Exemplo 3: Previsões para Cenários de Temperatura")
    print("=" * 70)
    
    cenarios = {
        "Dia Frio": 18.0,
        "Dia Ameno": 22.0,
        "Dia Normal": 25.0,
        "Dia Quente": 28.0,
        "Dia Muito Quente": 32.0,
        "Dia Extremo": 35.0
    }
    
    print("\nCenários de Demanda:")
    print("-" * 70)
    print(f"{'Cenário':<20} {'Temperatura':<15} {'Previsão':<15} {'Ação':<20}")
    print("-" * 70)
    
    for cenario, temp in cenarios.items():
        venda = preditor.prever(temp)
        if venda < 45:
            acao = "Produção baixa"
        elif venda < 60:
            acao = "Produção normal"
        elif venda < 75:
            acao = "Produção alta"
        else:
            acao = "Produção máxima!"
        
        print(f"{cenario:<20} {temp:<15.1f}°C {venda:<15.2f} {acao:<20}")
    
    print("-" * 70)
    print()
    
    # Exemplo 4: Sugestão de ações
    print("=" * 70)
    print("Exemplo 4: Sistema de Recomendação de Produção")
    print("=" * 70)
    
    def recomendar_producao(temperatura):
        """Recomenda nível de produção baseado na temperatura"""
        previsao = preditor.prever(temperatura)
        intervalo = preditor.prever_com_intervalo(temperatura)
        
        # Usar limite superior para ser conservador
        limite_superior = intervalo['intervalo_superior']
        
        if limite_superior < 50:
            recomendacao = "PRODUÇÃO BAIXA"
            quantidade = "30-50 unidades"
            estoque = "Reduzido"
        elif limite_superior < 70:
            recomendacao = "PRODUÇÃO NORMAL"
            quantidade = "50-70 unidades"
            estoque = "Normal"
        else:
            recomendacao = "PRODUÇÃO ALTA"
            quantidade = "70-90 unidades"
            estoque = "Expandido"
        
        return {
            'previsao': previsao,
            'limite_superior': limite_superior,
            'recomendacao': recomendacao,
            'quantidade': quantidade,
            'estoque': estoque
        }
    
    # Teste com temperatura de exemplo
    temp_teste = 27.5
    rec = recomendar_producao(temp_teste)
    
    print(f"\n🌡️  Temperatura prevista: {temp_teste}°C")
    print(f"\n📊 Análise:")
    print(f"  • Previsão de vendas: {rec['previsao']:.2f} unidades")
    print(f"  • Limite superior (95%): {rec['limite_superior']:.2f} unidades")
    print(f"\n✅ RECOMENDAÇÃO: {rec['recomendacao']}")
    print(f"  • Quantidade a produzir: {rec['quantidade']}")
    print(f"  • Nível de estoque: {rec['estoque']}")
    print()
    
    print("=" * 70)
    print("🎉 Exemplos concluídos com sucesso!")
    print("=" * 70)

if __name__ == "__main__":
    main()
