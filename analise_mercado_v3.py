# -*- coding: utf-8 -*-
"""
FASE 1: ANÁLISE EXPLORATÓRIA DE MERCADO COM PRÉ-PROCESSAMENTO AVANÇADO
=====================================================================
Extrai padrões de consumo com pré-processamento robusto usando lematização,
remoção de stopwords e normalização de acentos.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import os
import sys

# Force UTF-8 output on Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Importar módulo de utilidades criado
from utils import PreProcessadorTexto, MAPEAMENTO_SINONIMOS_UIGE

# Configurações
nome_ficheiro = "Analise_Inquerito_Mercado_Uige - Cópia - Cópia.xlsx"
coluna_alimentos = 'Dos que marcou acima, qual compra em MAIOR quantidade por semana?'

# Criar diretório de figuras se não existir
os.makedirs("./figuras", exist_ok=True)

print("\n" + "="*70)
print("FASE 1: ANALISE EXPLORATORIA DE MERCADO (PRE-PROCESSAMENTO AVANCADO)")
print("="*70)

try:
    # 1. Carregar dados
    print("\n[1/5] Carregando dados do Excel...")
    df = pd.read_excel(nome_ficheiro, sheet_name='Dados_Brutos')
    print(f"      [OK] {len(df)} registos carregados")
    
    # 2. Inicializar pré-processador
    print("\n[2/5] Inicializando pre-processador avancado...")
    preprocessador = PreProcessadorTexto(remover_stopwords=True, usar_stemming=False, mapeamento_sinonimos=MAPEAMENTO_SINONIMOS_UIGE)
    print("      [OK] Pre-processador pronto (com lematizacao e remocao de stopwords)")
    
    # 3. Processar texto com mapeamento de sinónimos
    print("\n[3/5] Processando respostas de texto...")
    todos_alimentos = []
    
    for resposta in df[coluna_alimentos].dropna():
        # Processar com pré-processamento avançado E mapeamento
        tokens = preprocessador.processar(resposta)
        todos_alimentos.extend(tokens)
    
    print(f"      [OK] {len(todos_alimentos)} elementos processados")
    
    # 4. Contar frequências e criar ranking
    print("\n[4/5] Gerando ranking de categorias...")
    contagem = Counter(todos_alimentos)
    df_resultados = pd.DataFrame(
        contagem.items(), 
        columns=['Categoria_Alimento', 'Quantidade']
    ).sort_values(by='Quantidade', ascending=False)
    
    # Exibir resultados
    print("\n" + "-"*70)
    print("  TOP ALIMENTOS MAIS COMPRADOS (APOS PRE-PROCESSAMENTO)")
    print("-"*70)
    print(df_resultados.head(15).to_string(index=False))
    print("-"*70)
    
    # 5. Salvar dados processados
    df_resultados.to_csv("./figuras/alimentos_processados.csv", index=False)
    print("\n[5/5] Gerando visualizacoes...")
    
    # ===== VISUALIZAÇÕES =====
    
    # Gráfico 1: Top 10 alimentos
    plt.figure(figsize=(12, 6))
    sns.set_theme(style="whitegrid")
    
    top_10 = df_resultados.head(10)
    cores = sns.color_palette("viridis", len(top_10))
    
    ax = sns.barplot(
        x='Quantidade',
        y='Categoria_Alimento',
        data=top_10,
        hue='Categoria_Alimento',
        legend=False,
        palette=cores,
        orient='h'
    )
    
    plt.title(
        'Top 10 Categorias Alimentares Mais Compradas\n'
        'Mercado Municipal do Uige (Dados com Pre-processamento Avancado)',
        fontsize=13,
        fontweight='bold',
        pad=15
    )
    plt.xlabel('Numero de Mencoes no Inquerito', fontsize=11)
    plt.ylabel('Categoria de Alimento', fontsize=11)
    
    # Adicionar valores nas barras
    for idx, v in enumerate(top_10['Quantidade']):
        ax.text(v + 0.2, idx, str(int(v)), va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('./figuras/1_top_alimentos_uige.png', dpi=150, bbox_inches='tight')
    print("      [OK] Salvo: ./figuras/1_top_alimentos_uige.png")
    
    # Gráfico 2: Distribuição por categorias principais
    plt.figure(figsize=(10, 6))
    
    # Agrupar categorias por tipo
    def categoria_tipo(cat):
        cat_lower = str(cat).lower()
        if 'fuba' in cat_lower or 'farinha' in cat_lower:
            return 'Fubas/Farinhas'
        elif 'hortal' in cat_lower or 'folha' in cat_lower:
            return 'Hortalicas'
        elif 'fruta' in cat_lower:
            return 'Frutas'
        elif 'cereal' in cat_lower or 'grao' in cat_lower:
            return 'Cereais/Graos'
        elif 'proteico' in cat_lower or 'peixe' in cat_lower or 'carne' in cat_lower:
            return 'Proteicos'
        else:
            return 'Outros'
    
    df_resultados['Tipo_Principal'] = df_resultados['Categoria_Alimento'].apply(categoria_tipo)
    df_tipos = df_resultados.groupby('Tipo_Principal')['Quantidade'].sum().sort_values(ascending=False)
    
    cores_pie = sns.color_palette("Set2", len(df_tipos))
    wedges, texts, autotexts = plt.pie(
        df_tipos,
        labels=df_tipos.index,
        autopct='%1.1f%%',
        colors=cores_pie,
        startangle=90,
        textprops={'fontsize': 11, 'fontweight': 'bold'}
    )
    
    plt.title(
        'Distribuicao de Compras por Tipo de Alimento\nMercado do Uige',
        fontsize=13,
        fontweight='bold',
        pad=15
    )
    
    plt.tight_layout()
    plt.savefig('./figuras/2_distribuicao_tipos_alimentos.png', dpi=150, bbox_inches='tight')
    print("      [OK] Salvo: ./figuras/2_distribuicao_tipos_alimentos.png")
    
    plt.close('all')
    
    print("\n" + "="*70)
    print("FASE 1 CONCLUIDA COM SUCESSO!")
    print("="*70)

except FileNotFoundError:
    print(f"\nERRO: Ficheiro '{nome_ficheiro}' nao encontrado!")
    print("   Certifique-se de que o ficheiro esta na mesma pasta do script.")
except Exception as e:
    print(f"\nERRO durante processamento: {str(e)}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
