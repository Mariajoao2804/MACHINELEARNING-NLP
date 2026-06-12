# -*- coding: utf-8 -*-
"""
FASE 2: SEGMENTACAO DE CONSUMIDORES COM CLUSTERING
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import os
import sys

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

nome_ficheiro = "Analise_Inquerito_Mercado_Uige - Cópia - Cópia.xlsx"
os.makedirs("./figuras", exist_ok=True)

print("\n" + "="*70)
print("FASE 2: SEGMENTACAO DE CONSUMIDORES (APRENDIZADO NAO-SUPERVISIONADO)")
print("="*70)

try:
    # 1. Carregar e preparar dados
    print("\n[1/6] Carregando e preparando dados...")
    df = pd.read_excel(nome_ficheiro, sheet_name='Dados_Brutos')
    
    # Limpar nomes de colunas (remover espaços extras no início/fim e duplos)
    df.columns = [ " ".join(c.split()) for c in df.columns ]
    
    mapeamento_gastos = {
        '500 -1000 KZ ': 750, 
        '2000 KZ': 2000, 
        'Até 5000 KZ': 3500,
        'Ate 5000 KZ': 3500,
        '5.001 - 10.000 KZ': 7500, 
        '10.001-20.000 KZ ': 15000, 
        '20.000 KZ': 25000,
        'Mais de 20.000 KZ': 25000
    }
    
    # Limpar espaços extras para garantir o match no dicionário
    df['Gasto_Limpo'] = df['Quanto gasta em média por visita ao mercado?'].astype(str).str.strip()
    df['Gasto_Numerico'] = df['Gasto_Limpo'].map(mapeamento_gastos)
    df['Membros_Familia'] = pd.to_numeric(df['Membros do agregado familiar'], errors='coerce')
    
    df_cluster = df.dropna(subset=['Gasto_Numerico', 'Membros_Familia']).copy()
    X_features = df_cluster[['Membros_Familia', 'Gasto_Numerico']].values
    
    print(f"      [OK] {len(df_cluster)} registos com dados validos")
    
    # 2. Normalizar dados
    print("\n[2/6] Normalizando features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_features)
    print("      [OK] Dados normalizados com StandardScaler")
    
    # 3. Avaliar métricas
    print("\n[3/6] Avaliando numero otimo de clusters (K=2 a 6)...")
    wcss = []
    silhouette_vals = []
    K_range = range(2, 7)
    
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        wcss.append(km.inertia_)
        silhouette_vals.append(silhouette_score(X_scaled, labels))
    
    print("\n   K | WCSS      | Silhouette")
    print("   " + "-"*28)
    for k, w, s in zip(K_range, wcss, silhouette_vals):
        print(f"   {k} | {w:8.2f}  | {s:7.4f}")
    
    # 4. Gráfico de métricas
    print("\n[4/6] Gerando graficos de avaliacao...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.plot(K_range, wcss, 'bo-', linewidth=2, markersize=8, label='WCSS')
    ax1.set_xlabel('Numero de Clusters (K)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Inercia (WCSS)', fontsize=11, fontweight='bold')
    ax1.set_title('Metodo do Cotovelo\nEncontrar o K otimo', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    ax2.plot(K_range, silhouette_vals, 'ro-', linewidth=2, markersize=8, label='Silhouette')
    ax2.set_xlabel('Numero de Clusters (K)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Silhouette Score', fontsize=11, fontweight='bold')
    ax2.set_title('Silhouette Score\nMaior = Melhor qualidade', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('./figuras/2a_metricas_clustering.png', dpi=300, bbox_inches='tight')
    print("      [OK] Salvo: ./figuras/2a_metricas_clustering.png")
    plt.close()
    
    # 5. Treino com K=3
    print("\n[5/6] Executando K-Means com K=3...")
    k_otimo = 3
    km_final = KMeans(n_clusters=k_otimo, random_state=42, n_init=10)
    df_cluster['Perfil_Consumidor'] = km_final.fit_predict(X_scaled)
    
    centros_originais = scaler.inverse_transform(km_final.cluster_centers_)
    
    print(f"      [OK] Clusters criados (K={k_otimo})")
    print("\n   Perfil | Membros Familia (media) | Gasto Medio (KZ)")
    print("   " + "-"*50)
    for i, (membros, gasto) in enumerate(centros_originais):
        print(f"   {i}      | {membros:^23.1f} | {gasto:>15.0f}")
    
    # 6. Visualizações
    print("\n[6/6] Gerando visualizacoes dos clusters...")
    
    fig, ax = plt.subplots(figsize=(11, 7))
    
    cores = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    marcadores = ['o', 's', '^']
    
    for cluster_id in range(k_otimo):
        mascara = df_cluster['Perfil_Consumidor'] == cluster_id
        dados_cluster = X_features[mascara]
        
        ax.scatter(
            dados_cluster[:, 0],
            dados_cluster[:, 1],
            c=cores[cluster_id],
            marker=marcadores[cluster_id],
            s=150,
            alpha=0.6,
            edgecolors='black',
            linewidth=1.5,
            label=f'Perfil {cluster_id}'
        )
    
    ax.scatter(
        centros_originais[:, 0],
        centros_originais[:, 1],
        c='yellow',
        marker='*',
        s=800,
        edgecolors='red',
        linewidth=2,
        label='Centroides'
    )
    
    ax.set_xlabel('Membros do Agregado Familiar', fontsize=12, fontweight='bold')
    ax.set_ylabel('Gasto Medio por Visita (KZ)', fontsize=12, fontweight='bold')
    ax.set_title(
        'Segmentacao de Consumidores - K-Means (K=3)\nMercado Municipal do Uige',
        fontsize=13,
        fontweight='bold',
        pad=15
    )
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('./figuras/2b_clusters_dispersao.png', dpi=300, bbox_inches='tight')
    print("      [OK] Salvo: ./figuras/2b_clusters_dispersao.png")
    plt.close()
    
    # Salvar dados
    df_cluster.to_csv("Inquerito_Uige_Nao_Supervisionado.csv", index=False)
    print("      [OK] Salvo: Inquerito_Uige_Nao_Supervisionado.csv")
    
    print("\n" + "="*70)
    print("FASE 2 CONCLUIDA COM SUCESSO!")
    print("="*70)

except Exception as e:
    print(f"\nERRO: {str(e)}")
    import traceback
    traceback.print_exc()
