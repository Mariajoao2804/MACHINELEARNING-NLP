# -*- coding: utf-8 -*-
"""
FASE 3: CLASSIFICACAO SUPERVISIONADA COM VALIDACAO CRUZADA
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import os
import sys
import warnings

warnings.filterwarnings('ignore')

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from utils import criar_dataset_expandido, PreProcessadorTexto, MAPEAMENTO_SINONIMOS_UIGE, AgenteInsightIA

nome_ficheiro = "Analise_Inquerito_Mercado_Uige - Cópia - Cópia.xlsx"
os.makedirs("./figuras", exist_ok=True)

print("\n" + "="*70)
print("FASE 3: CLASSIFICACAO SUPERVISIONADA COM VALIDACAO CRUZADA")
print("="*70)

try:
    # 1. Dataset expandido
    print("\n[1/8] Criando dataset rotulado expandido...")
    frases_treino, categorias_treino = criar_dataset_expandido()
    print(f"      [OK] Dataset expandido: {len(frases_treino)} exemplos")
    
    from collections import Counter
    dist_classes = Counter(categorias_treino)
    print("\n   Distribuicao de classes:")
    for classe, count in sorted(dist_classes.items()):
        print(f"      - {classe}: {count}")
    
    # 2. Pre-processamento
    print("\n[2/8] Aplicando pre-processamento avancado...")
    preprocessador = PreProcessadorTexto(remover_stopwords=True, usar_stemming=False)
    frases_processadas = [
        ' '.join(preprocessador.processar(frase, MAPEAMENTO_SINONIMOS_UIGE))
        for frase in frases_treino
    ]
    print("      [OK] Texto pre-processado (lematizacao + remocao de stopwords)")
    
    # 3. Dividir dados
    print("\n[3/8] Dividindo dados em treino/teste (70/30)...")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        frases_processadas,
        categorias_treino,
        test_size=0.30,
        random_state=42,
        stratify=categorias_treino
    )
    print(f"      [OK] Treino: {len(X_train_raw)} | Teste: {len(X_test_raw)}")
    
    # 4. Vetorizacao TF-IDF
    print("\n[4/8] Vetorizando texto com TF-IDF...")
    vetorizador = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.9,
        stop_words=None
    )
    X_train_tfidf = vetorizador.fit_transform(X_train_raw)
    X_test_tfidf = vetorizador.transform(X_test_raw)
    print(f"      [OK] Features criadas: {X_train_tfidf.shape[1]} dimensoes")
    
    # 5. Normalizacao
    print("\n[5/8] Normalizando dados...")
    scaler = MaxAbsScaler()
    X_train_scaled = scaler.fit_transform(X_train_tfidf)
    X_test_scaled = scaler.transform(X_test_tfidf)
    print("      [OK] Dados normalizados com MaxAbsScaler")
    
    # 6. Treinar modelos com validacao cruzada
    print("\n[6/8] Treinando modelos com validacao cruzada (5-fold)...")
    
    modelos = {
        "KNN (k=1)": KNeighborsClassifier(n_neighbors=1),
        "Arvore de Decisao": DecisionTreeClassifier(random_state=42, max_depth=5),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5),
        "SVM (linear)": SVC(kernel='linear', random_state=42, probability=True)
    }
    
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    resultados_cv = {}
    
    print("\n   Validacao Cruzada (5-fold):")
    print("   " + "-"*65)
    print("   Modelo                    | Accuracy | Precision | Recall | F1-Score")
    print("   " + "-"*65)
    
    for nome, modelo in modelos.items():
        modelo.fit(X_train_scaled, y_train)
        
        cv_scores = cross_val_score(modelo, X_train_scaled, y_train, cv=kfold, scoring='accuracy')
        resultados_cv[nome] = {
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'modelo': modelo
        }
        
        y_pred = modelo.predict(X_test_scaled)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
        rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
        
        print(f"   {nome:<25} | {acc:8.3f} | {prec:9.3f} | {rec:6.3f} | {f1:8.3f}")
        print(f"      CV Score: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
    
    print("   " + "-"*65)
    
    # 7. Analise do melhor modelo (SVM)
    print("\n[7/8] Analisando o melhor modelo (SVM)...")
    modelo_final = modelos["SVM (linear)"]
    y_pred_final = modelo_final.predict(X_test_scaled)
    
    print("\n   Relatorio de Classificacao Detalhado:")
    print(classification_report(y_test, y_pred_final, zero_division=0))
    
    # 8. Visualizacoes
    print("\n[8/8] Gerando visualizacoes...")
    
    # Matriz de Confusao
    cm = confusion_matrix(y_test, y_pred_final)
    labels_unicos = sorted(set(y_test))
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=labels_unicos,
        yticklabels=labels_unicos,
        ax=ax,
        cbar_kws={'label': 'Contagem'}
    )
    
    ax.set_title(
        'Matriz de Confusao - Modelo SVM\nClassificacao de Categorias Alimentares',
        fontsize=13,
        fontweight='bold',
        pad=15
    )
    ax.set_xlabel('Predicao', fontsize=11, fontweight='bold')
    ax.set_ylabel('Real', fontsize=11, fontweight='bold')
    
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('./figuras/3a_matriz_confusao.png', dpi=300, bbox_inches='tight')
    print("      [OK] Salvo: ./figuras/3a_matriz_confusao.png")
    plt.close()
    
    # Comparacao de modelos
    fig, ax = plt.subplots(figsize=(11, 6))
    
    nomes = list(resultados_cv.keys())
    medias = [resultados_cv[n]['cv_mean'] for n in nomes]
    desvios = [resultados_cv[n]['cv_std'] for n in nomes]
    
    cores_modelos = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
    barras = ax.bar(nomes, medias, yerr=desvios, capsize=10, color=cores_modelos,
                    edgecolor='black', linewidth=1.5, alpha=0.8)
    
    ax.set_ylabel('Accuracy (Validacao Cruzada)', fontsize=11, fontweight='bold')
    ax.set_title(
        'Comparacao de Modelos com Validacao Cruzada (5-fold)\n'
        'Classificacao de Categorias Alimentares',
        fontsize=13,
        fontweight='bold',
        pad=15
    )
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    for barra, media in zip(barras, medias):
        altura = barra.get_height()
        ax.text(barra.get_x() + barra.get_width()/2., altura + 0.02,
                f'{media:.3f}',
                ha='center', va='bottom', fontweight='bold')
    
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig('./figuras/3b_comparacao_modelos_cv.png', dpi=300, bbox_inches='tight')
    print("      [OK] Salvo: ./figuras/3b_comparacao_modelos_cv.png")
    plt.close()
    
    # Importancia de features
    print("\n   Extraindo importancia de features...")
    rf_model = modelos["Random Forest"]
    feature_importance = rf_model.feature_importances_
    
    feature_names = np.array(vetorizador.get_feature_names_out())
    indices_top = np.argsort(feature_importance)[-15:][::-1]
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    features_top = feature_names[indices_top]
    importancias_top = feature_importance[indices_top]
    
    barras = ax.barh(range(len(features_top)), importancias_top, color='#45B7D1', edgecolor='black', linewidth=1.5)
    ax.set_yticks(range(len(features_top)))
    ax.set_yticklabels(features_top)
    ax.set_xlabel('Importancia Relativa', fontsize=11, fontweight='bold')
    ax.set_title(
        'Top 15 Features Mais Importantes\nModelo Random Forest',
        fontsize=13,
        fontweight='bold',
        pad=15
    )
    ax.invert_yaxis()
    
    for i, (barra, imp) in enumerate(zip(barras, importancias_top)):
        ax.text(imp + 0.005, i, f'{imp:.4f}', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('./figuras/3c_importancia_features.png', dpi=300, bbox_inches='tight')
    print("      [OK] Salvo: ./figuras/3c_importancia_features.png")
    plt.close()
    
    # Aplicar no dataset real
    print("\n   Aplicando predicoes no dataset real...")
    df_real = pd.read_excel(nome_ficheiro, sheet_name='Dados_Brutos')
    coluna_alimentos = 'Dos que marcou acima, qual compra em MAIOR quantidade por semana?'
    
    df_real_limpo = df_real[df_real[coluna_alimentos].notna()].copy()
    
    frases_reais_processadas = [
        ' '.join(preprocessador.processar(frase, MAPEAMENTO_SINONIMOS_UIGE))
        for frase in df_real_limpo[coluna_alimentos].astype(str)
    ]
    
    X_real_tfidf = vetorizador.transform(frases_reais_processadas)
    X_real_scaled = scaler.transform(X_real_tfidf)
    
    df_real_limpo['Categoria_Predita'] = modelo_final.predict(X_real_scaled)
    
    decisoes = modelo_final.decision_function(X_real_scaled)
    confianca = np.max(np.abs(decisoes), axis=1)
    denominador = confianca.max() - confianca.min()
    if denominador > 0:
        df_real_limpo['Confianca_Predicao'] = (confianca - confianca.min()) / denominador
    else:
        df_real_limpo['Confianca_Predicao'] = 1.0
    
    df_real_limpo.to_csv("Inquerito_Uige_Supervisionado.csv", index=False)
    print("      [OK] Salvo: Inquerito_Uige_Supervisionado.csv")
    
    # --- NOVO: Resumo de Insights da IA ---
    print("\n" + "-"*70)
    print("  INSIGHTS DA IA: DISTRIBUICAO DE CATEGORIAS NO MERCADO DO UIGE")
    print("-"*70)
    resumo_ia = df_real_limpo['Categoria_Predita'].value_counts(normalize=True) * 100
    for cat, perc in resumo_ia.items():
        print(f"      - {cat:<25}: {perc:>6.1f}% das compras")
        
    # Gerar o Insight Narrativo (Nova camada de IA)
    print("\n  RELATÓRIO ESTRATÉGICO GERADO PELA IA:")
    
    # Nota: Verifique se a sua chave começa com 'AIzaSy'. 
    # A chave atual parece ser um token de autorização e pode falhar.
    API_KEY = os.getenv("GEMINI_API_KEY") 
    
    if not API_KEY:
        print("\n[Aviso] Variável de ambiente GEMINI_API_KEY não encontrada.")
        print("        O agente utilizará a lógica de conclusões estratégica local.")

    agente = AgenteInsightIA()
    relatorio_narrativo = agente.gerar_insights_inteligentes(df_real_limpo, api_key=API_KEY)
    print(relatorio_narrativo)
    print("-"*70)

    print("\n" + "="*70)
    print("FASE 3 CONCLUIDA COM SUCESSO!")
    print("="*70)

except Exception as e:
    print(f"\nERRO: {str(e)}")
    import traceback
    traceback.print_exc()
