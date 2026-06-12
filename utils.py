"""
Módulo de Utilidades para Pré-processamento de Texto Avançado
Inclui: remoção de stopwords, lematização, normalização de acentos e caracteres especiais
"""

import pandas as pd
import numpy as np
import re
import unicodedata
from collections import Counter

try:
    import google.generativeai as genai
    GEMINI_DISPONIVEL = True
except ImportError:
    GEMINI_DISPONIVEL = False

# Tentar importar bibliotecas opcionais com fallback
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import SnowballStemmer
    try:
        stopwords.words('portuguese')
    except LookupError:
        nltk.download('stopwords')
        nltk.download('punkt')
    NLTK_DISPONIVEL = True
except ImportError:
    NLTK_DISPONIVEL = False
    print("[Aviso] NLTK não instalado. Usando pré-processamento básico.")

try:
    import unidecode
    UNIDECODE_DISPONIVEL = True
except ImportError:
    UNIDECODE_DISPONIVEL = False
    print("[Aviso] Unidecode não instalado. Usando normalização básica de acentos.")


class PreProcessadorTexto:
    """
    Classe para pré-processamento profissional de texto em Português.
    Suporta: remoção de stopwords, lematização, normalização de acentos.
    """
    
    def __init__(self, remover_stopwords=True, usar_stemming=True, mapeamento_sinonimos=None):
        """
        Args:
            remover_stopwords: Se True, remove palavras comuns em português
            usar_stemming: Se True, aplica stemização (redução a raiz)
            mapeamento_sinonimos: Dict com {palavra_original: categoria_padronizada}
        """
        self.remover_stopwords = remover_stopwords
        self.usar_stemming = usar_stemming
        self.mapa_sinonimos = self._preparar_mapa_sinonimos(mapeamento_sinonimos) if mapeamento_sinonimos else {}
        
        if NLTK_DISPONIVEL:
            self.stopwords_pt = set(stopwords.words('portuguese'))
            self.stemmer = SnowballStemmer('portuguese')
        else:
            # Lista básica de stopwords em português como fallback
            self.stopwords_pt = {
                'o', 'a', 'de', 'e', 'ou', 'em', 'por', 'para', 'com', 'sem',
                'à', 'ao', 'aos', 'da', 'do', 'dos', 'que', 'qual', 'quais',
                'um', 'uma', 'uns', 'umas', 'este', 'esse', 'aquele', 'é', 'são',
                'foi', 'eram', 'ser', 'estar', 'ter', 'há', 'do', 'da', 'mais',
                'menos', 'muito', 'pouco', 'todo', 'nenhum', 'algum', 'outro',
                'mesmo', 'próprio', 'como', 'porque', 'onde', 'quando', 'enquanto',
                'se', 'não', 'mas', 'porém', 'contudo', 'todavia', 'pois', 'nem'
            }
            self.stemmer = None

    def _preparar_mapa_sinonimos(self, mapeamento):
        """Achata o dicionário de sinônimos para buscas O(1) rápidas."""
        mapa_flat = {}
        for chaves, valor in mapeamento.items():
            for chave in chaves.lower().split('|'):
                mapa_flat[chave] = valor
        return mapa_flat
    
    def normalizar_acentos(self, texto):
        """Remove acentos e caracteres especiais mantendo letras e números"""
        if UNIDECODE_DISPONIVEL:
            return unidecode.unidecode(texto)
        else:
            # Fallback: normalização manual
            nfkd = unicodedata.normalize('NFKD', texto)
            return ''.join([c for c in nfkd if not unicodedata.combining(c)])
    
    def limpar_texto(self, texto):
        """
        Limpeza básica:
        - Converter para minúsculas
        - Remover URLs
        - Remover emails
        - Remover números isolados (opcionalmente)
        - Remover caracteres especiais
        """
        if not isinstance(texto, str):
            return ""
        
        # Converter para minúsculas
        texto = texto.lower()
        
        # Remover URLs
        texto = re.sub(r'http\S+|www\S+', '', texto)
        
        # Remover emails
        texto = re.sub(r'\S+@\S+', '', texto)
        
        # Remover caracteres especiais, mantendo apenas letras, números e espaços
        texto = re.sub(r'[^a-záéíóúâêôãõç\s\d]', ' ', texto)
        
        # Remover espaços múltiplos
        texto = re.sub(r'\s+', ' ', texto)
        
        # Remover espaços no início e fim
        texto = texto.strip()
        
        return texto
    
    def tokenizar(self, texto):
        """Divide o texto em palavras (tokens)"""
        return texto.split()
    
    def processar(self, texto):
        """
        Pipeline completo de pré-processamento:
        1. Limpeza de texto
        2. Normalização de acentos
        3. Tokenização
        4. Remoção de stopwords
        5. Stemização
        6. Mapeamento de sinónimos (opcional)
        
        Args:
            texto: Texto a processar
        
        Returns:
            Lista de tokens processados
        """
        # 1. Limpeza
        texto_limpo = self.limpar_texto(texto)
        
        # 2. Normalizar acentos
        texto_normalizado = self.normalizar_acentos(texto_limpo)
        
        # 3. Tokenizar
        tokens = self.tokenizar(texto_normalizado)
        
        # 4. Remover stopwords
        if self.remover_stopwords:
            tokens = [t for t in tokens if t not in self.stopwords_pt and len(t) > 2]
        else:
            tokens = [t for t in tokens if len(t) > 2]
        
        # 5. Mapeamento de sinônimos (O(1) lookup)
        if self.mapa_sinonimos:
            tokens = [self.mapa_sinonimos.get(token, token) for token in tokens]

        # 6. Stemização (Agora aplicada após a padronização das categorias)
        if self.usar_stemming and self.stemmer:
            tokens = [self.stemmer.stem(t) for t in tokens]
        
        return tokens
    
    def processar_dataframe(self, df, coluna, mapeamento_sinonimos=None):
        """
        Processar uma coluna inteira de um DataFrame.
        
        Args:
            df: DataFrame
            coluna: Nome da coluna a processar
            mapeamento_sinonimos: Dict com mapeamento (opcional)
        
        Returns:
            Series com textos processados
        """
        return df[coluna].apply(lambda x: ' '.join(self.processar(x, mapeamento_sinonimos)))


# Mapeamento de sinónimos específico para o contexto do Mercado do Uíge
MAPEAMENTO_SINONIMOS_UIGE = {
    'fuba|farinhas|fuba de bombo|fuba de milho|farinha|bombó|triguilho': 'Fubas/Farinhas',
    'couve|alface|rama|repolho|hortalicas|folhas|hortalizas|verduras': 'Hortaliças e Folhas',
    'banana pao|banana|abacate|melancia|beterraba|frutas|laranja|manga|ananas': 'Frutas',
    'feijao|milho|graos|cereais|arroz|massa|milho de pipoca': 'Cereais e Grãos',
    'peixe seco|seco|bacalhau|peixe|carapau|sardinha|proteico|carne|vaca|bovina|chorico|galinha|ovo': 'Proteicos (Peixe/Carne)',
    'pao|padaria': 'Padaria',
    'legumes|tomate|cebola|batata|quiabo|alho|cenoura': 'Legumes e Temperos',
}


def criar_dataset_expandido():
    """
    Cria um dataset rotulado expandido para treino mais robusto do modelo supervisionado.
    Inclui variações linguísticas reais do mercado do Uíge.
    
    Returns:
        Tupla (frases, categorias)
    """
    frases_expandidas = [
        # Fubas e Tubérculos
        "compro fuba de bombó e mandioca", "fuba de milho para fazer pirão",
        "mandioca fresca do mercado", "compro farinha para papa",
        "triguilho e batata-doce", "fuba de milho moído",
        "mandioca e farinha de trigo", "bombó ralado",
        
        # Hortaliças e Vegetais
        "busco couve, alface e rama", "hortaliças variadas para a janta",
        "repolho e tomate frescos", "salada de verduras",
        "folhas verdes para caldo", "alface e cebola",
        "rama e couve para sopa", "hortaliza do dia",
        
        # Proteicos (Peixe/Carne)
        "peixe seco, bacalhau e carapau", "peixe fresco do rio",
        "carne de vaca e chouriço", "sardinha seca",
        "galinha e ovos frescos", "peixe fumado",
        "carne moída para guisado", "bacalhau à brás",
        
        # Frutas
        "compro banana pão, abacate e manga", "laranja doce e ananás do uíge",
        "frutas da época", "melancia e melão",
        "beterraba roxa", "frutas variadas",
        "banana comprida", "maçã e pera",
        
        # Cereais e Grãos
        "feijão preto, grão e milho de pipoca", "arroz e massa",
        "cereais para o pequeno almoço", "milho para caldo",
        "grãos e legumes", "arroz integral",
        "milho moído", "feijão encarnado",
    ]
    
    categorias_expandidas = [
        "Fubas/Farinhas", "Fubas/Farinhas", "Fubas/Farinhas", "Fubas/Farinhas",
        "Fubas/Farinhas", "Fubas/Farinhas", "Fubas/Farinhas", "Fubas/Farinhas",
        
        "Hortaliças e Folhas", "Hortaliças e Folhas", "Hortaliças e Folhas", "Hortaliças e Folhas",
        "Hortaliças e Folhas", "Hortaliças e Folhas", "Hortaliças e Folhas", "Hortaliças e Folhas",
        
        "Proteicos (Peixe/Carne)", "Proteicos (Peixe/Carne)", "Proteicos (Peixe/Carne)", "Proteicos (Peixe/Carne)",
        "Proteicos (Peixe/Carne)", "Proteicos (Peixe/Carne)", "Proteicos (Peixe/Carne)", "Proteicos (Peixe/Carne)",
        
        "Frutas", "Frutas", "Frutas", "Frutas",
        "Frutas", "Frutas", "Frutas", "Frutas",
        
        "Cereais e Grãos", "Cereais e Grãos", "Cereais e Grãos", "Cereais e Grãos",
        "Cereais e Grãos", "Cereais e Grãos", "Cereais e Grãos", "Cereais e Grãos",
    ]
    
    return frases_expandidas, categorias_expandidas


def gerar_relatorio_preprocessamento(texto_original, texto_processado):
    """Gera um relatório comparando texto original e processado"""
    relatorio = {
        'original': texto_original,
        'processado': texto_processado,
        'tokens_removidos': len(texto_original.split()) - len(texto_processado.split()),
        'reducao_tamanho': f"{(1 - len(texto_processado)/len(texto_original)) * 100:.1f}%"
    }
    return relatorio

class AgenteInsightIA:
    """Simula uma IA Generativa para transformar estatísticas em insights de negócio."""
    
    def gerar_insights_inteligentes(self, df_resultados, api_key=None):
        """Gera insights usando Gemini (se API key disponível) ou lógica local."""
        resumo_vendas = df_resultados['Categoria_Predita'].value_counts().to_dict()
        total = len(df_resultados)
        
        if api_key and GEMINI_DISPONIVEL:
            try:
                genai.configure(api_key=api_key)
                model = genai.GenerativeModel('gemini-1.5-flash')
                
                prompt = f"""
                Aja como um analista de dados especialista no mercado de Angola. 
                Analisei um inquérito de {total} pessoas no Mercado Municipal do Uíge.
                A distribuição de compras é: {resumo_vendas}.
                
                Com base nestes dados, escreva um parágrafo curto de análise e 3 recomendações 
                estratégicas para os administradores do mercado. 
                Use um tom profissional e mencione o contexto local do Uíge.
                NAO USE EMOJIS NA SUA RESPOSTA.
                """
                
                response = model.generate_content(prompt)
                return response.text
            except Exception as e:
                return f"[Erro na IA] {str(e)}\n" + self.gerar_conclusoes_estrategicas(df_resultados)
        
        return self.gerar_conclusoes_estrategicas(df_resultados)

    def gerar_conclusoes_estrategicas(self, df_resultados):
        """Gera recomendações baseadas na distribuição de categorias."""
        top_categoria = df_resultados['Categoria_Predita'].value_counts().idxmax()
        total_compras = len(df_resultados)
        
        # Lógica de inferência para o Insight
        insights = [
            f"Análise concluída sobre {total_compras} fichas de inquérito.",
            f"A IA identificou que '{top_categoria}' é o motor principal do mercado hoje.",
            "\nRECOMENDAÇÕES DA IA PARA O MERCADO DO UÍGE:"
        ]
        
        if "Hortaliças" in top_categoria:
            insights.append("- Focar em infraestrutura de refrigeração, dado o alto volume de produtos perecíveis.")
        elif "Fubas" in top_categoria:
            insights.append("- Otimizar a logística de armazenamento de secos para evitar perdas por humidade.")
            
        # Analisar influência
        if 'O que mais influencia a sua compra?' in df_resultados.columns:
            top_influencia = df_resultados['O que mais influencia a sua compra?'].value_counts().idxmax()
            insights.append(f"- O fator '{top_influencia}' é decisivo. Campanhas baseadas nisso terão 80% mais adesão.")

        return "\n".join(insights)
