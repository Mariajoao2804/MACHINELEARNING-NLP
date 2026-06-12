 Pipeline de ML - Mercado Municipal do Uíge

Este projeto implementa um ecossistema completo de Inteligência Artificial e Processamento de Linguagem Natural (NLP) para analisar padrões de consumo e otimizar a logística do **Mercado Municipal do Uíge, Angola**.

O objetivo é transformar dados brutos de inquéritos populacionais em inteligência estratégica para a administração do mercado.

 Funcionalidades (As 4 Fases)

O pipeline está dividido em quatro módulos principais:

1. Fase 1: NLP & Análise Exploratória:** Processamento avançado de texto (remoção de stopwords, lematização e mapeamento de sinônimos regionais) para identificar os produtos mais procurados.
2. Fase 2: Aprendizado Não Supervisionado:** Segmentação de perfis socioeconômicos de consumidores utilizando o algoritmo **K-Means** e validação por *Silhouette Score*.
3. Fase 3: Aprendizado Supervisionado:** Classificador de categorias alimentares comparando múltiplos modelos (**SVM**, Random Forest, KNN), atingindo alta precisão na categorização automática.
4. Fase 4: Aprendizado por Reforço:** Simulação de rotas logísticas otimizadas para entrega de produtos usando **Q-Learning** (Equação de Bellman).

 Stack Tecnológica

- Linguagem: Python 3.12+
- Processamento: Pandas, NumPy
- Machine Learning: Scikit-Learn
- Visualização: Matplotlib, Seaborn
- NLP: NLTK, Unidecode
- Dashboard: Streamlit
- IA Generativa: Google Gemini 1.5 Flash (via API para geração de insights narrativos)

 Estrutura do Projeto


├── figuras/                 # Gráficos e visualizações geradas
├── app.py                   # Interface visual (Streamlit)
├── main.py                  # Script mestre (executa todo o pipeline)
├── utils.py                 # Classes de pré-processamento e Agente de IA
├── analise_mercado_v3.py    # Código da Fase 1
├── treino_nao_supervisionado_v3.py # Código da Fase 2
├── treino_supervisionado_v3.py     # Código da Fase 3
├── reforco.py               # Código da Fase 4
└── README.md                # Documentação principal

 Como Instalar e Executar

1. Clone o repositório:**

   git clone https://github.com/Mariajoao2804/MACHINELEARNING-NLP.git
   cd NLP-PROJECTO
   

2. Crie um ambiente virtual e instale as dependências:**
   
   python -m venv .venv
   source .venv/bin/activate  # No Windows: .venv\Scripts\activate
   pip install pandas numpy scikit-learn matplotlib seaborn nltk streamlit google-generativeai openpyxl unidecode
   

3. Configure a chave da API (Opcional):
   Para gerar insights automáticos com o Gemini, adicione sua chave às variáveis de ambiente:

   set GEMINI_API_KEY=sua_chave_aqui
   

4. **Execute o Dashboard:**
  
   streamlit run app.py
   
   Ou execute apenas o pipeline via terminal:
   
   python main.py
   

Resultados Esperados

O projeto gera automaticamente na pasta `./figuras/`:
- Ranking de alimentos processados.
- Gráficos de dispersão de clusters de consumidores.
- Matriz de confusão do modelo SVM.
- Mapa visual da rota logística aprendida pela IA.

 Relatório Detalhado
Para uma explicação científica profunda sobre a metodologia, consulte o arquivo `relatorio_projeto.md`.


---
*Nota: Este projeto utiliza codificação UTF-8 para garantir a compatibilidade com caracteres da língua portuguesa em ambientes Windows.*
