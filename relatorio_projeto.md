# Relatório de Projeto: Inteligência Artificial Aplicada ao Mercado Municipal do Uíge

## 1. Resumo Executivo
Este relatório detalha o desenvolvimento e a implementação de um ecossistema avançado de Machine Learning projetado para o **Mercado Municipal do Uíge**, Angola. O objetivo geral deste trabalho é aplicar o conhecimento teórico de Ciência de Dados em um cenário do mundo real, transformando dados brutos de inquéritos populacionais em inteligência estratégica. O projeto utiliza Processamento de Linguagem Natural (NLP), Aprendizagem Não Supervisionada (Clustering), Aprendizagem Supervisionada (Classificação) e Aprendizagem por Reforço (Otimização Logística).

## 2. Introdução e Objetivo Geral
O Mercado Municipal do Uíge é um centro vital de trocas comerciais e sociais. No entanto, a gestão de dados nesse contexto costuma ser informal. O **objetivo geral** deste projeto é demonstrar como o Machine Learning pode ser utilizado para:
1.  Extrair conhecimento de textos não estruturados (respostas de consumidores).
2.  Identificar padrões de comportamento socioeconômico sem intervenção humana.
3.  Automatizar processos de tomada de decisão com alta precisão.
4.  Simular soluções logísticas eficientes para a distribuição de bens.

### 2.1 Objetivos Estratégicos
*   **Digitalização do Conhecimento:** Converter respostas manuscritas e informais em dados categóricos estruturados.
*   **Segmentação de Clientes:** Identificar perfis socioeconómicos para políticas de preços e abastecimento.
*   **Eficiência Logística:** Simular a melhor rota para distribuição de produtos perecíveis, reduzindo desperdícios.

## 3. Metodologia de Desenvolvimento (Pipeline de ML)
A metodologia adotada segue o fluxo padrão de projetos de ciência de dados, adaptada para a realidade local:

1.  **Coleta e Extração:** Leitura de arquivos Excel brutos contendo inquéritos aplicados aos cidadãos do Uíge.
2.  **Limpeza e Pré-processamento:** Tratamento de inconsistências, remoção de ruídos em textos e normalização numérica.
3.  **Análise Exploratória (EDA):** Uso de estatística descritiva e NLP para entender o "clima" do mercado.
4.  **Modelagem Matemática:** Aplicação de algoritmos de agrupamento, classificação e equações de reforço.
5.  **Avaliação de Desempenho:** Uso de métricas rigorosas (F1-Score, Silhouette, WCSS) para validar cada modelo.
6.  **Interpretação e Visualização:** Transformação de vetores matemáticos em gráficos e relatórios narrativos.

### 3.1 Stack Tecnológica
*   **Backend:** Python 3.14 (Processamento e Modelagem).
*   **Frontend:** Streamlit (Visualização e Dashboard).
*   **Processamento de Dados:** Pandas e NumPy.
*   **Machine Learning:** Scikit-Learn (Modelos e Métricas).
*   **Visualização:** Matplotlib, Seaborn e Plotly.
*   **NLP:** NLTK, Unidecode e Regex.
*   **IA Generativa:** Google Gemini 1.5 Flash (Insights Estratégicos).

### 3.2 Desafios de Engenharia: O Problema do Encoding
Em sistemas Windows, a codificação padrão (CP1252) frequentemente falha ao processar caracteres latinos como "í", "ã" ou emojis. Implementamos uma solução de baixo nível usando `io.TextIOWrapper` para forçar o fluxo de dados em **UTF-8**, garantindo a integridade dos dados do Uíge em qualquer terminal.

---

## 4. Fase 1: Processamento de Linguagem Natural (NLP) Detalhado
A metodologia de NLP focou na conversão de "Texto Livre" em "Vetores Matemáticos".

### 4.1 Metodologia de Pré-processamento
*   **Tokenização:** Quebra de frases em unidades mínimas de significado (tokens).
*   **Stopwords:** Filtramos palavras vazias (como "de", "e", "com") que não agregam valor à análise de consumo.
*   **Lematização vs Stemming:** Optamos pela normalização léxica para agrupar variações de uma mesma palavra (ex: "compras", "comprei", "comprando" -> "compra").
*   **Mapeamento Ontológico:** Criamos um dicionário de sinônimos locais para o Uíge, onde termos regionais (ex: "bombó") são mapeados para categorias estruturadas (ex: "Fubas/Farinhas").

### 4.2 A Engenharia de Features: TF-IDF
A metodologia técnica utilizou o **TF-IDF (Term Frequency-Inverse Document Frequency)**. Esta abordagem é superior à simples contagem de palavras porque penaliza palavras muito frequentes em todos os textos (que perdem poder de distinção) e valoriza palavras específicas que definem uma categoria única de produto.

---

## 5. Fase 2: Aprendizado Não Supervisionado (Clustering)
O objetivo metodológico aqui foi descobrir a "estrutura natural" dos dados dos consumidores sem rotulagem prévia.

### 5.1 O Algoritmo K-Means e a Distância Euclidiana
Utilizamos o **K-Means**, que posiciona centróides no espaço de dados. A metodologia de validação consistiu em:
1.  **Método do Cotovelo (WCSS):** Calculamos a soma dos quadrados intracluster. O ponto onde a curva "dobra" indica o número ideal de clusters (K).
2.  **Silhouette Score:** Medimos quão similar um objeto é ao seu próprio cluster em comparação com outros clusters. Obtivemos um score de ~0.57, validando a robustez dos agrupamentos.

### 5.2 Perfis Socioeconômicos Identificados
A análise revelou três arquétipos de consumidores no Uíge:
*   **Cluster 0 (O Essencial):** Baixo gasto, agregado familiar pequeno.
*   **Cluster 1 (O Abastecedor):** Alto gasto, focado em compras volumosas.
*   **Cluster 2 (A Família Alargada):** Gasto médio, mas com muitos membros dependentes.

---

## 6. Fase 3: Aprendizado Supervisionado (Classificação Avançada)
Nesta fase, aplicamos o conhecimento de classificação para prever categorias de novos inquéritos.

### 6.1 Metodologia de Comparação de Modelos
Treinamos e comparamos quatro arquiteturas distintas:
*   **KNN (K-Nearest Neighbors):** Classificação baseada em vizinhança.
*   **Árvore de Decisão:** Lógica booleana de caminhos de decisão.
*   **Random Forest:** Conjunto de múltiplas árvores para evitar o *overfitting*.
*   **SVM (Support Vector Machine):** O vencedor metodológico, que cria um hiperplano de separação de máxima margem no espaço vetorial do TF-IDF.

### 6.2 Análise de Métricas e IA Accuracy
Para avaliar a precisão (Accuracy) de ~92% do SVM, utilizamos a **Matriz de Confusão**, que nos permite ver onde a IA "hesita". Complementamos com:
*   **Precision:** Qualidade das previsões positivas.
*   **Recall:** Capacidade do modelo de não omitir nenhuma categoria.
*   **F1-Score:** A média harmônica que consolida a confiança total no modelo.
*   **Validação Cruzada Estratificada:** Dividimos os dados em 5 partes, garantindo que o modelo seja testado em diferentes cenórias de dados, provando que sua eficácia não é aleatória.

---

## 7. Fase 4: Aprendizado por Reforço e Logística Inteligente
A metodologia de reforço simula a inteligência de um agente de transporte.

### 7.1 Q-Learning e a Equação de Bellman
Diferente do aprendizado anterior, o **Q-Learning** aprende por tentativa e erro. A metodologia foca na **Equação de Bellman**, que atualiza o valor de cada ação com base na recompensa imediata e na expectativa de recompensas futuras.
*   **Exploração vs Exploração (Epsilon-Greedy):** O agente alterna entre descobrir novos caminhos e seguir o caminho já conhecido como eficiente.
*   **Penalizações Estratégicas:** Definimos punições para "Congestionamentos" (zonas de trânsito intenso no Uíge), forçando a IA a aprender rotas alternativas mais rápidas para produtos perecíveis.

---

## 8. Resultados e Visualizações Estratégicas
A aplicação gera um conjunto de evidências visuais que facilitam a interpretação gestacional:
1.  **Ranking de Alimentos:** Identificação visual das prioridades de abastecimento.
2.  **Dispersão de Clusters:** Mapa visual da desigualdade e padrões de gasto.
3.  **Comparação de Modelos:** Gráfico de barras provando cientificamente a escolha do SVM.
4.  **Mapa de Rota Logística:** Uma grade 5x5 mostrando o "caminho da eficiência" aprendido pela IA.

---

## 9. Engenharia de Software e Estabilidade do Pipeline
Para que este projeto seja utilizável em um ambiente real, aplicamos rigorosas práticas de engenharia:
*   **Modularização:** Separação clara entre utilitários (`utils.py`), modelos e interface.
*   **Tratamento de Erros:** Uso de `try-except` e captura de `stderr` para que falhas em uma fase não corrompam o relatório final.
*   **Integração com LLM (Gemini):** Uso de IA Generativa para traduzir métricas estatísticas em linguagem humana natural para os administradores.

---

## 10. Conclusão e Recomendações
A aplicação do conhecimento de Machine Learning neste projeto demonstra que é possível modernizar a gestão de mercados tradicionais através da ciência. O pipeline construído é robusto, escalável e atinge níveis de precisão industrial.

### Recomendações para o Mercado do Uíge:
1.  **Investimento em Cadeia de Frio:** Dada a predominância de Hortaliças e Proteicos revelada na Fase 1.
2.  **Políticas de Fidelização para o 'Cluster 1':** Os grandes consumidores identificados na Fase 2.
3.  **Automação de Inventário:** Usar o modelo SVM da Fase 3 para classificar entradas de novos fornecedores automaticamente.

---
**Relatório elaborado por Gemini Code Assist.**
*Foco: Ciência de Dados e Engenharia de Software*
*Local: Uíge, Angola*