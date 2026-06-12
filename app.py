"""
Interface Streamlit para o Pipeline de Machine Learning - Mercado do Uíge
"""

import streamlit as st
import subprocess
import sys
import os
from pathlib import Path
import glob

st.set_page_config(
    page_title="Dashboard ML - Mercado do Uíge",
    page_icon="chart",
    layout="wide"
)

st.title("Pipeline de Machine Learning - Mercado do Uíge")
st.markdown("""
Este é o painel de controlo para o pipeline de Machine Learning do **Mercado Municipal do Uíge**.
Utilize o botão abaixo para processar os dados e visualizar os resultados gerados.
---
""")

# Caminho para o diretório do projeto
PROJETO_DIR = Path(__file__).parent

if st.button("Executar Pipeline Completo"):
    st.info("A executar o pipeline de ML. Por favor, aguarde...")
    
    # Executar o script principal (main.py)
    try:
        process = subprocess.run(
            [sys.executable, str(PROJETO_DIR / 'main.py')],
            cwd=str(PROJETO_DIR),
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace', # Substitui caracteres problemáticos em vez de crashar
            timeout=600 # Aumentado para 10 minutos para pipelines mais longos
        )
        
        st.subheader("Saída do Pipeline:")
        if process.stdout:
            st.code(process.stdout, language='bash')
        if process.stderr:
            st.error("Erros durante a execução:")
            st.code(process.stderr, language='bash')
            
        if process.returncode == 0:
            st.success("Pipeline executado com sucesso!")
        else:
            st.error(f"O pipeline terminou com código de erro: {process.returncode}")
            
    except subprocess.TimeoutExpired:
        st.error("O pipeline excedeu o tempo limite de execução (10 minutos).")
    except Exception as e:
        st.error(f"Ocorreu um erro inesperado: {e}")

st.markdown("---")
st.subheader("Resultados e Visualizações")

# Exibir figuras geradas (sempre que existirem, permitindo ver resultados anteriores)
figuras_path = PROJETO_DIR / 'figuras'
if figuras_path.exists():
    png_files = sorted(glob.glob(str(figuras_path / '*.png')))
    if png_files:
        # Organizar em grelha de 2 colunas para melhor leitura
        cols = st.columns(2)
        for idx, png_file in enumerate(png_files):
            with cols[idx % 2]:
                st.image(png_file, caption=f"Resultado: {os.path.basename(png_file)}", width="stretch")
    else:
        st.info("Aguardando a execução do pipeline para gerar visualizações.")
else:
    st.warning("Pasta de figuras não encontrada. Execute o pipeline para a criar.")

st.markdown("---")
st.caption("Desenvolvido para o Mercado Municipal do Uíge")
