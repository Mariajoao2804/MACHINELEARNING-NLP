"""
SCRIPT MESTRE - PIPELINE COMPLETO DE MACHINE LEARNING
======================================================
Executa automaticamente as 3 fases:
1. Análise Exploratória (NLP avançado)
2. Clustering não-supervisionado
3. Classificação supervisionada com validação cruzada

Gera relatório final consolidado com todos os resultados.
"""

import os
import sys
import subprocess
import datetime
from pathlib import Path
import json

# Forçar saída UTF-8 para evitar erros com emojis e acentos no Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print("\n" + "="*80)
print(" "*15 + "PIPELINE DE MACHINE LEARNING - MERCADO DO UÍGE")
print(" "*20 + "Script Mestre Automatizado")
print("="*80)

print(f"\n Iniciado em: {datetime.datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")

# Diretório do projeto
PROJETO_DIR = Path(__file__).parent
SCRIPTS = {
    'Fase 1': 'analise_mercado_v3.py',
    'Fase 2': 'treino_nao_supervisionado_v3.py',
    'Fase 3': 'treino_supervisionado_v3.py',
    'Fase 4': 'reforco.py'
}

# Verificar se todos os arquivos existem
print("\n[Verificação] Verificando arquivos necessários...")
arquivos_existem = True
for fase, script in SCRIPTS.items():
    caminho = PROJETO_DIR / script
    if caminho.exists():
        print(f"   {fase}: {script}")
    else:
        print(f"   {fase}: {script} - NÃO ENCONTRADO!")
        arquivos_existem = False

if not arquivos_existem:
    print("\n Alguns arquivos estão faltando! Abortando...")
    sys.exit(1)

# Criar diretório de figuras
(PROJETO_DIR / 'figuras').mkdir(exist_ok=True)

# Executar cada fase
resultados_execucao = {}
fases_concluidas = []

for fase, script in SCRIPTS.items():
    print("\n" + "-"*80)
    print(f"\n Executando {fase}: {script}")
    print("-"*80)
    
    try:
        resultado = subprocess.run(
            [sys.executable, str(PROJETO_DIR / script)],
            cwd=str(PROJETO_DIR),
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace', # Evita que o script mestre pare se um sub-script enviar caracteres inválidos
            timeout=300
        )
        
        # Exibir output
        if resultado.stdout:
            print(resultado.stdout)
        
        if resultado.stderr:
            print("STDERR:", resultado.stderr)
        
        if resultado.returncode == 0:
            print(f"\n {fase} completada com sucesso!")
            fases_concluidas.append(fase)
            resultados_execucao[fase] = "SUCESSO"
        else:
            print(f"\n  {fase} terminou com código de erro: {resultado.returncode}")
            resultados_execucao[fase] = f"ERRO ({resultado.returncode})"
    
    except subprocess.TimeoutExpired:
        print(f"\n {fase} demorou muito tempo (timeout)")
        resultados_execucao[fase] = "TIMEOUT"
    except Exception as e:
        print(f"\n Erro ao executar {fase}: {str(e)}")
        resultados_execucao[fase] = f"ERRO: {str(e)}"

# Gerar relatório final
print("\n" + "="*80)
print("RELATÓRIO FINAL DE EXECUÇÃO")
print("="*80)

print(f"\n  Concluído em: {datetime.datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")

print("\n Resumo de Execução:")
print("-"*80)
for fase, resultado in resultados_execucao.items():
    status_icon = "[OK]" if resultado == "SUCESSO" else "[ERRO]"
    print(f"{status_icon} {fase:15} : {resultado}")

print("\n" + "-"*80)
total_fases = len(SCRIPTS)
fases_ok = len([r for r in resultados_execucao.values() if r == "SUCESSO"])

print(f"\n Resumo: {fases_ok}/{total_fases} fases completadas com sucesso")

# Listar arquivos gerados
print("\n Arquivos Gerados:")
print("-"*80)

figuras_dir = PROJETO_DIR / 'figuras'
if figuras_dir.exists():
    figuras = sorted(figuras_dir.glob('*.png'))
    if figuras:
        print("\n  Visualizações:")
        for fig in figuras:
            tamanho_kb = fig.stat().st_size / 1024
            print(f"    - {fig.name} ({tamanho_kb:.1f} KB)")

csv_files = sorted(PROJETO_DIR.glob('*.csv'))
if csv_files:
    print("\n  Dados Processados:")
    for csv in csv_files:
        tamanho_kb = csv.stat().st_size / 1024
        registos = len(open(csv).readlines()) - 1
        print(f"    - {csv.name} ({registos} registos, {tamanho_kb:.1f} KB)")

# Criar relatório detalhado em JSON
relatorio = {
    'data_execucao': datetime.datetime.now().isoformat(),
    'fases_executadas': resultados_execucao,
    'fases_concluidas': fases_concluidas,
    'total_fases': total_fases,
    'fases_ok': fases_ok,
    'sucesso_geral': fases_ok == total_fases,
    'arquivos_gerados': {
        'figuras': [f.name for f in (PROJETO_DIR / 'figuras').glob('*.png')] if (PROJETO_DIR / 'figuras').exists() else [],
        'dados': [f.name for f in PROJETO_DIR.glob('*.csv')]
    }
}

with open(PROJETO_DIR / 'relatorio_execucao.json', 'w', encoding='utf-8') as f:
    json.dump(relatorio, f, ensure_ascii=False, indent=2)

print("\n  Relatório JSON:")
print(f"    - relatorio_execucao.json")

# Mensagem final
print("\n" + "="*80)
if fases_ok == total_fases:
    print("\n PIPELINE CONCLUÍDO COM SUCESSO!")
    print("\n Próximos passos:")
    print("   1. Verificar visualizações em ./figuras/")
    print("   2. Analisar dados processados em CSV")
    print("   3. Consultar relatório de execução em relatorio_execucao.json")
else:
    print("\n  PIPELINE CONCLUÍDO COM ERROS!")
    print(f"\n {total_fases - fases_ok} fase(s) falharam. Verifique os erros acima.")

print("\n" + "="*80 + "\n")

# Retornar código de saída apropriado
sys.exit(0 if fases_ok == total_fases else 1)
