# -*- coding: utf-8 -*-
"""
SCRIPT SIMPLIFICADO - Executa todas as 3 fases do ML Pipeline
"""

import subprocess
import sys
import os
from datetime import datetime

# Forçar saída UTF-8 para evitar erros com acentos no Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def run_script(script_name, fase_num):
    """Executa um script Python e retorna sucesso/falha"""
    print(f"\n[{fase_num}] Executando {script_name}...")
    print("-"*70)
    
    try:
        result = subprocess.run(
            [sys.executable, script_name],
            cwd=os.getcwd(),
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=180
        )
        
        # Mostrar output
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print("ERROS:", result.stderr)
        
        if result.returncode == 0:
            print(f"\n[OK] {script_name} completado!")
            return True
        else:
            print(f"\n[ERRO] {script_name} falhou (código: {result.returncode})")
            return False
            
    except Exception as e:
        print(f"[ERRO] Falha ao executar {script_name}: {str(e)}")
        return False

print("\n" + "="*70)
print("PIPELINE DE MACHINE LEARNING - MERCADO DO UIGE")
print("="*70)
print(f"Iniciado: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")

# Executar 3 fases
resultados = {}
resultados['Fase 1'] = run_script('analise_mercado_v3.py', 'FASE 1/3')
resultados['Fase 2'] = run_script('treino_nao_supervisionado_v3.py', 'FASE 2/3')
resultados['Fase 3'] = run_script('treino_supervisionado_v3.py', 'FASE 3/3')

# Resumo final
print("\n" + "="*70)
print("RESUMO FINAL")
print("="*70)

for fase, sucesso in resultados.items():
    status = "[OK]" if sucesso else "[ERRO]"
    print(f"{status} {fase}")

total_ok = sum(1 for v in resultados.values() if v)
print(f"\nTotal: {total_ok}/3 fases completadas com sucesso")

if total_ok == 3:
    print("\n[SUCESSO] Pipeline completado!")
    
    # Listar arquivos gerados
    print("\nArquivos gerados em ./figuras/:")
    figuras = [f for f in os.listdir('./figuras') if f.endswith('.png')]
    for fig in sorted(figuras):
        print(f"  - {fig}")
else:
    print(f"\n[AVISO] {3-total_ok} fase(s) falharam")

print("\n" + "="*70)
