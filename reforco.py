import numpy as np
import matplotlib
matplotlib.use('Agg')  # Forçar backend não-interativo para evitar erros no servidor/streamlit
import matplotlib.pyplot as plt
import os
import sys

# Forçar saída UTF-8 para evitar erros de codificação no Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

GRID_SIZE = 5
START = (0, 0)      # Armazém Central de Produtos
GOAL = (4, 4)       # Mercado Municipal do Uíge
CONGESTIONAMENTOS = [(1, 1), (2, 2), (3, 3), (1, 3)] # Vias bloqueadas ou com trânsito pesado

ALPHA = 0.1   # Taxa de aprendizagem
GAMMA = 0.95  # Fator de desconto 
EPSILON = 0.2 # Exploração
EPISODES = 500

Q_table = np.zeros((GRID_SIZE, GRID_SIZE, 4))

def transicao_estado_recompensa(estado, acao):
    r, c = estado
    if acao == 0 and r > 0: r -= 1     # Cima
    elif acao == 1 and r < GRID_SIZE - 1: r += 1 # Baixo
    elif acao == 2 and c > 0: c -= 1   # Esquerda
    elif acao == 3 and c < GRID_SIZE - 1: c += 1 # Direita
    
    proximo = (r, c)
    
    if proximo == GOAL:
        return proximo, 100, True  # Chegou ao mercado com sucesso
    elif proximo in CONGESTIONAMENTOS:
        return proximo, -10, False # Penalização pesada por ficar preso no trânsito
    else:
        return proximo, -1, False  # Custo de combustível por cada quarteirão percorrido

print("Treinando o Agente de Logística para rota otima ate ao Mercado do Uige...")
for ep in range(EPISODES):
    estado = START
    terminou = False
    
    while not terminou:
        if np.random.uniform(0, 1) < EPSILON:
            acao = np.random.choice(4)
        else:
            acao = np.argmax(Q_table[estado[0], estado[1]])
            
        proximo_estado, recompensa, terminou = transicao_estado_recompensa(estado, acao)
        
        # Equação de Bellman estrita para atualização da Tabela Q
        max_futuro = np.max(Q_table[proximo_estado[0], proximo_estado[1]])
        Q_table[estado[0], estado[1], acao] += ALPHA * (recompensa + GAMMA * max_futuro - Q_table[estado[0], estado[1], acao])
        
        estado = proximo_estado

print("\n* ROTA OTIMA DESCOBERTA PELO Q-LEARNING:")
estado_actual = START
caminho = [estado_actual]
nomes_acoes = ["Cima", "Baixo", "Esquerda", "Direita"]

passos = 0
while estado_actual != GOAL and passos < 20:
    act = np.argmax(Q_table[estado_actual[0], estado_actual[1]])
    estado_actual, _, _ = transicao_estado_recompensa(estado_actual, act)
    caminho.append(estado_actual)
    passos += 1

print(" -> ".join(str(e) for e in caminho))
print("[Sucesso] O agente aprendeu a melhor rota logistica!")

def plot_rota_logistica(caminho_agente):
    """Gera uma representação visual da grade e da rota aprendida."""
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Desenhar a grade e elementos do ambiente
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            color = 'white'
            if (r, c) == START: color = '#90EE90' # Início (Verde)
            elif (r, c) == GOAL: color = '#FFD700'  # Destino (Ouro)
            elif (r, c) in CONGESTIONAMENTOS: color = '#FF6347' # Trânsito (Tomate)
            
            rect = plt.Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=color, edgecolor='gray', alpha=0.5)
            ax.add_patch(rect)
    
    # Desenhar o caminho percorrido
    if caminho_agente:
        rs, cs = zip(*caminho_agente)
        ax.plot(cs, rs, color='#1E90FF', marker='o', linewidth=3, markersize=12, label='Rota Óptima (IA)')

    ax.set_xticks(range(GRID_SIZE))
    ax.set_yticks(range(GRID_SIZE))
    ax.set_xticklabels([f"C{i}" for i in range(GRID_SIZE)])
    ax.set_yticklabels([f"L{i}" for i in range(GRID_SIZE)])
    ax.invert_yaxis() # Inverter para que (0,0) seja o topo
    
    ax.set_title("Fase 4: Rota Logistica Otima para o Mercado do Uige\n(Q-Learning Reinforcement Learning)", 
                 fontsize=12, fontweight='bold', pad=20)
    ax.legend(loc='upper right')
    
    os.makedirs("./figuras", exist_ok=True)
    plt.savefig('./figuras/4_rota_logistica.png', dpi=300, bbox_inches='tight')
    plt.close()

plot_rota_logistica(caminho)
print("[OK] Gráfico de rota logística salvo em ./figuras/4_rota_logistica.png")