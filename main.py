from ambiente_labirinto import Labirinto
from memoria_aprendizagem import MemoriaAprendizagem
from seleccao_accao_sofrega import SeleccaoAccaoSofrega
from aprendizagem import AprendizagemSarsa, AprendizagemQLearning
from algoritmo import AlgoritmoSarsa, AlgoritmoQLearning

###################################################################################
## Labirinto: comparação entre SARSA e Q-Learning
###################################################################################
# Aplicação da biblioteca de aprendizagem por reforço a um robot que navega num
# labirinto. Cada passo custa -1, uma armadilha custa -50 e chegar ao objectivo
# dá uma recompensa positiva. O robot aprende a tabela Q(s, a) com cada algoritmo
# e, em vários momentos do treino, mostra o caminho que faria com a melhor
# acção conhecida, para se ver a política a evoluir.
#
# Os dois algoritmos só diferem no alvo J da aprendizagem:
#   - SARSA (On-Policy): usa a acção a' que vai mesmo ser executada no estado
#     seguinte, exploração incluída. Tende a aprender caminhos mais seguros.
#   - Q-Learning (Off-Policy): usa a melhor acção conhecida do estado seguinte,
#     max Q(s', a*). Tende a aprender o caminho óptimo, mesmo que seja mais arriscado.
###################################################################################
# Mapas (P = início, O = objectivo, ▧ = parede, 🕱 = armadilha)
#
# MAPA_0
# Mapa pequeno, baseado no exemplo dos slides "Aprendizagem de recolha de alvos".
#
# MAPA_1 (teste 1): SARSA e Q-Learning aprendem.
# Labirinto 12x12 com poucas armadilhas. Os dois algoritmos chegam a uma
# política que leva ao objectivo.
#
# MAPA_2 (teste 2): Q-Learning aprende; SARSA nem sempre.
# Labirinto maior (15x15) e com mais armadilhas, em que a exploração pesa mais. O SARSA
# aprende também com as acções de exploração (e as suas armadilhas), por isso pode
# ter mais dificuldade em chegar ao objectivo. O Q-Learning aprende com a melhor ação.
###################################################################################
# Fontes:
#   MORGADO, Luis; Aprendizagem por reforço - Parte 1.pdf, ISEL 2026
#   MORGADO, Luis; Aprendizagem por reforço - Parte 3.pdf, ISEL 2026
#   Claude: Debugging
###################################################################################


MAPA_0 = [
    "..........",
    "..........",
    "▧▧▧▧..O...",
    "...▧.🕱▧▧▧▧",
    "P..▧......",
    "...▧......",
    "...▧......",
    "...▧▧▧▧▧.▧",
    "...▧......",
    ".......🕱..",
]

MAPA_1 = [
    "P.........▧.",   
    "..▧▧▧.▧▧..▧.",   
    "......▧....▧",   
    ".▧▧▧..▧.▧▧.▧",   
    ".▧....▧....▧",  
    ".▧.▧▧▧▧.▧▧..",  
    ".▧.▧......▧.",  
    "...▧.▧▧▧.▧.▧",   
    ".▧.▧...▧...▧",   
    ".▧...▧...🕱.▧",  
    ".▧.▧.▧.▧▧▧.▧",  
    "...🕱.....▧.O", 
]


MAPA_2 = [
    "...........▧...",   
    ".▧▧▧▧▧.▧▧..▧.▧.",   
    ".......▧...▧..▧",  
    ".▧▧▧.▧.▧▧.▧▧..▧",   
    ".▧...▧...▧.....",   
    ".▧.▧.▧▧▧.▧.▧▧..",  
    ".▧.▧.....▧.▧...",  
    "P▧.▧▧▧▧▧▧..▧.▧.", 
    ".▧.......▧.▧.▧O",  
    ".▧▧▧.▧▧▧.▧..▧.▧",   
    "...▧...▧...▧...",  
    ".▧.▧.▧.▧▧▧..▧▧.",   
    ".▧.▧.▧.......▧.",  
    ".▧.🕱...▧▧▧▧▧.🕱.",   
    "..▧........🕱...",   
]


MAPA = MAPA_2
EPSILON, ALPHA, GAMMA = 0.1, 0.2, 0.95
VISTAS = (1, 10, 50, 200, 500)


def sel_algoritmo(metodo):
    memoria = MemoriaAprendizagem()
    selecao = SeleccaoAccaoSofrega(memoria, Labirinto.ACCOES, EPSILON)
    if metodo == "SARSA":
        return AlgoritmoSarsa(selecao, memoria, AprendizagemSarsa(memoria, ALPHA, GAMMA))
    aprendizagem = AprendizagemQLearning(memoria, selecao, ALPHA, GAMMA)
    return AlgoritmoQLearning(selecao, memoria, aprendizagem)


def mostrar_caminho(algoritmo):
    setas = {"cima": "↑", "baixo": "↓", "esq": "←", "dir": "→"}
    grelha = [list(linha) for linha in MAPA]

    passos, final = algoritmo.executar_politica(Labirinto(MAPA), 50)
    for (l, c), a, r in passos:
        if grelha[l][c] == ".":
            grelha[l][c] = setas[a]
    armadilhas = sum(1 for _, _, r in passos if r == Labirinto.ARMADILHA)

    for linha in grelha:
        print("     " + " ".join(linha))
    if final:
        print(f"     chegou ao objectivo em {len(passos)} passos, {armadilhas} armadilhas")
    else:
        print(f"     não chegou ao objectivo ({len(passos)} passos, {armadilhas} armadilhas)")

for metodo in ("SARSA", "Q-Learning"):
    print(f"\n==================== {metodo} ====================")
    algoritmo = sel_algoritmo(metodo)
    ambiente = Labirinto(MAPA)
    treinados = 0
    for n_episodios in VISTAS:

        algoritmo.treinar(ambiente, n_episodios - treinados)
        treinados = n_episodios
        ultimos = ambiente.retornos[-10:]
        print(f"\n  Após {n_episodios} episódios "
              f"(retorno médio dos últimos {len(ultimos)}: {sum(ultimos) / len(ultimos):.1f})")
        mostrar_caminho(algoritmo)
