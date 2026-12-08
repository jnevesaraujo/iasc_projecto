###################################################################################
## Problema Caixeiro Viajante: demonstração (TSP: Traveling Sales Problem)
###################################################################################
# Validação e comparação de algoritmos de procura local e meta-heurísticas
# aplicados ao Problema do Caixeiro-Viajante para um conjunto de 10 cidades.
#
# Executa sequencialmente e compara o desempenho de quatro métodos:
# 1. Hill-Climbing (Procura local sôfrega)
# 2. Hill-Climbing Estocástico (Selecção aleatória de vizinhos com melhoria)
# 3. Hill-Climbing Estocástico com Um Sucessor (Primeiro sucessor aleatório que melhora)
# 4. Hill-Climbing com Reinício Aleatório (Múltiplas procuras a partir de novos estados)
# 5. Simulated Annealing (Arrefecimento/Têmpera Simulada com aceitação estocástica)
#
# Durante a execução de cada método, é apresentada a evolução da rota, da distância
# total e das iterações decorridas. No final, é gerada uma tabela comparativa sintética
# com a distância final alcançada e o número de iterações por algoritmo.
###################################################################################
# Fontes:
#   MORGADO, Luis; Raciocínio automático - Parte 4.pdf, ISEL 2026
#   MORGADO, Luis; Raciocínio automático - Parte 5.pdf, ISEL 2026
#   Claude: Debugging
###################################################################################


import random
from random import Random

from algoritmos.hill_climbing import HillClimbing
from algoritmos.hill_climbing_estocastico import HillClimbingEstocastico
from algoritmos.hill_climbing_um_sucessor import HillClimbingUmSucessor
from algoritmos.hill_climbing_reinicio import HillClimbingReinicioAleatorio
from problemas.problema_tsp import ProblemaCaixeiroViajante
from algoritmos.simulated_annealing import SimulatedAnnealing

CIDADES = (
        ("C0", (0, 0)),
        ("C1", (1, 5)),
        ("C2", (2, 2)),
        ("C3", (3, 7)),
        ("C4", (4, 1)),
        ("C5", (5, 5)),
        ("C6", (6, 2)),
        ("C7", (7, 7)),
        ("C8", (8, 1)),
        ("C9", (9, 4)),
    )

problema = ProblemaCaixeiroViajante(CIDADES, rng=Random(23))
agenda = lambda t: 10.0 * (0.99 ** t)

random.seed(31)
metodos = [
    ("Hill-Climbing", HillClimbing(problema)),
    ("Hill-Climbing estocástico", HillClimbingEstocastico(problema, Random(17))),
    ("Hill-Climbing estocástico 1 Sucessor", HillClimbingUmSucessor(problema, Random(17))),
    ("Hill-Climbing com reinício aleatório", HillClimbingReinicioAleatorio(problema, num_reinicios=9)),
    ("Simulated Annealing", SimulatedAnnealing(problema, fT=agenda, tmax=1000)),
]

resultados = []
for nome, procura in metodos:
    print(f"=== {nome} ===\n")
    retorno = procura.resolver(mostrar=True)
    estado = retorno[0] if isinstance(retorno, tuple) and len(retorno) == 2 else retorno
    resultados.append((nome, estado, problema.distancia(estado), procura.iteracoes))
    print()

print("=== Comparação final ===")
print(f"{'Método':36} {'Distância':>12} {'Iterações':>12}  Rota")
for nome, estado, distancia, iteracoes in resultados:
    rota = " -> ".join(problema.cidades[i][0] for i in estado) + f" -> {problema.cidades[estado[0]][0]}"
    print(f"{nome:36} {distancia:12.3f} {iteracoes:12d}  {rota}")