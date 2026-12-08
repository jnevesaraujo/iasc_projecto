###################################################################################
## Rainhas: Demonstração
###################################################################################
# Demonstração e validação dos algoritmos de procura local e meta-heurísticas
# aplicados ao Problema das 8 Rainhas.
#
# O programa executa sequencialmente e compara a resolução do problema através de
# quatro métodos de optimização:
# 1. Hill-Climbing (Procura local sôfrega)
# 2. Hill-Climbing Estocástico (Selecção aleatória de vizinhos com melhoria)
# 3. Hill-Climbing Estocástico com Um Sucessor (Primeiro sucessor aleatório que melhora)
# 4. Hill-Climbing com Reinício Aleatório (Múltiplas procuras a partir de novos estados)
# 5. Simulated Annealing (Arrefecimento/Têmpera Simulada com aceitação estocástica)
#
# A representação do estado inicial é definida por uma sequência de posições onde
# cada elemento indica a linha da rainha em cada coluna (sendo 0 a linha superior).
# Durante a resolução de cada método, a configuração do tabuleiro é visualizada
# a cada iteração.
###################################################################################
# Fontes:
#   MORGADO, Luis; Raciocínio automático - Parte 4.pdf, ISEL 2026
#   MORGADO, Luis; Raciocínio automático - Parte 5.pdf, ISEL 2026
#   Claude: Debugging
###################################################################################

from random import Random
import random

from algoritmos.simulated_annealing import SimulatedAnnealing
from problemas.problema_rainhas import ProblemaRainhas
from algoritmos.hill_climbing import HillClimbing
from algoritmos.hill_climbing_estocastico import HillClimbingEstocastico
from algoritmos.hill_climbing_um_sucessor import HillClimbingUmSucessor
from algoritmos.hill_climbing_reinicio import HillClimbingReinicioAleatorio

ESTADO_INICIAL = (4, 1, 0, 4, 6, 6, 5, 2)

problema = ProblemaRainhas(8, estado_inicial=ESTADO_INICIAL)

print("=== Hill-Climbing ===\n")
HillClimbing(problema).resolver(mostrar=True)

print("=== Hill-Climbing estocástico ===\n")
HillClimbingEstocastico(problema, Random(0)).resolver(mostrar=True)

print("=== Hill-Climbing estocástico 1 Sucessor ===\n")
HillClimbingUmSucessor(problema, Random(0)).resolver(mostrar=True)

print("=== Hill-Climbing com reinício aleatório ===\n")
HillClimbingReinicioAleatorio(problema, num_reinicios=9).resolver(mostrar=True)

print("=== Simulated Annealing ===\n")
random.seed(31)
agenda = lambda t: 10.0 * (0.99 ** t)
SimulatedAnnealing(problema, fT=agenda, tmax=1000).resolver(mostrar=True)