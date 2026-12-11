###################################################################################
## Acústica: Demonstração
###################################################################################
# Aplicação final da biblioteca: tratamento acústico de uma sala de 8 x 6 m.
# Há 28 troços de parede (1 m cada) onde se pode colocar um painel absorvente, com
# um orçamento de 8 painéis. O objectivo é que o tempo de reverberação (T60) nos três
# pontos de escuta fique perto de 0,8 s. Com tolerância de 2%, é um problema em que
# o Hill-Climbing por vezes fica preso num máximo local.
#
# O programa parte do mesmo estado inicial para cinco métodos de optimização:
# 1. Hill-Climbing (Procura local sôfrega)
# 2. Hill-Climbing Estocástico (Selecção aleatória de vizinhos com melhoria)
# 3. Hill-Climbing Estocástico com Um Sucessor (Primeiro sucessor aleatório que melhora)
# 4. Hill-Climbing com Reinício Aleatório (Múltiplas procuras a partir de novos estados)
# 5. Simulated Annealing (Arrefecimento/Têmpera Simulada com aceitação estocástica)
#
# A planta mostra ■ nos troços com painel, F na fonte e 1, 2, 3 nos ouvintes. No
# Hill-Climbing mostram-se todos os passos; nos outros, só o resultado final. No fim,
# uma tabela compara os métodos. As avaliações contam as simulações feitas, que são o
# custo real da procura (uma iteração do Hill-Climbing avalia todos os vizinhos, uma do
# Simulated Annealing só um).
###################################################################################
# Fontes:
#   MORGADO, Luis; Raciocínio automático - Parte 4.pdf, ISEL 2026
#   MORGADO, Luis; Raciocínio automático - Parte 5.pdf, ISEL 2026
#   Claude: Debugging
###################################################################################

from random import Random

from app.sala import Sala
from app.tracador_raios import TracadorRaios
from problemas.problema_acustica import ProblemaAcustica
from algoritmos.hill_climbing import HillClimbing
from algoritmos.hill_climbing_estocastico import HillClimbingEstocastico
from algoritmos.hill_climbing_um_sucessor import HillClimbingUmSucessor
from algoritmos.hill_climbing_reinicio import HillClimbingReinicioAleatorio
from algoritmos.simulated_annealing import SimulatedAnnealing

SEMENTE = 3

# Definição da sala, fonte e ouvintes

sala_largura = 8.0
sala_altura = 6.0
comprimento_troco = 1.0

fonte1 = (1.5, 3.0)
# Definição dos ouvintes 1, 2, 3 (x, y)
o1 = (5.5, 2.0)
o2 = (6.0, 4.5)
o3 = (4.0, 1.0)

sala = Sala(sala_largura, sala_altura, comprimento_troco, fonte=fonte1, ouvintes=[o1, o2, o3])
tracador = TracadorRaios(sala)
problema = ProblemaAcustica(tracador, t60_alvo=0.8, max_paineis=8, tolerancia=0.02, rng=Random(SEMENTE))
agenda = lambda t: 0.15 * (0.995 ** t)

print("=== Sala sem painéis ===\n")
problema.mostrar((0,) * problema.n_trocos)

metodos = [
    ("Hill-Climbing", HillClimbing(problema)),
    ("Hill-Climbing estocástico", HillClimbingEstocastico(problema, Random(1))),
    ("Hill-Climbing estocástico 1 Sucessor", HillClimbingUmSucessor(problema, Random(1))),
    ("Hill-Climbing com reinício aleatório", HillClimbingReinicioAleatorio(problema, num_reinicios=9)),
    ("Simulated Annealing", SimulatedAnnealing(problema, fT=agenda, tmax=1000, rng=Random(1))),
]

resultados = []
for nome, procura in metodos:
    print(f"=== {nome} ===\n")
    problema.reiniciar()
    estado = procura.resolver(mostrar=(nome == "Hill-Climbing"))
    problema.mostrar(estado)
    resultados.append((nome, problema.solucao(estado), problema.erro_t60(estado), sum(estado),
                       problema.avaliacoes, procura.iteracoes))

print("=== Comparação final ===")
print(f"{'Método':36} {'Solução':>8} {'Erro T60':>9} {'Painéis':>8} {'Avaliações':>11} {'Iterações':>10}")
for nome, solucao, erro, paineis, avaliacoes, iteracoes in resultados:
    print(f"{nome:36} {'sim' if solucao else 'não':>8} {erro:9.3f} {paineis:8d} {avaliacoes:11d} {iteracoes:10d}")
