###################################################################################
##  Classe ProblemaCaixeiroViajante
###################################################################################
# Problema do Caixeiro-Viajante (TSP): encontrar o circuito fechado de menor
# distância que visita cada cidade exactamente uma vez e regressa à cidade de partida.
# Herda de Problema e redefine o que é específico do caixeiro viajante.
#
# Estado: tuplo com uma permutação dos índices das cidades; a ordem do tuplo é a
# ordem do percurso, e a última cidade liga de volta à primeira.
#
# Como as procuras maximizam a função de avaliação, avaliar() devolve o negativo da
# distância total: quanto menor o percurso, maior o valor.
#
###################################################################################
# __init__
# - cidades: tuplo com as cidades do problema, cada uma como (nome, (x, y)).
#   O índice de cada cidade nesse tuplo é o que aparece nos estados.
# - estado_inicial: percurso de partida; se não for dado, é a ordem das cidades
#   (0, 1, 2, ...).
# - rng: gerador de números aleatórios, para os estados iniciais serem repetíveis.
#
# gerar_estado_inicial()
# Devolve um percurso aleatório (uma permutação das cidades). É usado nos reinícios
# do Hill-Climbing com reinício aleatório.
#
# distancia(estado)
# Calcula a distância euclidiana total do circuito fechado dado por estado.
#
# avaliar(estado)
# Devolve o negativo da distância total (transforma a minimização da distância
# numa maximização).
#
# sucessores(estado)
# Gera os estados vizinhos com o operador 2-opt: inverte cada sub-sequência do
# percurso entre dois índices (a cidade na posição 0 mantém-se). Para N cidades dá
# (N - 2) x (N - 1) / 2 sucessores, ou seja, 36 com 10 cidades.
#
# mostrar(estado, iteracao=None, T=None)
# Escreve o percurso, a distância e, se existirem, a iteração e a temperatura T.
#
# Nota: o problema não tem solucao() própria; usa a da base (sempre False), porque
# não se conhece à partida o circuito óptimo.
###################################################################################
# Fontes:
#    MORGADO, Luis, Raciocínio automático - Parte 4.pdf, ISEL 2026
#    MORGADO, Luis, Raciocínio automático - Parte 5.pdf, ISEL 2026
#    Claude: Debugging
###################################################################################

import math
from problemas.problema import Problema


class ProblemaCaixeiroViajante(Problema):

    def __init__(self, cidades, estado_inicial=None, rng=None):
        self.cidades = cidades
        inicial = (
            tuple(estado_inicial)
            if estado_inicial is not None
            else tuple(range(len(cidades)))
        )
        super().__init__(inicial, rng=rng)

    def gerar_estado_inicial(self):
        estado = list(range(len(self.cidades)))
        self.rng.shuffle(estado)
        return tuple(estado)

    def distancia(self, estado):
        distancia_total = 0.0
        n = len(estado)
        for i in range(n):
            pos_a = self.cidades[estado[i]][1]
            pos_b = self.cidades[estado[(i + 1) % n]][1]
            distancia_total += math.hypot(pos_a[0] - pos_b[0], pos_a[1] - pos_b[1])
        return distancia_total

    def avaliar(self, estado):
        return -self.distancia(estado)

    def sucessores(self, estado):
        vizinhos = []
        for inicio in range(1, len(estado) - 1):
            for fim in range(inicio + 1, len(estado)):
                sucessor = (
                    estado[:inicio]
                    + tuple(reversed(estado[inicio:fim + 1]))
                    + estado[fim + 1:]
                )
                vizinhos.append(sucessor)
        return vizinhos

    def mostrar(self, estado, iteracao=None, T=None):
        nomes_rota = [self.cidades[idx][0] for idx in estado]
        nomes_rota.append(nomes_rota[0])
        prefixo = f"Iteração {iteracao:4d} | " if iteracao is not None else ""
        sufixo = f" | T: {T:.4f}" if T is not None else ""
        print(
            f"{prefixo}rota: {' -> '.join(nomes_rota)} "
            f"| distância: {self.distancia(estado):.3f}{sufixo}"
        )