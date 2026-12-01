###################################################################################
##  Classe ProblemaCaixeiroViajante
###################################################################################
# A classe ProblemaCaixeiroViajante especifica o Problema do Caixeiro-Viajante (TSP)
# para dez cidades, derivando da classe base Problema.
# O objectivo consiste em encontrar o circuito fechado de menor distância total
# que visite cada cidade exactamente uma vez e regresse ao ponto de partida.
# A representação de cada estado é dada por uma permutação dos índices das 10 cidades.
# Como os algoritmos de procura local maximizam a função objectivo, a função avaliar()
# devolve o valor negativo da distância euclidiana total do circuito.
# Os estados vizinhos são gerados dinamicamente através do operador de vizinhança 2-opt
# (inversão de subsequências do percurso).
###################################################################################
# __init__
# - estado_inicial: Permutação inicial opcional das cidades. Se omitido, assume
#   a sequência por omissão [0, 1, ..., 9]. Invoca o construtor da classe base Problema.
# - rng: Gerador de números aleatórios (módulo random por omissão).
#
# gerar_estado_inicial()
# Gera e devolve uma nova permutação aleatória de cidades para suportar algoritmos
# com reinício aleatório (Random Restart).
#
# distancia()
# Calcula a distância euclidiana total percorrida no circuito fechado fornecido.
#
# avaliar()
# Devolve o negativo da distância total (para transformar a minimização da distância
# numa maximização da função de avaliação).
#
# sucessores()
# Gera a lista de estados vizinhos através do operador 2-opt (inverte todas as
# sub-sequências possíveis entre dois índices do percurso).
#
# mostrar_estado()
# Formata e imprime na consola o percurso actual, a distância, a iteração e,
# se disponível, a temperatura T (útil para acompanhamento do arrefecimento simulado).
#
###################################################################################
# Fontes: 
#    MORGADO, Luis, Raciocínio automático - Parte 4.pdf, ISEL 2026
#    MORGADO, Luis, Raciocínio automático - Parte 5.pdf, ISEL 2026
#    MORGADO, Luis, Racionalidade limitada - Parte 1.pdf, ISEL 2026
#    Claude: Debugging
###################################################################################

import math
import random

from problema import Problema

import math
from problema import Problema


class ProblemaCaixeiroViajante(Problema):
    """Otimiza um circuito fechado que visita uma vez cada uma de dez cidades."""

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

    def __init__(self, estado_inicial=None, rng=None):
        inicial = (
            tuple(estado_inicial)
            if estado_inicial is not None
            else tuple(range(len(self.CIDADES)))
        )
        super().__init__(inicial, rng=rng)

    def gerar_estado_inicial(self):
        estado = list(range(len(self.CIDADES)))
        self.rng.shuffle(estado)
        return tuple(estado)

    def distancia(self, estado):
        distancia_total = 0.0
        n = len(estado)
        for i in range(n):
            pos_a = self.CIDADES[estado[i]][1]
            pos_b = self.CIDADES[estado[(i + 1) % n]][1]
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
        nomes_rota = [self.CIDADES[idx][0] for idx in estado]
        nomes_rota.append(nomes_rota[0])
        prefixo = f"Iteração {iteracao:4d} | " if iteracao is not None else ""
        sufixo = f" | T: {T:.4f}" if T is not None else ""
        print(
            f"{prefixo}rota: {' -> '.join(nomes_rota)} "
            f"| distância: {self.distancia(estado):.3f}{sufixo}"
        )