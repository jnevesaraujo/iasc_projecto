###################################################################################
## Classe ProblemaRainhas
###################################################################################
# Problema das N-rainhas: dispor N rainhas num tabuleiro NxN sem que se ataquem.
# Tem a mesma interface do Problema (estado_inicial, sucessores, avaliar).
#
# Estado: tuplo com uma rainha por coluna, em que estado[c] é a linha da rainha da
# coluna c. Assim não há conflitos nas colunas e o espaço de estados é menor.
# É um tuplo para ser imutável e poder servir de chave.
#
###################################################################################
# __init__
# - n: tamanho do tabuleiro (por omissão, 8).
# - estado_inicial: configuração de partida; se não for dada, é aleatória.
# - rng: gerador de números aleatórios, para o estado inicial ser repetível.
#
# conflitos(estado)
# Conta os pares de rainhas que se atacam (mesma linha ou mesma diagonal).
#
# avaliar(estado)
# Devolve -conflitos: quanto menor o número de conflitos, maior o valor.
#
# sucessores(estado)
# Todos os estados obtidos mudando uma rainha para outra linha da sua coluna,
# ou seja, N x (N - 1) sucessores.
#
# solucao(estado)
# Verdadeiro se não houver conflitos.
#
# mostrar(estado)
# Escreve no terminal a sequência de posições, os conflitos e o tabuleiro.
###################################################################################
# Fontes:
#   MORGADO, Luis; Raciocínio automático - Parte 4.pdf, ISEL 2026
#   Claude: Debugging
###################################################################################

import random

from problema import Problema


class ProblemaRainhas(Problema):
    """
    Problema das N-rainhas: dispor N rainhas num tabuleiro NxN sem ataques.
    
    """

    def __init__(self, n=8, estado_inicial=None, rng=None):
        self.n = n
        super().__init__(estado_inicial, rng=rng)
        if self.estado_inicial is None:
            self.estado_inicial = self.gerar_estado_inicial()

    def gerar_estado_inicial(self):
        return tuple(self.rng.randrange(self.n) for _ in range(self.n))

    def conflitos(self, estado):
        total = 0
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if estado[i] == estado[j] or abs(estado[i] - estado[j]) == j - i:
                    total += 1
        return total

    def avaliar(self, estado):
        return -self.conflitos(estado)

    def sucessores(self, estado):
        return [
            estado[:c] + (linha,) + estado[c + 1:]
            for c in range(self.n)
            for linha in range(self.n)
            if linha != estado[c]
        ]

    def solucao(self, estado):
        return self.conflitos(estado) == 0

    def mostrar(self, estado, iteracao=None, T=None):
        prefixo = f"Iteração {iteracao:4d} | " if iteracao is not None else ""
        sufixo = f" | T: {T:.4f}" if T is not None else ""
        print(f"{prefixo}posições: {list(estado)} | conflitos: {self.conflitos(estado)}{sufixo}")
        for linha in range(self.n):
            print(" ".join("♛" if estado[c] == linha else "·" for c in range(self.n)))
        print()
        print(f"posições: {list(estado)}   conflitos: {self.conflitos(estado)}")
        for linha in range(self.n):
            print(" ".join("♛" if estado[c] == linha else "·" for c in range(self.n)))
        print()