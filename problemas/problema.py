###################################################################################
## Classe Problema
###################################################################################
# Interface de qualquer problema de procura local / optimização. 
#
###################################################################################
# __init__
# - estado_inicial: estado onde a procura começa.
# - rng: gerador de números aleatórios (por omissão, o módulo random).
#
# gerar_estado_inicial()
# Devolve um estado inicial. Na base devolve o estado_inicial; os problemas com
# estados aleatórios redefinem-no (usado no reinício aleatório).
#
# avaliar(estado)
# Devolve o valor do estado (função objectivo).
#
# sucessores(estado)
# Devolve a lista de estados vizinhos. Cada problema tem de a redefinir.
#
# solucao(estado)
# Verdadeiro se o estado for uma solução. Na base devolve sempre False, o que
# significa "não se conhece um objectivo" (caso do caixeiro viajante).
#
# mostrar(estado, iteracao=None, T=None)
# Escreve o estado e o seu valor; com iteracao e T acrescenta-os à linha (T é a
# temperatura do Simulated Annealing).
###################################################################################
# Fontes:
#   MORGADO, Luis; Raciocínio automático - Parte 4.pdf, ISEL 2026
#   MORGADO, Luis; Raciocínio automático - Parte 5.pdf, ISEL 2026
#   Claude: Debugging
###################################################################################

import random


class Problema:
    """Contrato base para problemas de procura local e otimização."""

    def __init__(self, estado_inicial=None, rng=None):
        self.rng = rng if rng is not None else random
        self.estado_inicial = estado_inicial

    def gerar_estado_inicial(self):
        return self.estado_inicial

    def avaliar(self, estado):
        raise NotImplementedError

    def sucessores(self, estado):
        raise NotImplementedError

    def solucao(self, estado):
        return False

    def mostrar(self, estado, iteracao=None, T=None):
        prefixo = f"Iteração {iteracao:4d} | " if iteracao is not None else ""
        sufixo = f" | T: {T:.4f}" if T is not None else ""
        print(f"{prefixo}estado: {estado} | valor: {self.avaliar(estado):.3f}{sufixo}")