###################################################################################
## Classe Problema
###################################################################################
# Problema de procura local definido por um grafo explícito: cada estado tem um
# valor e uma lista de sucessores. 
#
# Nota: classe modificada para ser utilizada como interface por ambos os problemas
#
###################################################################################
# __init__
# - estado_inicial: estado onde a procura começa.
# - valores: dicionário estado -> valor 
# - sucessores: dicionário estado -> lista de estados vizinhos.
#
# avaliar(estado)
# Devolve o valor do estado (função objectivo).
#
# sucessores(estado)
# Devolve os vizinhos do estado; se não tiver nenhum, devolve uma lista vazia.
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