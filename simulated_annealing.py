###################################################################################
##  Classe SimulatedAnnealing
###################################################################################
# A classe SimulatedAnnealing (Arrefecimento/Têmpera Simulada) implementa uma
# meta-heurística estocástica de procura local orientada para a optimização.
# O algoritmo é inspirado no processo físico de recozimento de metais, no qual
# a flexibilidade para aceitar transições desfavoráveis (estados de menor valor)
# é regulada dinamicamente por uma função de escalonamento da temperatura f_T(t).
# Ao contrário do algoritmo Hill-Climbing sôfrego, a probabilidade de aceitação
# de soluções piores e^(ΔE / T) permite escapar a máximos locais. À medida que a
# temperatura T diminui com o tempo t, a procura restringe-se progressivamente,
# convergindo para um comportamento sôfrego no limite.
###################################################################################
# __init__
# Problema (problema): Instância de ProblemaOptimizacao contendo o estado inicial
# e a definição do espaço de estados (métodos sucessores, avaliar e solucao).
#
# Escalonamento de Temperatura (fT): Função f_T(t) que mapeia o instante de tempo t
# na temperatura actual T, determinando o ritmo de arrefecimento da procura.
#
# Limite de Iterações (tmax): Número máximo de iterações permitidas para a
# execução do algoritmo de optimização.
#
# resolver()
# Executa a procura por arrefecimento simulado ao longo de tmax iterações:
#
# 1. Inicialização:
# - Obtém o estado inicial do problema e calcula a sua avaliação inicial:
#   valor_estado = problema.avaliar(estado).
#
# 2. Ciclo de Arrefecimento e Transição Estocástica:
# - Em cada iteração t (de 0 a tmax), calcula a temperatura T = fT(t).
# - Selecciona aleatoriamente um sucessor do conjunto de vizinhos gerados por
#   problema.sucessores(estado).
# - Se o sucessor satisfizer a condição de solução óptima problema.solucao(sucessor),
#   o estado actual é actualizado para esse sucessor e o ciclo é interrompido.
# - Calcula a variação da função de avaliação ΔE = valor_sucessor - valor_estado.
# - Se ΔE > 0 (o sucessor é melhor), a transição é aceite.
# - Se ΔE <= 0 (o sucessor é pior), a transição é aceite estocasticamente caso um
#   valor aleatório uniforme em [0, 1) seja inferior a exp(ΔE / T).
###################################################################################
# Fontes: Raciocínio automático - Parte 5.pdf, Racionalidade limitada - Parte 1.pdf
###################################################################################

from math import exp
from random import choice, random

class SimulatedAnnealing:
    def __init__(self, problema, fT, tmax):
        self.problema = problema
        self.fT = fT
        self.tmax = tmax
        self.iteracoes = 0

    def resolver(self, mostrar=False):
        """
        1. function simulated_annealing(problema, fT, tmax)
        2.    estado = problema.estado_inicial
        3.    valor_estado = problema.avaliar(estado)
        4.    for t = 0 to tmax:
        5.        T = fT(t)
        6.        sucessores = problema.sucessores(estado)
        7.        sucessor = random.choice(sucessores)
        8.        if problema.solucao(sucessor):
        9.            estado = sucessor
        10.           break
        11.       valor_sucessor = problema.avaliar(sucessor)
        12.       ΔE = valor_sucessor - valor_estado
        13.       if ΔE > 0 or random() < e^(ΔE/T):
        14.           estado = sucessor
        15.           valor_estado = valor_sucessor
        16.   return estado
        """
        estado = self.problema.estado_inicial
        valor_estado = self.problema.avaliar(estado)
        self.iteracoes = 0

        for t in range(self.tmax):
            T = self.fT(t)
            self.iteracoes = t + 1
            sucessores = self.problema.sucessores(estado)
            if not sucessores:
                break

            sucessor = choice(sucessores)

            if hasattr(self.problema, "solucao") and self.problema.solucao(sucessor):
                estado = sucessor
                break

            valor_sucessor = self.problema.avaliar(sucessor)
            delta_E = valor_sucessor - valor_estado

            if delta_E > 0 or random() < exp(delta_E / T):
                estado = sucessor
                valor_estado = valor_sucessor

        if mostrar:
            self.problema.mostrar(estado)

        return estado