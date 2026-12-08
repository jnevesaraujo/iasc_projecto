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
#
###################################################################################
# __init__
# - problema: instância de Problema, que fornece estado_inicial, sucessores(estado),
#   avaliar(estado), solucao(estado) e mostrar(estado, iteracao, T).
# - fT: função de escalonamento fT(t) que dá a temperatura T no instante t.
# - tmax: número máximo de iterações.
# - rng: gerador de números aleatórios (random number generator). Por omissão usa o
#   módulo random; para testes repetíveis passa-se random.Random(semente).
# - iteracoes: número de iterações realmente executadas (fica guardado depois de
#   resolver()).
#
# resolver(mostrar=False)
# Devolve o estado em que a procura termina (não necessariamente o melhor que
# visitou). Com mostrar=True, escreve o estado inicial e, depois, cada transição
# aceite, com o número da iteração e a temperatura T.
#
# 1. Inicialização:
# - Obtém o estado inicial do problema e calcula a sua avaliação inicial:
#   valor_estado = problema.avaliar(estado).
#
# 2. Ciclo de Arrefecimento e Transição Estocástica:
# - Em cada iteração t (de 0 a tmax - 1), calcula a temperatura T = fT(t).
# - Selecciona aleatoriamente um sucessor do conjunto de vizinhos gerados por
#   problema.sucessores(estado).
# - Se o sucessor for uma solução (problema.solucao(sucessor)), o estado actual
#   passa a ser esse sucessor e o ciclo é interrompido.
# - Calcula a variação da função de avaliação ΔE = valor_sucessor - valor_estado.
# - Se ΔE > 0 (o sucessor é melhor), a transição é aceite.
# - Se ΔE <= 0 (o sucessor é pior), a transição é aceite estocasticamente caso um
#   valor aleatório uniforme em [0, 1) seja inferior a exp(ΔE / T).
#
###################################################################################
# Fontes:
#    MORGADO, Luis, Raciocínio automático - Parte 5.pdf, ISEL 2026
#    Claude: Debugging
###################################################################################

import random
from math import exp


class SimulatedAnnealing:
    def __init__(self, problema, fT, tmax, rng=None):
        self.problema = problema
        self.fT = fT
        self.tmax = tmax
        self.rng = rng if rng is not None else random
        self.iteracoes = 0

    def resolver(self, mostrar=False):
        """
        1. function simulated_annealing(problema, fT, tmax)
            2. estado = problema.estado_inicial
            3. valor_estado = problema.avaliar(estado)
            4. for t = 0 to tmax:
            5. T = fT(t)
            6. sucessores = problema.sucessores(estado)
            7. sucessor = random.choice(sucessores)
            8. if problema.solucao(sucessor):
                9. estado = sucessor
                10. break
            11. valor_sucessor = problema.avaliar(sucessor)
            12. ΔE = valor_sucessor - valor_estado
            13. if ΔE > 0 or random() < 𝑒Δ𝐸Τ𝑇:
                14. estado = sucessor
                15. valor_estado = valor_sucessor
            16. return estado
        """
        self.iteracoes = 0
        estado = self.problema.estado_inicial
        valor_estado = self.problema.avaliar(estado)

        if mostrar:
            self.problema.mostrar(estado)

        for t in range(self.tmax):
            self.iteracoes = t + 1
            T = self.fT(t)

            sucessores = self.problema.sucessores(estado)
            if not sucessores:
                break

            sucessor = self.rng.choice(sucessores)

            if self.problema.solucao(sucessor):
                estado = sucessor
                if mostrar:
                    self.problema.mostrar(estado, iteracao=t, T=T)
                break

            valor_sucessor = self.problema.avaliar(sucessor)
            delta_E = valor_sucessor - valor_estado

            if delta_E > 0 or self.rng.random() < exp(delta_E / T):
                estado = sucessor
                valor_estado = valor_sucessor
                if mostrar:
                    self.problema.mostrar(estado, iteracao=t, T=T)

        return estado