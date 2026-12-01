###################################################################################
## Classe HillClimbingUmSucessor
###################################################################################
# Variante do Hill-Climbing estocástico para quando cada estado tem muitos
# sucessores. Em vez de avaliar todos, vai experimentando sucessores por ordem
# aleatória e avança para o primeiro que melhore o valor do estado actual.
# Pára quando nenhum sucessor melhora, ou seja, num máximo (que pode ser só local).
# Não é completo nem óptimo, mas em cada passo costuma avaliar bem menos sucessores
# do que o Hill-Climbing normal.
#
###################################################################################
# __init__
# - problema: fornece estado_inicial, sucessores(estado) e avaliar(estado).
# - rng: gerador de números aleatórios (random number generator). Por omissão usa o
#   módulo random; para testes repetíveis passa-se random.Random(semente).
#
# resolver(mostrar=False)
# Devolve o estado onde a procura parou. Em cada iteração baralha uma cópia da lista
# de sucessores e avalia-os por essa ordem até encontrar um com valor superior ao do
# estado actual. Se nenhum melhorar, ou se não houver sucessores, devolve o estado
# actual. Com mostrar=True, escreve o estado inicial e cada passo.
#
# Diferença em relação ao slide: o slide gera sucessores aleatórios até um melhorar,
# o que num máximo local nunca terminaria. Ao baralhar a lista cada sucessor é
# testado uma só vez e a procura termina sempre.
###################################################################################
# Fontes:
#   MORGADO, Luis; Raciocínio automático - Parte 4.pdf, ISEL 2026
#   Claude: Debugging
###################################################################################

import random


class HillClimbingUmSucessor:
    def __init__(self, problema, rng=None):
        self.problema = problema
        self.rng = rng if rng is not None else random
        self.iteracoes = 0

    def resolver(self, mostrar=False):
        """
        1. function hill_climbing_um_sucessor(problema): Estado
            2. estado = problema.estado_inicial
            3. valor_estado = problema.avaliar(estado)
            4. while true:
                5. sucessores = problema.sucessores(estado)
                6. novo_estado = none
                7. for sucessor in baralhar(sucessores):
                    8. valor_sucessor = problema.avaliar(sucessor)
                    9. if valor_sucessor > valor_estado:
                        10. novo_estado = sucessor
                        11. valor_novo_estado = valor_sucessor
                        12. break
                13. if novo_estado is none:
                    14. break
                15. estado = novo_estado
                16. valor_estado = valor_novo_estado
            17. return estado
        """
        self.iteracoes = 0
        estado = self.problema.estado_inicial
        valor_estado = self.problema.avaliar(estado)

        if mostrar:
            self.problema.mostrar(estado)

        while True:
            self.iteracoes += 1
            sucessores = list(self.problema.sucessores(estado))
            self.rng.shuffle(sucessores)

            novo_estado = None
            for sucessor in sucessores:
                valor_sucessor = self.problema.avaliar(sucessor)
                if valor_sucessor > valor_estado:
                    novo_estado = sucessor
                    valor_novo_estado = valor_sucessor
                    break

            if novo_estado is None:
                return estado

            estado = novo_estado
            valor_estado = valor_novo_estado

            if mostrar:
                self.problema.mostrar(estado)