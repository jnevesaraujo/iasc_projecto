###################################################################################
## Classe HillClimbingEstocastico
###################################################################################
# Variante do Hill-Climbing em que, em vez de escolher sempre o melhor sucessor,
# se escolhe ao acaso um dos sucessores que melhoram o valor do estado actual.
# Pára quando nenhum sucessor melhora. Converge mais devagar que o Hill-Climbing
# normal, mas, consoante a forma do espaço de estados, pode encontrar melhores
# soluções, porque não segue sempre o mesmo caminho.
#
###################################################################################
# __init__
# - problema: fornece estado_inicial, sucessores(estado) e avaliar(estado).
# - rng: gerador de números aleatórios (random number generator). Por omissão usa o
#   módulo random; para testes repetíveis passa-se uma semente.
#
# resolver(mostrar=False)
# Em cada iteração guarda os sucessores com valor superior ao do estado actual e
# escolhe um ao acaso (todos com a mesma probabilidade). Cada sucessor
# é avaliado uma só vez. Se não houver nenhum melhor, devolve o estado actual.
###################################################################################
# Fontes:
#   MORGADO, Luis; Raciocínio automático - Parte 4.pdf, ISEL 2026
#   Claude: Debugging
###################################################################################

import random

class HillClimbingEstocastico:
    def __init__(self, problema, rng=None):
        self.problema = problema
        self.rng = rng if rng is not None else random
        self.iteracoes = 0

    def resolver(self, mostrar=False):
        """
        1. function hill_climbing_estocastico(problema): Estado
            2. estado = problema.estado_inicial
            3. valor_estado = problema.avaliar(estado)
            4. while true:
                5. sucessores = problema.sucessores(estado)
                6. melhores = [s for s in sucessores if problema.avaliar(s) > valor_estado]
                7. if melhores is empty:
                    8. break
                9. else:
                    10. estado = escolher_aleatorio(melhores)
                    11. valor_estado = problema.avaliar(estado)
            12. return estado
        """
        self.iteracoes = 0
        estado = self.problema.estado_inicial
        valor_estado = self.problema.avaliar(estado)
        
        if mostrar:
            self.problema.mostrar(estado)

        while True:
            self.iteracoes += 1
            melhores = []
            for sucessor in self.problema.sucessores(estado):
                valor = self.problema.avaliar(sucessor)
                if valor > valor_estado:
                    melhores.append((valor, sucessor))

            if not melhores:
                return estado

            valor_estado, estado = self.rng.choice(melhores)
            
            if mostrar:
                self.problema.mostrar(estado)