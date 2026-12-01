###################################################################################
## Classe HillClimbingEstocastico
###################################################################################
# Variante do Hill-Climbing que escolhe ao acaso apenas um sucessor por iteração.
# Avança se esse sucessor melhorar o valor do estado actual; caso contrário, pára.
#
###################################################################################
# __init__
# - problema: fornece estado_inicial, sucessores(estado) e avaliar(estado).
# - rng: gerador de números aleatórios (random number generator). Por omissão usa o
#   módulo random; para testes repetíveis passa-se uma semente.
#
# resolver(mostrar=False)
# Em cada iteração escolhe e avalia um sucessor ao acaso. Se não existir sucessor
# ou se o escolhido não melhorar, devolve o estado actual.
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
                6. if sucessores is empty:
                    8. break
                9. else:
                    10. sucessor = escolher_aleatorio(sucessores)
                    11. if problema.avaliar(sucessor) <= valor_estado: break
                    12. estado = sucessor
                    13. valor_estado = problema.avaliar(estado)
            12. return estado
        """
        self.iteracoes = 0
        estado = self.problema.estado_inicial
        valor_estado = self.problema.avaliar(estado)
        
        if mostrar:
            self.problema.mostrar(estado)

        while True:
            self.iteracoes += 1
            sucessores = self.problema.sucessores(estado)
            if not sucessores:
                return estado

            sucessor = self.rng.choice(sucessores)
            valor_sucessor = self.problema.avaliar(sucessor)
            if valor_sucessor <= valor_estado:
                return estado

            estado = sucessor
            valor_estado = valor_sucessor
            
            if mostrar:
                self.problema.mostrar(estado)