###################################################################################
## Classe HillClimbing
###################################################################################
# Procura local sôfrega: parte do estado inicial e, a cada passo, troca o estado
# actual pelo melhor dos seus sucessores. Pára quando nenhum sucessor melhora o
# valor do estado actual, ou seja, quando chega a um máximo (que pode ser só local).
# Não é completo nem óptimo, mas ocupa pouca memória e é rápido.
#
###################################################################################
# __init__
# - problema: fornece estado_inicial, sucessores(estado) e avaliar(estado).
#
# resolver(mostrar=False, estado_inicial=None)
# Devolve o estado onde a procura parou. Se estado_inicial for dado, parte dele em
# vez do estado_inicial do problema (usado pelo reinício aleatório).
# possui duas diferenças em relação ao pseudo-código:
# - o valor de partida é o do estado inicial, e não -inf. Com -inf o primeiro passo
#   aceitava sempre o melhor sucessor, mesmo sendo pior do que o estado inicial;
# - se o estado não tiver sucessores a procura pára (max de uma lista vazia dá erro).
###################################################################################
# Fontes:
#   MORGADO, Luis; Raciocínio automático - Parte 4.pdf, ISEL 2026
#   Claude: Debugging
###################################################################################

class HillClimbing:
    def __init__(self, problema):
        self.problema = problema
        self.iteracoes = 0

    def resolver(self, mostrar=False, estado_inicial=None):
        """
        1. function hill_climbing(problema): Estado
            2. estado = problema.estado_inicial
            3. valor_estado = -inf
            4. while true:
                5. sucessores = problema.sucessores(estado)
                6. novo_estado = max(sucessores, key=problema.avaliar)
                7. valor_novo_estado = problema.avaliar(novo_estado)
                8. if novo_estado is None or valor_novo_estado <= valor_estado:
                    9. break
                10. else:
                    11. estado = novo_estado
                    12. valor_estado = valor_novo_estado
            13. return estado
        """
        self.iteracoes = 0
        estado = estado_inicial if estado_inicial is not None else self.problema.estado_inicial
        valor_estado = self.problema.avaliar(estado)
        
        if mostrar:
            self.problema.mostrar(estado)

        while True:
            self.iteracoes += 1
            sucessores = self.problema.sucessores(estado)
            if not sucessores:
                break

            novo_estado = max(sucessores, key=self.problema.avaliar)
            valor_novo_estado = self.problema.avaliar(novo_estado)

            if valor_novo_estado <= valor_estado:
                break

            estado = novo_estado
            valor_estado = valor_novo_estado
            if mostrar:
                self.problema.mostrar(estado)

        return estado