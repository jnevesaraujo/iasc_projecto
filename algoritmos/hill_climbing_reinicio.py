###################################################################################
##  Classe HillClimbingReinicioAleatorio
###################################################################################
# Estende o HillClimbing com reinícios aleatórios: repete a procura sôfrega a partir
# de estados iniciais diferentes e guarda a melhor solução encontrada. Assim
# contorna a principal limitação do Hill-Climbing, que é ficar preso num máximo
# local, ao explorar várias regiões do espaço de estados.
# A procura pára mal se encontrar uma solução ou quando se esgotam os reinícios.
#
###################################################################################
# __init__
# - problema: fornece estado_inicial, gerar_estado_inicial(), sucessores(estado),
#   avaliar(estado) e solucao(estado).
# - num_reinicios: número de reinícios a fazer depois da primeira procura, que
#   parte do estado_inicial do problema (no total, num_reinicios + 1 procuras).
# - melhor_estado, melhor_valor: melhor estado encontrado e o seu valor.
# - iteracoes: soma das iterações de todas as procuras realizadas.
#
# resolver(mostrar=False)
# Devolve o melhor estado encontrado (o valor fica em melhor_valor). Em cada
# reinício chama o resolver do HillClimbing com um novo estado inicial, vindo de
# problema.gerar_estado_inicial(). Com mostrar=True, escreve o número do reinício
# e os passos de cada procura.
###################################################################################
# Fontes:
#   MORGADO, Luis; Raciocínio automático - Parte 4.pdf, ISEL 2026
#   Claude: Debugging
###################################################################################

from algoritmos.hill_climbing import HillClimbing


class HillClimbingReinicioAleatorio(HillClimbing):
    def __init__(self, problema, num_reinicios):
        super().__init__(problema)
        self.num_reinicios = num_reinicios
        self.melhor_estado = None
        self.melhor_valor = None

    def resolver(self, mostrar=False):
        """
        1. function random_restart_hill_climbing(problema, max_reinicios)
            3. melhor_estado = none
            4. valor_melhor_estado = -∞
            5. for reinicio = 1 to max_reinicios:
            6. estado = hill_climbing(problema)
            7. if problema.solucao(estado):
                8. melhor_estado = estado
                9. break
            10. else:
                11. valor_estado = problema.avaliar(estado)
            12. if valor_estado > valor_melhor_estado:
                13. melhor_estado = estado
                14. valor_melhor_estado = valor_estado
            15. return melhor_estado
        """
        self.melhor_estado = None
        self.melhor_valor = float("-inf")
        total_iteracoes = 0

        for reinicio in range(self.num_reinicios + 1):
            if reinicio == 0:
                estado_inicial = self.problema.estado_inicial
            else:
                estado_inicial = self.problema.gerar_estado_inicial()

            if mostrar:
                print(f"--- Reinício {reinicio + 1}/{self.num_reinicios + 1} ---")

            estado = super().resolver(mostrar, estado_inicial)
            total_iteracoes += self.iteracoes
            valor_estado = self.problema.avaliar(estado)

            if self.problema.solucao(estado):
                self.melhor_estado = estado
                self.melhor_valor = valor_estado
                break
            elif valor_estado > self.melhor_valor:
                self.melhor_estado = estado
                self.melhor_valor = valor_estado

        self.iteracoes = total_iteracoes
        return self.melhor_estado