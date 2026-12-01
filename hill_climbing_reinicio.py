###################################################################################
##  Classe HillClimbingReinicioAleatorio
###################################################################################
# A classe HillClimbingReinicioAleatorio estende o algoritmo de procura local sôfrega
# (HillClimbing) ao executar múltiplos reinícios a partir de estados iniciais
# gerados aleatoriamente.
# Esta meta-heurística permite contornar a principal limitação da procura local sôfrega
# — a retenção em máximos locais ou platôs sub-óptimos —, explorando diferentes
# regiões do espaço de estados e mantendo o registo da melhor solução global e do
# respetivo valor encontrados ao longo de todas as iterações de reinício.
###################################################################################
# __init__
# - problema: Instância do problema de optimização contendo a definição do espaço
#   de estados e a função de avaliação.
# - num_reinicios: Número de reinícios estocásticos adicionais a realizar após a
#   execução inicial.
# - gerar_estado_inicial: Função ou método opcional responsável por gerar novos
#   estados iniciais aleatórios. Se omitido, é tentada a consulta do método
#   gerar_estado_inicial no próprio problema ou efetuado um baralhamento estocástico.
# - melhor_estado: Registo da melhor configuração de estado encontrada.
# - melhor_valor: Registo do maior valor da função objectivo alcançado.
#
# resolver()
# Executa a procura local com reinício aleatório ao longo de (num_reinicios + 1) tentativas:
#
# 1. Inicialização:
# - Reinicia o contador de iterações e limpa os registos do melhor estado e valor.
#
# 2. Ciclo de Reinícios:
# - No primeiro passo (reinicio = 0), utiliza o estado_inicial original do problema.
# - Nos passos subsequentes, gera um novo estado inicial aleatório através de
#   gerar_estado_inicial() ou baralhando estocasticamente a sequência do estado inicial.
#
# 3. Procura Local Sôfrega por Passo:
# - Para cada estado inicial, realiza uma subida de encosta examinando o conjunto
#   de sucessores e transitando iterativamente para o vizinho com maior avaliação.
# - A subida interrompe-se ao alcançar um máximo local (quando nenhum sucessor
#   melhora o valor actual ou quando não existem sucessores).
#
# 4. Actualização do Registo Global:
# - Compara o valor obtido no máximo local do reinício actual com o melhor_valor registado.
# - Se o valor for superior (ou na primeira iteração), actualiza melhor_estado e melhor_valor.
# - Devolve a tupla (melhor_estado, melhor_valor) após concluir todos os reinícios.
###################################################################################
# Fontes:
#   MORGADO, Luis; Raciocínio automático - Parte 4.pdf, ISEL 2026
#   MORGADO, Luis; Raciocínio automático - Parte 5.pdf, ISEL 2026
#   Claude: Debugging
###################################################################################

import random

from hill_climbing import HillClimbing


class HillClimbingReinicioAleatorio(HillClimbing):
    def __init__(self, problema, num_reinicios, gerar_estado_inicial=None):
        super().__init__(problema)
        self.num_reinicios = num_reinicios
        self.gerar_estado_inicial = (
            gerar_estado_inicial
            if gerar_estado_inicial is not None
            else getattr(problema, "gerar_estado_inicial", None)
        )
        self.melhor_estado = None
        self.melhor_valor = None

    def resolver(self, mostrar=False):
        """
        1. function hill_climbing_reinicio(problema, num_reinicios)
            2. melhor_estado = None
            3. melhor_valor = -inf
            4. for reinicio = 0 to num_reinicios
                5. estado = estado_inicial(reinicio)
                6. valor_estado = problema.avaliar(estado)
                7. while true:
                    8. sucessores = problema.sucessores(estado)
                    9. novo_estado = max(sucessores, key=problema.avaliar)
                    10. valor_novo_estado = problema.avaliar(novo_estado)
                    11. if novo_estado is None or valor_novo_estado <= valor_estado:
                        12. break
                    13. estado = novo_estado
                    14. valor_estado = valor_novo_estado
                15. if valor_estado > melhor_valor:
                    16. melhor_estado = estado
                    17. melhor_valor = valor_estado
            18. return melhor_estado, melhor_valor
        """
        self.iteracoes = 0
        self.melhor_estado = None
        self.melhor_valor = None
        estado_inicial = self.problema.estado_inicial

        for reinicio in range(self.num_reinicios + 1):
            if reinicio == 0:
                estado = estado_inicial
            elif self.gerar_estado_inicial is not None:
                estado = self.gerar_estado_inicial()
            else:
                estado = list(estado_inicial)
                random.shuffle(estado)

            valor_estado = self.problema.avaliar(estado)
            if mostrar:
                print(f"--- Reinício {reinicio + 1}/{self.num_reinicios + 1} ---")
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

            if (self.melhor_valor is None
                    or valor_estado > self.melhor_valor):
                self.melhor_estado = estado
                self.melhor_valor = valor_estado

        return self.melhor_estado, self.melhor_valor
