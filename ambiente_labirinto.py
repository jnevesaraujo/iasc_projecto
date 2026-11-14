###################################################################################
## Classe Labirinto
###################################################################################
# Ambiente da aplicação: um robot que navega num labirinto definido por um mapa de
# texto. Corresponde ao "Ambiente" da aprendizagem por reforço: recebe a acção a do
# agente e devolve o novo estado s' e a recompensa r. Segue o formato que os
# algoritmos da biblioteca esperam: iniciar() e executar(a).
###################################################################################
# Mapa
# - P: partida do robot        
# - O: objectivo (único estado terminal)
# - ▧: parede                  
# - 🕱: armadilha          
# - . : chão livre
#
# Estado: (linha, coluna).
# ACCOES: cima, baixo, esq, dir, as mesmas em todos os estados.
#
# Recompensas
# - cada passo custa -1, por isso o robot prefere os caminhos mais curtos;
# - uma armadilha custa -50 e devolve o robot à partida, sem terminar o episódio;
# - chegar ao objectivo dá +10 e termina o episódio.
# São estas perdas grandes que permitem ver a diferença entre a aprendizagem
# On-Policy (SARSA, política mais robusta em relação a perdas) e Off-Policy
# (Q-Learning, política óptima).
#
# __init__(mapa)
# Guarda o mapa, procura nele a partida (P) e o objectivo (O) e prepara a lista
# retornos, onde fica a soma das recompensas de cada episódio.
#
# iniciar()
# Coloca o robot na partida e devolve o estado inicial.
#
# executar(a)
# Move o robot na direcção a; contra uma parede ou fora do mapa fica no sítio.
# Devolve (s_seguinte, r, final), com final = True ao chegar ao objectivo, e é
# nesse momento que regista o retorno do episódio.
###################################################################################
# Fontes:
#   MORGADO, Luis; Aprendizagem por reforço - Parte 1.pdf, ISEL 2026
#   MORGADO, Luis; Aprendizagem por reforço - Parte 3.pdf, ISEL 2026
#   Claude: Debugging
###################################################################################

class Labirinto:
    MOVIMENTOS = {"cima": (-1, 0), "baixo": (1, 0), "esq": (0, -1), "dir": (0, 1)}
    ACCOES = list(MOVIMENTOS)
    ARMADILHA = -50

    def __init__(self, mapa):
        self.mapa = mapa
        self.retornos = []  # soma das recompensas de cada episódio
        for l, linha in enumerate(mapa):
            for c, simbolo in enumerate(linha):
                if simbolo == "P":      # Partida
                    self.inicio = (l, c)
                elif simbolo == "O":    # Objectivo
                    self.objectivo = (l, c)

    def iniciar(self):
        self.estado = self.inicio
        self.total = 0
        return self.estado

    def executar(self, a):
        dl, dc = self.MOVIMENTOS[a]
        linha, coluna = self.estado[0] + dl, self.estado[1] + dc
        r = -1

        dentro = 0 <= linha < len(self.mapa) and 0 <= coluna < len(self.mapa[0])
        if dentro and self.mapa[linha][coluna] != "▧":  # contra uma parede, fica no sítio
            self.estado = (linha, coluna)

        if self.mapa[self.estado[0]][self.estado[1]] == "🕱":
            r, self.estado = self.ARMADILHA, self.inicio

        final = self.estado == self.objectivo
        if final:
            r = 10

        self.total += r
        if final:
            self.retornos.append(self.total)
        return self.estado, r, final
