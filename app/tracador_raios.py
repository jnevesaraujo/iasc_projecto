###################################################################################
## Classe TracadorRaios
###################################################################################
# Simula o som numa sala por traçado de raios: lança raios a partir da fonte, em
# ângulos fixos e igualmente espaçados, e segue-os de parede em parede. Em cada
# reflexão um raio perde a fracção de energia que o troço absorve. Sempre que um
# raio passa junto a um ouvinte, regista-se a hora de chegada e a energia que traz.
# Com essas chegadas calcula-se a curva de decaimento da energia e, a partir dela, o
# tempo de reverberação (T60: tempo que o som leva a cair 60 dB).
#
# Os ângulos são fixos (e não aleatórios) para que a mesma sala dê sempre o mesmo
# resultado. Se a avaliação variasse entre chamadas, as procuras comparavam ruído.
#
###################################################################################
# __init__
# - sala: Sala com a geometria, a fonte e os ouvintes.
# - num_raios: número de raios lançados.
# - velocidade_som: velocidade do som, em m/s.
# - limiar_energia: um raio deixa de ser seguido quando a sua energia cai para esta
#   fracção da inicial (1e-6 corresponde a -60 dB).
# - tempo_max: duração máxima da simulação, em segundos.
#
# tracar(absorcoes)
# Segue os raios e devolve, para cada ouvinte, dois vectores: as horas de chegada
# (s) e as energias. absorcoes tem o coeficiente de absorção (0 a 1) de cada troço.
# A energia de um raio não leva o factor 1/distância2: ao contar raios por zona, a
# densidade de raios já o inclui.
#
# curva_decaimento(tempos, energias)
# Devolve a curva de decaimento em dB, em passos de 1 ms. Cada ponto é a energia
# que ainda falta chegar a partir desse instante (integração para trás de Schroeder).
#
# tempo_reverberacao(absorcoes)
# Devolve o T60 de cada ouvinte, em segundos. Ajusta uma recta à curva entre -5 e
# -35 dB e extrapola-a até -60 dB. Se a curva não tiver pontos suficientes nesse
# intervalo, devolve tempo_max.
###################################################################################
# Fontes:
#   KROKSTAD, A.; STRØM, S.; SØRSDAL, S.; Calculating the acoustical room response 
#   by the use of a ray tracing technique, J. Sound Vib. 8(1), 1968
#   SCHROEDER, M. R.; New Method of Measuring Reverberation Time, JASA 37(3), 1965
#   Claude: Debugging
###################################################################################

import numpy as np


class TracadorRaios:
    def __init__(self, sala, num_raios=360, velocidade_som=343.0, limiar_energia=1e-6, tempo_max=3.0):
        self.sala = sala
        self.num_raios = num_raios
        self.velocidade_som = velocidade_som
        self.limiar_energia = limiar_energia
        self.tempo_max = tempo_max

        trocos = np.array(sala.trocos, dtype=float)
        self._inicio = trocos[:, 0:2]
        self._direcao = trocos[:, 2:4] - trocos[:, 0:2]
        comprimentos = np.hypot(self._direcao[:, 0], self._direcao[:, 1])
        self._normais = np.stack((-self._direcao[:, 1], self._direcao[:, 0]), axis=1) / comprimentos[:, None]

    def tracar(self, absorcoes):
        mantida = 1.0 - np.asarray(absorcoes, dtype=float)
        ouvintes = np.array(self.sala.ouvintes, dtype=float)
        raio_ouvinte = self.sala.raio_ouvinte
        n = self.num_raios

        # Raios: ângulos fixos, desfasados meio passo para nunca coincidirem com os eixos
        angulos = (np.arange(n) + 0.5) * 2 * np.pi / n
        pos = np.tile(np.array(self.sala.fonte, dtype=float), (n, 1))
        dire = np.stack((np.cos(angulos), np.sin(angulos)), axis=1)
        energia = np.full(n, 1.0 / n)
        percurso = np.zeros(n)
        ultimo = np.full(n, -1)

        tempos = [[] for _ in ouvintes]
        energias = [[] for _ in ouvintes]
        energia_minima = self.limiar_energia / n
        percurso_max = self.tempo_max * self.velocidade_som

        while len(pos) > 0:
            indices = np.arange(len(pos))

            # Intersecção de cada raio (p + t d) com cada troço (q + u e)
            w = self._inicio[None, :, :] - pos[:, None, :]
            d = dire[:, None, :]
            e = self._direcao[None, :, :]
            denominador = d[..., 0] * e[..., 1] - d[..., 1] * e[..., 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (w[..., 0] * e[..., 1] - w[..., 1] * e[..., 0]) / denominador
                u = (w[..., 0] * d[..., 1] - w[..., 1] * d[..., 0]) / denominador
            valido = (np.abs(denominador) > 1e-12) & (t > 1e-9) & (u >= 0) & (u <= 1)
            valido[indices[ultimo >= 0], ultimo[ultimo >= 0]] = False   # não volta ao troço que acabou de atingir
            t = np.where(valido, t, np.inf)
            j = t.argmin(axis=1)
            t_embate = t[indices, j]

            # Raios sem embate (só por erro numérico) deixam de ser seguidos
            com_embate = np.isfinite(t_embate)
            pos, dire, energia, percurso = pos[com_embate], dire[com_embate], energia[com_embate], percurso[com_embate]
            j, t_embate = j[com_embate], t_embate[com_embate]

            # Passagem junto a cada ouvinte, ao longo deste troço do percurso
            for k, ouvinte in enumerate(ouvintes):
                s = np.sum((ouvinte - pos) * dire, axis=1)
                s = np.clip(s, 0.0, t_embate)
                ponto_proximo = pos + s[:, None] * dire
                passa = np.sum((ponto_proximo - ouvinte) ** 2, axis=1) <= raio_ouvinte ** 2
                tempos[k].append((percurso[passa] + s[passa]) / self.velocidade_som)
                energias[k].append(energia[passa])

            # Reflexão especular no troço atingido, com perda de energia
            pos = pos + t_embate[:, None] * dire
            percurso = percurso + t_embate
            energia = energia * mantida[j]
            normal = self._normais[j]
            dire = dire - 2 * np.sum(dire * normal, axis=1)[:, None] * normal
            ultimo = j

            manter = (energia > energia_minima) & (percurso < percurso_max)
            pos, dire, energia, percurso, ultimo = pos[manter], dire[manter], energia[manter], percurso[manter], ultimo[manter]

        return [(np.concatenate(tempos[k]), np.concatenate(energias[k])) for k in range(len(ouvintes))]

    def curva_decaimento(self, tempos, energias):
        passo = 0.001
        pontos = int(self.tempo_max / passo) + 1
        indices = np.minimum((tempos / passo).astype(int), pontos - 1)
        energia_por_instante = np.bincount(indices, weights=energias, minlength=pontos)
        restante = np.cumsum(energia_por_instante[::-1])[::-1]
        if restante[0] <= 0:
            return None
        with np.errstate(divide="ignore"):
            return 10 * np.log10(restante / restante[0])

    def tempo_reverberacao(self, absorcoes):
        passo = 0.001
        resultado = []
        for tempos, energias in self.tracar(absorcoes):
            curva = self.curva_decaimento(tempos, energias) if len(tempos) > 0 else None
            if curva is None:
                resultado.append(self.tempo_max)
                continue

            instantes = np.arange(len(curva)) * passo
            zona = (curva <= -5.0) & (curva >= -35.0)
            if np.count_nonzero(zona) < 5:
                resultado.append(self.tempo_max)
                continue

            declive = np.polyfit(instantes[zona], curva[zona], 1)[0]
            resultado.append(self.tempo_max if declive >= 0 else min(-60.0 / declive, self.tempo_max))
        return resultado
