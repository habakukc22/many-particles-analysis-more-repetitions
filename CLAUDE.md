# Fase da luminescência em muitas partículas

Resumo da física, do código e das decisões tomadas, para retomar o trabalho em outro computador.

**Manutenção (instrução para o Claude):** quando uma discussão levar a uma decisão ou conclusão sobre a física ou o código, atualize este arquivo. Registre o motivo, e não só o resultado. Separe o que foi decidido do que está em aberto. Converse em português.

## O experimento

- 30 partículas (discos, doses 250, 300, 325 e 350) excitadas por laser modulado em 26 frequências, de 1 Hz a 100 kHz.
- Para cada frequência mede-se a luminescência da partícula e, uma única vez para todas, o laser de excitação (`exc_laser`), que serve de referência de fase.
- Repetições por step: partículas têm 20 (1 a 700 Hz), 100 (1 a 7 kHz) e 1000 (10 a 100 kHz); o laser tem 20 até 700 Hz e 40 acima.
- A posição de cada partícula na amostra está em `particles_locations.txt`.

**Grandeza principal:** Δφ(f) = φ_lum − φ_laser, obtida do fasor (FFT) na frequência de modulação. As curvas começam em ≈ 0° e chegam a um mínimo entre −96° e −112°, em geral entre 20 e 70 kHz.

**Teste de superfície (estilo Fig. 6 de Galindo, 2021):** f45 é a frequência em que Δφ = −45°, com k45 = 2π·f45. O termo DC da luminescência faz o papel de tamanho da partícula. Se a superfície dominasse, k45 cairia com DC^(−1/3).

## Arquivos

| Arquivo | Função |
|---|---|
| `Phase_Shift_Many_Particles.ipynb` | Análise principal; executar de cima para baixo |
| `treament_tcspc_data.py` | Leitura, FFT e fasores; **é o módulo que o notebook usa** |
| `galindo_f45_vs_dc.py` | f45, DC, Spearman e ajustes; `run(p_list)` depois de `get_error_bar` |
| `galindo_table.csv` | Tabela por partícula gerada por `run`; falta a coluna de raio (MEV) |
| `snr_aux_functions.py` | SNR e harmônicos; tem cópias divergentes de funções do módulo acima |
| `30particles/` | Dados brutos, versionados no git |

Fluxo: carregar → ordenar por `freq` → fasor de cada repetição → `get_mean_amp_and_phase` → `get_error_bar` → `p["error_bar"]` = `[freq, Δφ, σ]` (radianos) → gráfico e `run(p_list)`.

## Decisões

### 1. `get_error_bar` reescrita (notebook)
- Compara as frequências com `np.array_equal` e para com `ValueError`, indicando a partícula. O teste antigo somava as diferenças, então diferenças de sinais opostos se cancelavam e passavam.
- Traz Δφ para (−π, π] antes do `np.unwrap`. O `unwrap` não corrige o primeiro ponto; se ele viesse deslocado de 2π, a curva inteira ficaria deslocada.
- Erro: σ = √(σ_lum² + σ_laser²).
- Verificado: mesmos valores da versão antiga nas 30 partículas (diferença ~1e-15).

### 2. Ordenar os steps por `freq` logo após o carregamento (notebook)
- O `np.unwrap` só faz sentido entre frequências vizinhas. Se laser e partícula estivessem na mesma ordem errada, a verificação passaria e surgiriam saltos falsos de 360° sem aviso.
- Antes, a ordem dependia dos nomes dos arquivos. Nos dados atuais ela já estava correta, então isto é uma proteção.
- Não substitui o `ValueError`, que continua detectando frequências ausentes.

### 3. Erro da fase em `get_mean_amp_and_phase` (`treament_tcspc_data.py`)
- **Antes:** desvio padrão das fases individuais / √N. **Agora:** gira os fasores pela fase média e usa `rotated.imag.std(ddof=1) / √N / mean_amp`.
- **Motivo:** a fase reportada é a do fasor médio, que pondera cada repetição pela amplitude. O erro precisa se referir a esse mesmo estimador. Além disso, com ruído alto o desvio das fases satura em ~104° por repetição.
- `ddof=1` por ser desvio amostral (aumenta ~2,6% com N = 20).
- A fase média não muda, só o erro.

Comparação com bootstrap das repetições (mediana das 30 partículas, em graus, fórmula nova ainda sem `ddof=1`):

| Frequência | Antes | Agora | Bootstrap |
|---|---|---|---|
| 1 Hz a 5 kHz | 0,11–0,30 | praticamente igual | igual |
| 10 kHz | 0,213 | 0,206 | 0,206 |
| 30 kHz | 1,23 | 0,96 | 0,94 |
| 50 kHz | 1,98 | 1,72 | 1,72 |
| 100 kHz | 2,70 | 4,02 | 4,01 |

- **Validade:** supõe erro pequeno frente à amplitude média. O pior caso atual é ~10,5° (100 kHz). Acima de ~20°, usar bootstrap.

## Resultados atuais

Obtidos com as três decisões acima; os valores de f45 não mudaram com elas.

- f45 entre 500 e 2190 Hz (dispersão de 27%); DC entre 107 e 1503 contagens/bin (1,15 década).
- **Não há evidência de efeito de superfície:** Spearman entre f45 e DC dá ρ = −0,04, p = 0,84. O teste detectaria inclinações acima de ~0,17 em módulo, e a superfície preveria 0,33.
- Os ajustes não são informativos (b = −7,5 ± 325; no modelo volume + superfície, A < 0). O teste principal é o Spearman.
- **Ressalva:** a conclusão supõe que o DC representa o tamanho, o que ainda não foi confirmado (ver abaixo).

## Cuidados ao interpretar as barras de erro

- São só estatísticas: medem a repetibilidade e não incluem atraso instrumental nem deriva. Provavelmente subestimam a incerteza real.
- A mesma medida do laser é subtraída de todas as partículas. Essa parte do erro é correlacionada e não diminui na média das 30.
- A luminescência domina: erro mediano de 0,08° a 0,39° por partícula, contra ~0,06° do laser.

## Em aberto

- **Correções da FFT não aplicadas:** o cabeçalho de `galindo_f45_vs_dc.py` pede `points_off = 0` (para manter 2 períodos inteiros) e `sample_interval = max(time)/(len(curve)-1)/1e6`. O código ainda usa `points_off = 2` e `len(curve)`. O efeito sobre Δφ e f45 não foi avaliado.
- **DC não é plano em frequência:** varia mais de 20% entre steps em 29 das 30 partículas e é ~1,5 vez maior acima de 1 kHz do que entre 5 e 700 Hz. As duas bandas concordam na ordem das partículas (ρ = 0,93) e nenhuma se correlaciona com f45. A aquisição muda de modo em 1 kHz (LRTIM abaixo, GPTIM a partir daí, segundo os nomes dos arquivos), o que pode estar ligado a isso, mas a causa não foi confirmada.
- **Tamanhos por MEV:** acrescentar o raio a `galindo_table.csv` para testar f45 contra o tamanho real.
- **Funções duplicadas:** `snr_aux_functions.py` ainda tem a versão antiga de `get_mean_amp_and_phase` e uma `get_xf_yf_fund` diferente (usa o maior pico, não a frequência nominal). O import no notebook está comentado. Se voltar a ser usado, não importar essas duas de lá; o ideal é manter uma única cópia.
- **`amp_error`:** com ruído alto, `rotated.real.std()` seria a forma coerente. Sem urgência, pois o notebook descarta esse valor.
