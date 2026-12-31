# T-8405 trial: trams and main trains on their own side, Rome, Lisbon and Brussels (12-31)

**Verdict: the change does what it should and can land.** All 101 lines are there and run, with the side as the only difference it makes. One known wrong side, Roma Viterbo, is T-8533.

Tree t8405 rebased onto master e390b6815 (T-8503's rest is in it) as 904274894. One conflict, in track/wasm/flip_tests.rs: both sides had added test helpers at the same place, both kept.
Three builds per city: "shipped" (artifacts/trainworld/scratch/t8073b/out, whose lines are identical to data/packs/real), "base" (the rebased tree, one side for every kind)
and "sided" (the tree as it is). The last two use one fresh extract and the tree's own realsave. Files: artifacts/trainworld/scratch/trial-1231 (base/, sided/, drive2.py, lines2.py, cmp2.py, more2.py).

## Sides, by the direction stored on each line's double track
| City | Metro | Trams | Light rail | Main trains |
|---|---|---|---|---|
| Rome | left, as before | left -> **right** (9 lines) | left -> right (1 line, Roma Viterbo) | left, as before |
| Lisbon | left, as before | left -> **right** (6 lines) | left -> **right** (3 lines) | left, as before |
| Brussels | right, as before | right, as before | none | right -> **left** (12 lines) |

No line runs partly on one side and partly on the other.

## Service
- Shipped to sided: 40, 25 and 36 lines before and after, the same names and ends, none with 0 trains, none left out, no refused turnbacks, no capacity warnings.
- The side changes no figure: base and sided have the same run times, trains an hour and trains for every line.
- Against the shipped saves the largest falls in peak trains are 0.3 an hour (Rome C, Lisbon Vermelha). They are in base too, so they come from what master changed since the shipped build, not from this.
- Rome's tram 19 has one detour (Gerani to Castani/Gelsi, 613 m for 302). The shipped save has it too.

## A fault on master, not from this change
Rome's tram 19 (both lines of it) goes round a loop between Milizie/Distretto Militare and P.za Cinque Giornate: 1,775 m in the corridor model and 1,243 m in the save, for stops 587 m apart.
The shipped save has 632 m. base has the loop too, and so did the 01:00 trial. The detour check misses it because the model has the loop as well. I did not look for the commit; it would ship with a rebuilt Rome.

## Wrong side after this change
Roma Viterbo (stored as light rail) goes from left to right. Its own tracks measure left (243 of 243, notes/T-8405-lines.md), but it is one light rail vote against six trams, and the two kinds vote together.
It is right today and wrong if Rome is rebuilt before T-8533. The tree can already state it: `"left": {"light_rail": true}` in Rome's entry in realauto.json; I haven't tried it.

## Tests after the rebase
t3297_flip_keeps_a_flyover_grade_separated (it calls the helpers from the conflict), the two t8405 tests in real_finish.rs and the 43 in pipeline/test_realauto_places.py pass.

## Not checked
- Nothing was opened in the game or looked at on the map.
- Stockholm, Rio, Busan and Taiwan were not rebuilt on the rebased tree (another trial built them at 01:00, before the rebase, all lines running: scratch/t8405-trial).
- The full Rust run was not repeated after the rebase.

## Every line, shipped -> sided
"left/single" is a line on double track with some single track. "base" is shown only where it differs from sided.
```
## rom: 40 shipped, 40 base, 40 sided lines; only shipped []; only new []; running with 0 trains []
   largest falls: [(-0.31, 'C', 'Colosseo – Fori Imperiali - Monte Compatri - Pantano'), (-0.19, '2', 'Mancini - Flaminio (MA)'), (-0.19, 'A', 'Battistini - Anagnina'), (-0.15, '19', 'Risorgimento/S. Pietro - Gerani')]
   sides: {'shipped': {('commuter', 'left/single'): 20, ('tram', 'left/single'): 7, ('tram', 'left'): 2, ('metro', 'left/single'): 4, ('light_rail', 'left/single'): 1, ('commuter', 'left'): 4, ('commuter', 'single/left'): 1, ('metro', 'single/left'): 1}, 'base': {('commuter', 'left/single'): 20, ('tram', 'left/single'): 9, ('metro', 'left/single'): 5, ('light_rail', 'left/single'): 1, ('commuter', 'left'): 5}, 'sided': {('commuter', 'left/single'): 20, ('tram', 'right/single'): 9, ('metro', 'left/single'): 5, ('light_rail', 'right/single'): 1, ('commuter', 'left'): 5}}
  commuter   Ferrovia Roma Firenze | Collevecchio-Poggio Sommavilla - Roma Termini | stops 13 -> 13 | side left/single -> left/single | peak/midday/night 3.8/2.2/0.6 -> 3.8/2.2/0.6 | trains 7 -> 7 | round trip 105 -> 105
  commuter   Roma Viterbo (Extraurbana) | Flaminio - Sant'Oreste | stops 12 -> 12 | side left/single -> left/single | peak/midday/night 7.1/4.1/0.6 -> 7.1/4.1/0.6 | trains 12 -> 12 | round trip 96 -> 96
  tram       3 | Valle Giulia - Staz.ne Trastevere (FS) | stops 42 -> 42 | side left/single -> right/single | peak/midday/night 9.5/7.0/1.2 -> 9.5/7.0/1.2 | trains 18 -> 18 | round trip 110 -> 110
  tram       2 | Mancini - Flaminio (MA) | stops 8 -> 8 | side left -> right/single | peak/midday/night 5.8/5.8/3.1 -> 5.6/5.6/2.9 | trains 2 -> 2 | round trip 17 -> 18
  tram       2 | Mancini - Flaminio (MA) | stops 8 -> 8 | side left/single -> right/single | peak/midday/night 5.4/5.4/2.9 -> 5.4/5.4/2.9 | trains 2 -> 2 | round trip 18 -> 18
  tram       5 | Termini (MA-MB-FS) - Gerani | stops 24 -> 24 | side left/single -> right/single | peak/midday/night 10.0/7.0/1.0 -> 10.0/7.0/1.0 | trains 13 -> 13 | round trip 74 -> 74
  tram       8 | Venezia - Casaletto | stops 16 -> 16 | side left/single -> right/single | peak/midday/night 5.5/4.3/1.5 -> 5.5/4.3/1.5 | trains 4 -> 4 | round trip 39 -> 39
  tram       8 | P.za di Porta Maggiore - Casaletto | stops 26 -> 26 | side left/single -> right/single | peak/midday/night 5.1/3.5/0.9 -> 5.1/3.5/0.9 | trains 6 -> 6 | round trip 66 -> 66
  metro      A | Battistini - Anagnina | stops 27 -> 27 | side left/single -> left/single | peak/midday/night 18.4/10.3/1.5 -> 18.2/10.3/0.8 | trains 25 -> 23 | round trip 76 -> 70
  metro      B | Rebibbia - Laurentina | stops 22 -> 22 | side left/single -> left/single | peak/midday/night 9.2/5.5/0.8 -> 9.7/5.1/0.9 | trains 12 -> 12 | round trip 72 -> 68
  metro      B | Jonio - Laurentina | stops 19 -> 19 | side left/single -> left/single | peak/midday/night 9.3/5.3/0.9 -> 9.7/5.5/0.9 | trains 11 -> 11 | round trip 65 -> 62
  metro      Metromare | Porta San Paolo - Cristoforo Colombo | stops 14 -> 14 | side left/single -> left/single | peak/midday/night 17.6/10.2/0.9 -> 17.9/10.4/0.9 | trains 19 -> 19 | round trip 59 -> 58
  light_rail Roma Viterbo (Urbana) | Montebello - Flaminio | stops 15 -> 15 | side left/single -> right/single | peak/midday/night 10.4/6.9/1.2 -> 10.4/6.9/1.2 | trains 9 -> 9 | round trip 46 -> 46
  tram       14 | Termini (MA-MB-FS) - Prenestina/Larici | stops 21 -> 21 | side left/single -> right/single | peak/midday/night 9.4/7.4/1.2 -> 9.4/7.5/1.2 | trains 10 -> 10 | round trip 60 -> 60
  tram       19 | Risorgimento/S. Pietro - Gerani | stops 20 -> 20 | side left -> right/single | peak/midday/night 5.0/3.9/0.8 -> 5.4/3.7/0.8 | trains 9 -> 10 | round trip 104 -> 108
  tram       19 | Risorgimento/S. Pietro - Gerani | stops 23 -> 23 | side left/single -> right/single | peak/midday/night 4.6/3.5/0.8 -> 4.4/3.4/0.7 | trains 9 -> 9 | round trip 114 -> 118
  commuter   FL1 | Poggio Mirteto - Fiumicino Aeroporto | stops 17 -> 17 | side left/single -> left/single | peak/midday/night 3.0/2.0/0.4 -> 3.0/2.0/0.4 | trains 8 -> 8 | round trip 152 -> 152
  commuter   FL1 | Collevecchio-Poggio Sommavilla - Fiumicino Aeroporto | stops 21 -> 21 | side left/single -> left/single | peak/midday/night 2.0/1.7/0.4 -> 2.0/1.8/0.4 | trains 6 -> 6 | round trip 176 -> 176
  commuter   FL1 | Fara Sabina-Montelibretti - Fiumicino Aeroporto | stops 16 -> 16 | side left/single -> left/single | peak/midday/night 1.3/0.9/0.5 -> 1.3/0.9/0.5 | trains 3 -> 3 | round trip 133 -> 134
  commuter   FL2 | Roma Tiburtina - Tivoli | stops 10 -> 10 | side left -> left/single | peak/midday/night 3.1/2.4/0.8 -> 3.1/2.3/0.8 | trains 4 -> 4 | round trip 71 -> 72
  commuter   FL2 | Roma Tiburtina - Tivoli Terme | stops 10 -> 10 | side left -> left | peak/midday/night 2.5/1.3/0.0 -> 2.5/1.3/0.0 | trains 2 -> 2 | round trip 42 -> 42
  commuter   FL2 | Roma Tiburtina - Lunghezza | stops 8 -> 8 | side left -> left | peak/midday/night 1.6/1.6/0.0 -> 1.6/1.6/0.0 | trains 1 -> 1 | round trip 31 -> 31
  commuter   FL2 | Roma Tiburtina - Arsoli | stops 13 -> 13 | side left/single -> left | peak/midday/night 1.4/0.9/0.5 -> 1.4/0.9/0.5 | trains 3 -> 3 | round trip 122 -> 123
  commuter   FL3 | Roma Ostiense - Oriolo | stops 11 -> 11 | side left/single -> left/single | peak/midday/night 0.5/0.5/0.5 -> 0.5/0.5/0.5 | trains 1 -> 1 | round trip 113 -> 113
  commuter   FL3 | Roma Ostiense - Oriolo | stops 21 -> 21 | side left/single -> left/single | peak/midday/night 2.2/1.4/0.5 -> 2.2/1.4/0.5 | trains 5 -> 5 | round trip 128 -> 128
  commuter   FL3 | Roma Tiburtina - Cesano di Roma | stops 17 -> 17 | side left/single -> left/single | peak/midday/night 2.3/1.8/0.6 -> 2.3/1.8/0.6 | trains 4 -> 4 | round trip 99 -> 99
  commuter   FL3 | Roma Trastevere - Bracciano | stops 16 -> 16 | side left/single -> left/single | peak/midday/night 0.6/0.6/0.6 -> 0.6/0.6/0.6 | trains 1 -> 1 | round trip 98 -> 98
  commuter   FL3 | Roma Ostiense - Cesano di Roma | stops 15 -> 15 | side left -> left | peak/midday/night 0.7/0.7/0.8 -> 0.7/0.7/0.8 | trains 1 -> 1 | round trip 77 -> 77
  commuter   FL3 | Roma Trastevere - Oriolo | stops 10 -> 10 | side left/single -> left/single | peak/midday/night 1.1/0.5/0.0 -> 1.1/0.5/0.0 | trains 2 -> 2 | round trip 105 -> 105
  commuter   FL4 | Roma Termini - Albano Laziale | stops 10 -> 10 | side left/single -> left/single | peak/midday/night 3.3/1.7/0.0 -> 3.2/1.7/0.0 | trains 4 -> 4 | round trip 68 -> 68
  commuter   FL4 | Frascati - Roma Termini | stops 4 -> 4 | side left/single -> left/single | peak/midday/night 3.0/2.1/0.0 -> 3.0/2.1/0.0 | trains 3 -> 3 | round trip 54 -> 55
  commuter   FL4 | Velletri - Roma Termini | stops 12 -> 12 | side left/single -> left/single | peak/midday/night 2.5/2.0/0.7 -> 2.5/2.0/0.7 | trains 4 -> 4 | round trip 90 -> 90
  commuter   FL5 | Civitavecchia - Roma Termini | stops 12 -> 12 | side left/single -> left/single | peak/midday/night 1.9/2.5/0.5 -> 1.9/2.4/0.5 | trains 4 -> 4 | round trip 120 -> 120
  commuter   FL5 | Civitavecchia - Roma Termini | stops 13 -> 13 | side left/single -> left/single | peak/midday/night 3.9/2.0/0.5 -> 3.9/2.0/0.5 | trains 8 -> 8 | round trip 116 -> 116
  commuter   FL6 | Anagni-Fiuggi - Roma Termini | stops 10 -> 10 | side left/single -> left/single | peak/midday/night 6.0/4.6/0.6 -> 6.0/4.6/0.6 | trains 11 -> 11 | round trip 105 -> 105
  commuter   FL7 | Campoleone - Roma Termini | stops 4 -> 4 | side left/single -> left/single | peak/midday/night 7.5/5.1/1.3 -> 7.5/5.1/1.3 | trains 6 -> 6 | round trip 42 -> 42
  commuter   FL8 | Nettuno - Roma Termini | stops 11 -> 11 | side single/left -> left/single | peak/midday/night 6.4/4.5/0.7 -> 6.4/4.5/0.7 | trains 10 -> 10 | round trip 87 -> 87
  commuter   LEX | Fiumicino Aeroporto - Roma Termini | stops 2 -> 2 | side left/single -> left | peak/midday/night 7.7/4.4/1.2 -> 7.7/4.3/1.2 | trains 8 -> 8 | round trip 56 -> 56
  metro      C | Colosseo – Fori Imperiali - Monte Compatri - Pantano | stops 24 -> 24 | side single/left -> left/single | peak/midday/night 18.7/10.4/0.7 -> 18.3/10.4/0.8 | trains 25 -> 23 | round trip 74 -> 69
  commuter   Roma Tiburtina - Colleferro-Segni-Paliano | Roma Tiburtina - Colleferro-Segni-Paliano | stops 6 -> 6 | side left/single -> left/single | peak/midday/night 6.6/4.2/0.7 -> 6.6/4.2/0.7 | trains 10 -> 10 | round trip 85 -> 85

## lis: 25 shipped, 25 base, 25 sided lines; only shipped []; only new []; running with 0 trains []
   largest falls: [(-0.32, 'Vermelha', 'São Sebastião - Aeroporto'), (-0.25, 'Amarela', 'Odivelas - Rato'), (-0.24, 'Verde', 'Telheiras - Cais do Sodré'), (-0.16, '24E', 'Praça Luís de Camões (Bairro Alto) - Campolide')]
   sides: {'shipped': {('commuter', 'left/single'): 12, ('tram', 'left/single'): 6, ('light_rail', 'left/single'): 3, ('metro', 'left/single'): 4}, 'base': {('commuter', 'left/single'): 10, ('tram', 'left/single'): 6, ('light_rail', 'left/single'): 3, ('commuter', 'left'): 2, ('metro', 'single/left'): 1, ('metro', 'left/single'): 3}, 'sided': {('commuter', 'left/single'): 10, ('tram', 'right/single'): 6, ('light_rail', 'right/single'): 3, ('commuter', 'left'): 2, ('metro', 'single/left'): 1, ('metro', 'left/single'): 3}}
  commuter   Linha do Sado | Praias Sado A - Barreiro | stops 14 -> 14 | side left/single -> left/single | peak/midday/night 7.7/4.3/0.9 -> 7.7/4.3/0.9 | trains 9 -> 9 | round trip 64 -> 64
  commuter   Linha da Azambuja | Carregado - Alcântara-Terra | stops 18 -> 18 | side left/single -> left/single | peak/midday/night 5.0/3.2/0.7 -> 5.0/3.2/0.7 | trains 8 -> 8 | round trip 90 -> 90
  commuter   Linha da Azambuja | Carregado - Lisboa - Santa Apolónia | stops 13 -> 13 | side left/single -> left/single | peak/midday/night 2.5/1.7/0.9 -> 2.5/1.7/0.9 | trains 3 -> 3 | round trip 65 -> 65
  tram       15E | Praça da Figueira - Algés (Jardim) | stops 23 -> 23 | side left/single -> right/single | peak/midday/night 8.2/7.4/1.0 -> 8.2/7.4/1.0 | trains 9 -> 9 | round trip 62 -> 62
  light_rail 1 | Cacilhas - Corroios | stops 13 -> 13 | side left/single -> right/single | peak/midday/night 10.4/7.0/1.5 -> 10.3/7.0/1.5 | trains 8 -> 8 | round trip 40 -> 40
  light_rail 3 | Universidade - Cacilhas | stops 12 -> 12 | side left/single -> right/single | peak/midday/night 10.2/6.2/1.6 -> 10.2/6.2/1.6 | trains 7 -> 7 | round trip 35 -> 35
  light_rail 2 | Pragal - Corroios | stops 9 -> 9 | side left/single -> right/single | peak/midday/night 10.5/7.4/2.0 -> 10.4/7.4/2.0 | trains 6 -> 6 | round trip 28 -> 29
  commuter   Fertagus | Coina - Roma-Areeiro | stops 9 -> 9 | side left/single -> left/single | peak/midday/night 4.0/2.1/1.1 -> 4.0/2.1/1.1 | trains 4 -> 4 | round trip 54 -> 54
  commuter   Fertagus | Roma-Areeiro - Setúbal | stops 14 -> 14 | side left/single -> left/single | peak/midday/night 3.7/2.5/0.6 -> 3.7/2.5/0.6 | trains 6 -> 6 | round trip 92 -> 92
  commuter   Linha de Cascais | Cascais - Cais do Sodré | stops 11 -> 11 | side left/single -> left | peak/midday/night 2.7/1.8/0.0 -> 2.7/1.8/0.0 | trains 3 -> 3 | round trip 61 -> 61
  commuter   Linha de Cascais | Cascais - Cais do Sodré | stops 17 -> 17 | side left/single -> left/single | peak/midday/night 5.5/3.1/0.0 -> 5.5/3.1/0.0 | trains 7 -> 7 | round trip 73 -> 73
  commuter   Lisboa - Santa Apolónia - Caldas da Rainha | Pero Negro - Lisboa - Santa Apolónia | stops 9 -> 9 | side left/single -> left/single | peak/midday/night 7.0/4.0/0.5 -> 7.0/4.0/0.5 | trains 15 -> 15 | round trip 122 -> 122
  tram       28E | Campo de Ourique (Prazeres) - Martim Moniz | stops 37 -> 37 | side left/single -> right/single | peak/midday/night 9.9/7.2/0.7 -> 9.9/7.2/0.7 | trains 14 -> 14 | round trip 80 -> 81
  tram       18E | Cemitério da Ajuda - Cais do Sodré | stops 21 -> 21 | side left/single -> right/single | peak/midday/night 10.6/7.2/1.2 -> 10.5/7.1/1.2 | trains 9 -> 9 | round trip 47 -> 47
  tram       25E | Campo de Ourique (Prazeres) - Praça da Figueira | stops 21 -> 21 | side left/single -> right/single | peak/midday/night 8.2/7.2/1.3 -> 8.1/7.1/1.3 | trains 7 -> 7 | round trip 47 -> 48
  metro      Vermelha | São Sebastião - Aeroporto | stops 12 -> 12 | side left/single -> single/left | peak/midday/night 20.0/11.4/1.4 -> 19.7/10.6/1.5 | trains 14 -> 13 | round trip 36 -> 34
  metro      Amarela | Odivelas - Rato | stops 13 -> 13 | side left/single -> left/single | peak/midday/night 19.5/10.4/1.3 -> 19.3/11.0/1.4 | trains 15 -> 14 | round trip 40 -> 38
  metro      Azul | Santa Apolónia - Reboleira | stops 18 -> 18 | side left/single -> left/single | peak/midday/night 19.2/10.1/1.0 -> 19.4/10.8/1.1 | trains 19 -> 18 | round trip 53 -> 50
  metro      Verde | Telheiras - Cais do Sodré | stops 13 -> 13 | side left/single -> left/single | peak/midday/night 20.1/10.0/1.4 -> 19.8/10.7/1.5 | trains 14 -> 13 | round trip 36 -> 33
  commuter   Linha de Sintra | Sintra - Lisboa - Rossio | stops 15 -> 15 | side left/single -> left/single | peak/midday/night 1.9/1.4/0.0 -> 1.9/1.4/0.0 | trains 3 -> 3 | round trip 90 -> 91
  commuter   Linha de Sintra | Lisboa - Rossio - Mira Sintra-Meleças | stops 11 -> 11 | side left/single -> left/single | peak/midday/night 2.3/1.7/0.0 -> 2.3/1.7/0.0 | trains 3 -> 3 | round trip 72 -> 72
  commuter   Linha de Sintra | Sintra - Alverca | stops 25 -> 25 | side left/single -> left | peak/midday/night 3.4/2.1/0.0 -> 3.4/2.2/0.0 | trains 9 -> 9 | round trip 154 -> 155
  tram       24E | Praça Luís de Camões (Bairro Alto) - Campolide | stops 11 -> 11 | side left/single -> right/single | peak/midday/night 11.8/7.1/2.4 -> 11.7/7.0/2.3 | trains 5 -> 5 | round trip 21 -> 22
  tram       12E | Praça da Figueira - Martim Moniz | stops 11 -> 11 | side left/single -> right/single | peak/midday/night 8.7/9.0/2.5 -> 8.7/9.0/2.5 | trains 4 -> 4 | round trip 24 -> 24
  commuter   Caldas da Rainha - Lisboa - Santa Apolónia | Pero Negro - Lisboa - Santa Apolónia | stops 12 -> 12 | side left/single -> left/single | peak/midday/night 6.7/4.3/0.5 -> 6.7/4.3/0.5 | trains 15 -> 15 | round trip 129 -> 129

## bru: 36 shipped, 36 base, 36 sided lines; only shipped []; only new []; running with 0 trains []
   largest falls: [(-0.21, '5', 'Herrmann-Debroux - Erasme - Erasmus'), (-0.14, 'S7', 'Muizen - Halle'), (-0.09, '19', 'Simonis - De Wand'), (-0.09, '6', 'Elisabeth - Roi Baudouin - Koning Boudewijn')]
   sides: {'shipped': {('commuter', 'right/single'): 9, ('tram', 'single/right'): 2, ('tram', 'right/single'): 13, ('tram', 'right'): 5, ('commuter', 'right'): 3, ('metro', 'right/single'): 4}, 'base': {('commuter', 'right/single'): 11, ('tram', 'right/single'): 19, ('tram', 'single/right'): 1, ('metro', 'right/single'): 4, ('commuter', 'right'): 1}, 'sided': {('commuter', 'left/single'): 11, ('tram', 'right/single'): 19, ('tram', 'single/right'): 1, ('metro', 'right/single'): 4, ('commuter', 'left'): 1}}
  commuter   S19 | Nivelles - Brussels Airport-Zaventem | stops 14 -> 14 | side right/single -> left/single | peak/midday/night 6.2/4.1/0.7 -> 6.3/4.1/0.7 | trains 12 -> 12 | round trip 109 -> 109
  tram       18 | Albert - Van Haelen | stops 15 -> 15 | side single/right -> right/single | peak/midday/night 10.1/8.5/1.7 -> 10.1/8.4/1.7 | trains 6 -> 6 | round trip 31 -> 32
  tram       35 | Esplanade - Schaerbeek Gare - Schaarbeek Station | stops 7 -> 7 | side right/single -> single/right | peak/midday/night 6.6/4.5/2.3 -> 6.6/4.5/2.3 | trains 3 -> 3 | round trip 23 -> 23
  tram       10 | Hôpital Militaire - Militair Hospitaal - Churchill | stops 28 -> 28 | side right -> right/single | peak/midday/night 4.2/2.8/0.7 -> 4.1/2.8/0.7 | trains 6 -> 6 | round trip 82 -> 83
  commuter   P | Burst - Aalst | stops 6 -> 6 | side right -> left/single | peak/midday/night 8.4/4.2/2.1 -> 8.4/4.2/2.1 | trains 4 -> 4 | round trip 22 -> 22
  tram       8 | Roodebeek - Louise - Louiza | stops 31 -> 31 | side right -> right/single | peak/midday/night 6.1/4.9/0.7 -> 6.1/4.9/0.7 | trains 9 -> 9 | round trip 84 -> 84
  tram       44 | Tervuren Station - Montgomery | stops 17 -> 17 | side right/single -> right/single | peak/midday/night 8.0/5.8/1.2 -> 8.0/5.8/1.2 | trains 7 -> 7 | round trip 49 -> 49
  tram       39 | Ban-Eik - Montgomery | stops 20 -> 20 | side right/single -> right/single | peak/midday/night 7.5/5.5/1.1 -> 7.5/5.5/1.1 | trains 7 -> 7 | round trip 52 -> 52
  tram       19 | Simonis - De Wand | stops 12 -> 12 | side right/single -> right/single | peak/midday/night 6.7/5.2/1.8 -> 6.6/5.1/1.8 | trains 4 -> 4 | round trip 32 -> 32
  tram       62 | Eurocontrol - Heysel - Heizel | stops 28 -> 28 | side right/single -> right/single | peak/midday/night 9.2/7.4/0.8 -> 9.2/7.4/0.8 | trains 13 -> 13 | round trip 80 -> 81
  tram       97 | Dieweg - Louise - Louiza | stops 26 -> 26 | side right/single -> right/single | peak/midday/night 4.2/3.4/0.9 -> 4.2/3.4/0.9 | trains 5 -> 5 | round trip 68 -> 68
  metro      5 | Herrmann-Debroux - Erasme - Erasmus | stops 28 -> 28 | side right/single -> right/single | peak/midday/night 12.2/6.9/0.7 -> 12.0/6.7/0.8 | trains 19 -> 17 | round trip 88 -> 79
  metro      1 | Gare de l'Ouest - Weststation - Stockel - Stokkel | stops 21 -> 21 | side right/single -> right/single | peak/midday/night 12.7/7.3/0.9 -> 12.7/6.8/1.0 | trains 15 -> 14 | round trip 65 -> 60
  tram       7 | Vanderkindere - Heysel - Heizel | stops 33 -> 33 | side right/single -> right/single | peak/midday/night 6.3/5.1/0.7 -> 6.3/5.1/0.7 | trains 10 -> 10 | round trip 91 -> 91
  tram       92 | Fort-Jaco - Schaerbeek Gare - Schaarbeek Station | stops 36 -> 36 | side right/single -> right/single | peak/midday/night 6.7/4.8/0.7 -> 6.7/4.7/0.7 | trains 10 -> 10 | round trip 86 -> 86
  metro      2 | Simonis - Elisabeth | stops 19 -> 19 | side right/single -> right/single | peak/midday/night 9.1/5.8/1.1 -> 9.7/5.2/1.1 | trains 17 -> 17 | round trip 99 -> 99
  tram       81 | Ichec - Marius Renard | stops 35 -> 35 | side right -> right/single | peak/midday/night 4.9/3.5/0.7 -> 4.9/4.2/0.7 | trains 7 -> 7 | round trip 82 -> 82
  tram       81 | Ichec - Montgomery | stops 2 -> 2 | side right/single -> right/single | peak/midday/night 10.9/11.2/12.0 -> 11.4/11.5/12.0 | trains 1 -> 1 | round trip 1 -> 1
  commuter   S1 | Nivelles - Weerde | stops 21 -> 21 | side right/single -> left/single | peak/midday/night 7.0/4.1/0.5 -> 7.0/4.1/0.5 | trains 15 -> 15 | round trip 123 -> 122
  commuter   S2 | Kortenberg - Hennuyères | stops 19 -> 19 | side right/single -> left/single | peak/midday/night 7.3/4.3/0.6 -> 7.3/4.3/0.6 | trains 13 -> 13 | round trip 100 -> 101
  commuter   S20 | Sint-Joris-Weert - Ottignies | stops 10 -> 10 | side right -> left/single | peak/midday/night 8.0/4.0/1.3 -> 8.0/4.0/1.3 | trains 6 -> 6 | round trip 39 -> 39
  commuter   S5 | Weerde - Geraardsbergen | stops 25 -> 25 | side right/single -> left | peak/midday/night 5.7/4.4/0.4 -> 5.7/4.4/0.4 | trains 16 -> 16 | round trip 161 -> 161
  commuter   S3 | Denderleeuw - Heizijde | stops 30 -> 30 | side right/single -> left/single | peak/midday/night 5.4/4.4/0.7 -> 5.4/4.4/0.7 | trains 18 -> 18 | round trip 194 -> 195
  commuter   S6 | Geraardsbergen - Zottegem | stops 18 -> 18 | side right/single -> left/single | peak/midday/night 7.0/4.6/0.7 -> 7.0/4.6/0.7 | trains 11 -> 11 | round trip 88 -> 88
  commuter   S7 | Muizen - Halle | stops 18 -> 18 | side right -> left/single | peak/midday/night 6.3/4.2/0.7 -> 6.2/4.1/0.7 | trains 12 -> 12 | round trip 111 -> 110
  commuter   S8 | Louvain-la-Neuve - Zottegem | stops 29 -> 29 | side right/single -> left/single | peak/midday/night 5.8/4.3/0.7 -> 5.8/4.3/0.7 | trains 17 -> 17 | round trip 169 -> 169
  commuter   S9 | Nivelles - Ezemaal | stops 20 -> 20 | side right/single -> left/single | peak/midday/night 5.1/4.3/0.4 -> 5.1/4.3/0.4 | trains 14 -> 14 | round trip 160 -> 160
  commuter   S10 | Aalst - Heizijde | stops 25 -> 25 | side right/single -> left/single | peak/midday/night 6.2/4.1/0.4 -> 6.2/4.1/0.4 | trains 16 -> 16 | round trip 149 -> 149
  tram       51 | Stade - Stadion - Gare du Midi - Zuidstation | stops 22 -> 22 | side right -> right/single | peak/midday/night 4.1/3.1/1.1 -> 4.1/3.1/1.1 | trains 4 -> 4 | round trip 54 -> 55
  tram       93 | Stade - Stadion - Legrand | stops 31 -> 31 | side right/single -> right/single | peak/midday/night 4.8/3.6/0.8 -> 4.8/3.6/0.8 | trains 7 -> 7 | round trip 83 -> 83
  metro      6 | Elisabeth - Roi Baudouin - Koning Boudewijn | stops 26 -> 26 | side right/single -> right/single | peak/midday/night 18.2/10.1/0.8 -> 18.1/10.2/0.8 | trains 31 -> 30 | round trip 92 -> 93
  tram       4 | Gare du Nord - Noordstation - Stalle (P) | stops 21 -> 21 | side single/right -> right/single | peak/midday/night 5.0/4.1/1.1 -> 5.0/4.1/1.1 | trains 5 -> 5 | round trip 56 -> 56
  tram       25 | Boondael Gare - Boondaal Station - Rogier | stops 26 -> 26 | side right/single -> right/single | peak/midday/night 6.2/4.9/0.9 -> 6.2/4.9/0.9 | trains 8 -> 8 | round trip 74 -> 73
  tram       55 | Da Vinci - Rogier | stops 16 -> 16 | side right/single -> right/single | peak/midday/night 6.4/5.4/1.4 -> 6.4/5.4/1.4 | trains 5 -> 5 | round trip 43 -> 43
  tram       82 | Gare de Berchem - Station Berchem - Drogenbos | stops 36 -> 36 | side right/single -> right/single | peak/midday/night 4.6/3.9/0.7 -> 4.5/3.9/0.7 | trains 7 -> 7 | round trip 88 -> 89
  tram       9 | Groot-Bijgaarden - Roi Baudouin - Koning Boudewijn | stops 24 -> 24 | side right -> right/single | peak/midday/night 9.6/7.7/1.0 -> 10.3/7.5/0.9 | trains 10 -> 11 | round trip 59 -> 60
```
