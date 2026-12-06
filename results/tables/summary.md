Buxheti: 100,000 vleresime per ekzekutim; HV x 10000 mbi frontet e ruajtura me deri ne 100 pika.

| Algoritmi | n | Mesatarja | Dev. std. | Mediana | Min | Max | Koha mes. (s) |
|---|---|---|---|---|---|---|---|
| MA-SW (yni) | 30 | 6338.4 | 19.3 | 6341.0 | 6296.5 | 6378.8 | 190 |
| NSGA-II | 30 | 6321.9 | 21.5 | 6321.2 | 6260.1 | 6366.5 | 240 |
| SMS-EMOA | 10 | 6269.4 | 41.8 | 6283.0 | 6187.0 | 6310.5 | 203 |
| Shuma e peshuar + greedy | 10 | 6266.9 | 27.4 | 6274.7 | 6230.0 | 6302.2 | 140 |
| MOEA/D | 10 | 6188.4 | 40.7 | 6190.0 | 6089.7 | 6236.3 | 151 |
| MHACO | 10 | 5913.9 | 20.1 | 5916.5 | 5878.0 | 5953.3 | 314 |
| Random search | 10 | 5850.5 | 14.6 | 5847.4 | 5832.3 | 5875.5 | 470 |

Kruskal-Wallis (te gjitha algoritmet): p = 4.26e-17

| MA-SW kundrejt | Diferenca e mesatares | Mann-Whitney U p | p (Holm) | Wilcoxon p | A12 |
|---|---|---|---|---|---|
| NSGA-II | +16.5 | 4.64e-03 | 4.64e-03 | 1.45e-02 | 0.71 |
| SMS-EMOA | +69.0 | 9.88e-06 | 1.98e-05 | 1.95e-03 | 0.97 |
| MOEA/D | +150.0 | 3.02e-06 | 1.81e-05 | 1.95e-03 | 1.00 |
| MHACO | +424.5 | 3.02e-06 | 1.81e-05 | 1.95e-03 | 1.00 |
| Shuma e peshuar + greedy | +71.4 | 4.08e-06 | 1.81e-05 | 1.95e-03 | 0.99 |
| Random search | +487.9 | 3.02e-06 | 1.81e-05 | 1.95e-03 | 1.00 |
