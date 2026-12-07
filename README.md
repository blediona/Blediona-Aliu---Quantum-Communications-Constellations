# SpOC 2 — Quantum Communications Constellations

Projekt për lëndën **Dizajni dhe Analiza e Algoritmeve**, bazuar në
[sfidën e ESA-s për konstelacionet e komunikimeve kuantike](https://optimize.esa.int/challenge/spoc-2-quantum-communications-constellations/About).

Projekti kërkon një përafrim të frontit Pareto për dy konstelacione
Walker që mundësojnë komunikimin ndërmjet shtatë anijeve-amë dhe
katër roverëve.

## Problemi

Një zgjidhje përmban 20 variabla: 10 reale dhe 10 të plota.
Minimizohen dy objektiva:

- **f1:** kostoja mesatare e komunikimit.
- **f2:** kostoja e infrastrukturës.

Zgjidhjet duhet të respektojnë kufijtë e variablave dhe kufizimet
e distancave ndërmjet roverëve dhe ndërmjet satelitëve.

Cilësia e frontit matet me **hypervolume** ndaj pikës referuese
**(1.2, 1.4)**. Në rezultatet e paraqitura përdoret HV × 10000.

## Përmbajtja

- Vlerësuesi zyrtar dhe vlerësuesi i përshpejtuar FastUDP.
- Arkivi Pareto dhe llogaritja e hypervolume-it në 2D.
- Përzgjedhja e deri në 100 pikave me programim dinamik.
- Random Search, shuma e peshuar me greedy, NSGA-II, MOEA/D,
  MHACO, SMS-EMOA dhe MA-SW.
- Kërkim me ishuj paralelë dhe migrim.
- Përzgjedhje optimale e roverëve për konstelacione të fiksuara.
- Eksperimente krahasimi, analizë statistikore dhe matje kohore.
- Dashboard interaktiv që hapet lokalisht pa internet.

## Rezultatet kryesore

Krahasimi përmban 110 ekzekutime me nga 100,000 vlerësime.
Tabela paraqet hypervolume-in mbi frontet e ruajtura me deri në
100 pika.

| Algoritmi | Ekzekutime | HV × 10000, mesatarja ± devijimi standard |
|---|---:|---:|
| MA-SW | 30 | 6338.4 ± 19.3 |
| NSGA-II | 30 | 6321.9 ± 21.5 |
| SMS-EMOA | 10 | 6269.4 ± 41.8 |
| Shuma e peshuar + greedy | 10 | 6266.9 ± 27.4 |
| MOEA/D | 10 | 6188.4 ± 40.7 |
| MHACO | 10 | 5913.9 ± 20.1 |
| Random Search | 10 | 5850.5 ± 14.6 |

MA-SW ka mesataren më të lartë në këto eksperimente. Avantazhi
ndaj NSGA-II është rreth 0.26%; rezultatet statistikore dhe
kufijtë e këtij krahasimi duhen interpretuar për protokollin e testuar.

- [Përmbledhja statistikore](results/tables/summary.md)
- [Rezultatet statistikore në JSON](results/tables/summary.json)

Fajlli i përgatitur për dorëzim përmban **100 zgjidhje fizibile**,
të rivlerësuara me kodin zyrtar:

- **Pikëzimi zyrtar:** −6442.042751302678.
- **HV × 10000:** 6442.042751302678.

Rezultati përfundimtar u përditësua pas një kërkimi shtesë me
afat 10-orësh, me dy procese MA-SW dhe vazhdim nga arkivi ekzistues.

Ekzekutimi zgjati rreth 10.00044 orë dhe kreu 36,224,336 vlerësime
të reja në 59 raunde. Hypervolume-i i kandidatit u rrit nga
6434.922387973795 në 6442.042751302678, në shkallën HV × 10000.

Të 100 zgjidhjet u rivlerësuan me kodin zyrtar.

- [Konfigurimi](results/refinement_10h/run_config.json)
- [Koha reale](results/refinement_10h/execution.json)
- [Verifikimi i kandidatit](results/refinement_10h/validation.json)

Arkivi fillestar ruhet në `results/final/archive.json`.
Analiza dhe dashboard-i përdorin `results/final/current_archive.json`
për rezultatin aktual dhe historinë kumulative të kërkimit.

[Fajlli i dorëzimit](results/submission.json) ·
[Verifikimi zyrtar](results/tables/submission_verification.json)

`results/refinement` ruan eksperimentin paraprak të përmirësimit.
Rezultatet e ekzekutimit 10-orësh ruhen në `results/refinement_10h`;
kandidati i verifikuar nga ky ekzekutim është vendosur në
`results/submission.json`.

## Struktura

```text
qcc/                       Algoritmet, vlerësuesit dhe arkivi Pareto
experiments/               Skriptet e eksperimenteve dhe analizës
data/spoc2/constellations/  Të dhënat e vendeve të roverëve
vendor/original/           Kodi zyrtar i problemit
vendor/compat_fallback/    Shtresa e përputhshmërisë për përdorim të kufizuar
results/runs/              Rezultatet e krahasimit të algoritmeve
results/final/             Arkivi i kërkimit përfundimtar
results/refinement/        Rezultatet e kërkimit shtesë
results/tables/            Statistikat dhe raportet e verifikimit
results/figures/           Grafikët
report/dashboard.html      Dashboard-i i gjeneruar
tools/vendor/              Biblioteka JavaScript e dashboard-it
results/refinement_10h/    Ekzekutimi 10-orësh dhe kandidati i verifikuar
```

## Mjedisi i ekzekutimit

Mjedisi i plotë përcaktohet në `environment.yml`, me Python 3.11,
pygmo, pykep, Numba dhe bibliotekat e tjera të projektit.

Nga folderi kryesor i repository-t, me Conda të instaluar:

```powershell
conda env create -p ./env -f environment.yml
conda activate ./env
```

Kontrolli i varësive kryesore:

```powershell
python -c "import numpy, numba, pygmo, pykep, cma; print('OK')"
```

Alternativisht, me Micromamba të instaluar:

```powershell
micromamba create -y -p ./env -f environment.yml
micromamba run -p ./env python -c "import pygmo, pykep, cma; print('OK')"
```

`requirements.txt` përmban varësitë bazë, por nuk zëvendëson
mjedisin e plotë të `environment.yml`. Për eksperimentet e plota
përdoret pykep real nga mjedisi Conda/Micromamba.

Komandat e mëposhtme ekzekutohen nga rrënja e repository-t,
me mjedisin e aktivizuar. Me Micromamba, para komandës `python`
përdoret `micromamba run -p ./env`.

## Ekzekutimi i vogël i krahasimit

```powershell
python -B experiments/run_comparison.py --budget 1000 --seeds 1 --procs 2 --out results/smoke_comparison
```

Kjo provon shtatë algoritmet me një buxhet të vogël.

Për eksperimente të reja përdoret një folder tjetër daljeje.
Skripti anashkalon fajllat që ekzistojnë; emri i fajllit nuk
përfshin buxhetin.

## Verifikimi

Krahasimi i FastUDP me vlerësuesin zyrtar:

```powershell
python -B experiments/verify_fast_udp.py --n 100 --procs 2
```

Skripti shton raste kufitare dhe përditëson raportin
`results/tables/verify_fast_udp.json`.

Verifikimi i fajllit të dorëzimit:

```powershell
python -B experiments/verify_submission.py --procs 2
```

Ky rivlerëson vektorët me kodin zyrtar dhe përditëson
`results/tables/submission_verification.json`.

## Analiza dhe dashboard-i

Gjenerimi i statistikave dhe grafikëve:

```powershell
python -X utf8 -B experiments/analyze.py
```

Gjenerimi i dashboard-it nga rezultatet e ruajtura:

```powershell
python -X utf8 -B experiments/build_dashboard.py
```

Hapja në Windows PowerShell:

```powershell
Start-Process ./report/dashboard.html
```

Dashboard-i përmban bibliotekën Plotly dhe të dhënat brenda
HTML-së. GitHub e shfaq si fajll burimor; për ndërveprim hapet
lokalisht në browser.

## Kërkimi përfundimtar dhe eksperimentet shtesë

- `experiments/run_final.py`: kërkimi me ishuj dhe migrim.
- `experiments/run_refinement.py`: përmirësimi shtesë me raunde.
- `experiments/landscape.py`: prerjet e peizazhit të objektivit.
- `experiments/structure_test.py`: kërkimi strukturor mbi faza.
- `experiments/structure_exploit.py`: krahasimi me faza dhe CMA-ES.
- `experiments/evolution_snapshots.py`: regjistrimi i frontit gjatë kërkimit.
- `experiments/timing_scaling.py`: matjet e shkallëzimit.

Skriptet e kërkimit mund të vazhdojnë nga arkivat ekzistuese
dhe t'i përditësojnë ato. Skriptet e analizës mund të rigjenerojnë
raportet dhe grafikët.

Gjenerimi i një fajlli të ri dorëzimi:

```powershell
python -B -m qcc.make_submission
```

Kjo komandë përzgjedh pika nga arkivi, i rivlerëson zyrtarisht
dhe mbishkruan `results/submission.json` dhe raportin përkatës.

## Kufizimet dhe riprodhueshmëria

- Përputhja e FastUDP është verifikuar në rastet e testuara;
  nuk përbën provë për çdo hyrje të mundshme.
- Kohët dhe raportet e përshpejtimit varen nga kompjuteri
  dhe versionet e bibliotekave.
- Eksperimentet me afat kohor mund të japin rezultate të
  ndryshme sipas planifikimit të proceseve.
- Statistikat përmbledhin rezultatet e ruajtura; jo çdo
  eksperiment historik është rigjeneruar me versionin aktual.
- Minimumet lokale të vrojtuara dhe matjet e kohës nuk
  zëvendësojnë prova teorike.
- Fajlli i dorëzimit në repository nuk nënkupton dorëzim
  automatik në platformën e ESA-s.

## Burimi i problemit

Modeli dhe kodi zyrtar i problemit vijnë nga sfida ESA SpOC 2.
Kodi përkatës ruhet në `vendor/original`; implementimet e
kërkimit dhe analizës ndodhen në `qcc` dhe `experiments`.