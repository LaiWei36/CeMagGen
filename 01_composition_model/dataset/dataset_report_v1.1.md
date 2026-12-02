# Dataset build report — Comp-Broad and Magnet-NNk (V1.1 spec)

Sources used: mp, jarvis, nemad, curated, magndata, oqmd, aflow. Caps: 2-4 elements, <= 40 atoms. DFT moment gate: >= 0.5 uB/magnetic atom.

## 1. Actual sizes

- Merged unique canonical compositions: **410260**
- **Comp-Broad: 401582** compositions
- **Magnet-NNk: 24112** compositions
- 4f entries flagged for review (excluded only by DFT gate): 119640
- Compounds-only floor (MIN_ELEMENTS=2): excluded 80 unary compositions from Comp-Broad, 8 from Magnet-NNk (kept in merged data as unit-sanity anchors)

## Ordering overrides (higher-rank source displaced a DIFFERENT lower-rank experimental ordering)

- Total overrides: 112
- MAGNDATA FiM over NEMAD AFM: 39
- MAGNDATA FiM over NEMAD FM: 28
- MAGNDATA AFM over NEMAD FM: 25
- MAGNDATA FM over NEMAD AFM: 9
- MAGNDATA AFM over NEMAD FiM: 4
- MAGNDATA FM over NEMAD FiM: 3
- MAGNDATA FiM over NEMAD NM: 2
- MAGNDATA FiM over CURATED FM: 1
- MAGNDATA AFM over CURATED FM: 1

## 2. Canonicalization funnel (per source)

| Source | raw | kept | parse_error | invalid_element | excluded_element | element_cap | atom_cap/approx |
|---|---|---|---|---|---|---|---|
| AFLOW | 58426 | 57865 | 0 | 0 | 396 | 0 | 165 |
| CURATED | 2500 | 1415 | 0 | 0 | 10 | 552 | 523 |
| JARVIS | 93902 | 89787 | 0 | 0 | 1961 | 2118 | 36 |
| MAGNDATA | 2176 | 1974 | 4 | 0 | 11 | 135 | 52 |
| MP | 132610 | 127373 | 0 | 0 | 1587 | 0 | 3650 |
| NEMAD | 67580 | 37351 | 15647 | 0 | 175 | 7153 | 7254 |
| OQMD | 815329 | 751212 | 5 | 0 | 63860 | 0 | 252 |

## Comp-Broad composition statistics

- Element-count distribution: 2: 24091 (6.0%); 3: 282239 (70.3%); 4: 95252 (23.7%)
- Atom-count: min 2, median 4, p90 11, max 40; <=20 atoms: 391291 (97.4%)
- Top elements: O (56400), Cu (25676), Li (24139), Fe (23964), Mn (23565), Ni (23528), Co (23465), Mg (22553), Cr (21421), B (20287), Si (20212), Zn (19851), Al (19619), As (19617), Ge (19062), Ba (18860), Sn (18532), Ga (18230), V (18073), Na (18069)
- Ce-containing: 12642
- Within {Ce,Co,Fe,Cu} only: 70
- RE-TM (4f + Fe/Co/Ni): 14237

## Magnet-NNk composition statistics

- Element-count distribution: 2: 2123 (8.8%); 3: 12016 (49.8%); 4: 9973 (41.4%)
- Atom-count: min 2, median 12, p90 29, max 40; <=20 atoms: 19182 (79.6%)
- Top elements: O (9894), Fe (6922), Mn (5673), Co (4775), Cr (2939), Ni (2863), Li (2285), Gd (1770), Mg (1731), Si (1601), P (1522), S (1436), Ce (1383), Al (1379), Eu (1341), F (1274), Cu (1273), Ge (1036), N (1028), B (1019)
- Ce-containing: 1383
- Within {Ce,Co,Fe,Cu} only: 66
- RE-TM (4f + Fe/Co/Ni): 3343

## Magnet-NNk labels

- Gate path: dft_moment: 16096 (66.8%); experimental: 8016 (33.2%)
- Experimental ordering: (moment-gate only): 16096 (66.8%); FM: 7481 (31.0%); FiM: 535 (2.2%)
- Tc coverage: 6526 of 24112 (27.1%); median 265 K; buckets: 100-300K: 1648 (25.3%); 300-600K: 1859 (28.5%); <100K: 1940 (29.7%); >600K: 1079 (16.5%)
- Moment per magnetic atom (uB): median 2.00, p90 5.04, max 21.00 (n=18343)
- Moments > 12.0 uB/magnetic atom (physically suspect — max real 4f ~10.6): 8 -> written to suspect_moments.csv for review (never silently dropped)
- 4f-flagged entries in Magnet-NNk: 8927

## Holdout phases (targeted recovery test)

- CeCo5: present in ['AFLOW', 'CURATED', 'JARVIS', 'MP', 'NEMAD', 'OQMD']; carved out
- Ce2Co17: present in ['CURATED', 'JARVIS', 'MP', 'NEMAD', 'OQMD']; carved out
- CeCo3: present in ['CURATED', 'JARVIS', 'MP', 'NEMAD', 'OQMD']; carved out
- Ce2Co7: present in ['CURATED', 'MP', 'NEMAD', 'OQMD']; carved out
- CeCo2: present in ['AFLOW', 'CURATED', 'JARVIS', 'MP', 'OQMD']; carved out
- CeFe2: present in ['AFLOW', 'CURATED', 'JARVIS', 'MP', 'NEMAD', 'OQMD']; carved out
- Ce2Fe17: present in ['AFLOW', 'JARVIS', 'MP', 'NEMAD', 'OQMD']; carved out

## Unit sanity (verify after first real pull)

- Fe: expected ~2.2 uB/mag-atom (bcc Fe ~2.2); loaded -> AFLOW: 3.00, JARVIS: 2.15, MP: 5.29
- Co: expected ~1.7 uB/mag-atom (hcp Co ~1.6-1.7); loaded -> AFLOW: 1.80, JARVIS: 1.57, MP: 1.84
- Ni: expected ~0.6 uB/mag-atom (fcc Ni ~0.6); loaded -> AFLOW: 0.82, JARVIS: 0.62, MP: 0.71
- Gd: expected ~7.5 uB/mag-atom (hcp Gd ~7.3-7.6); loaded -> AFLOW: 7.89, MP: 7.95
- Fe3O4: expected ~1.37 uB/mag-atom (magnetite ~4.1 uB/f.u. over 3 Fe); loaded -> AFLOW: 4.00, JARVIS: 1.93, MP: 2.00
