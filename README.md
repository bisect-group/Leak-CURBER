# Leak-CURBER project page

Static site. It has no build step.

## Preview

```
python -m http.server
```

Open http://localhost:8000.

## Refresh the data

```
python scripts/sync_data.py && python scripts/sync_data.py --check
```

Data sources:

- k_cat, K_M, K_i, K_d and EC50 come from the longtables `tab:kinetic_detailed_combined` and `tab:binding_detailed_combined` in the camera-ready tex.
- IC50, enzyme classification, enzyme retrieval, forward prediction and retrosynthesis come from the result CSVs. IC50 also gets the tex rows its CSV lacks, such as `Original,BIND`.

The sync command writes `data/results/*.csv` and `index.json`. It also fills the stat cards in `data/facts.json` from those CSVs. Each card is a spec: task, metric, method, `from_split`, `to_splits` and an optional `paper_reported` flag.

`--check` exits with a non-zero code when one of these fails:

- The scale numbers in `facts.json` match Table 1 of the paper, and the paper says 10 databases, ten subtasks and seventeen baselines.
- Every CSV parses and has Split and Method columns.
- The five tex-sourced CSVs equal a fresh parse of the tex, and the IC50 CSV has every tex row.
- Every stat card equals the values in `data/results/`.
- Page tables and notes carry `data-tex="label ..."`. Each number with a decimal point, a comma or three digits must occur in the tex of those labels (a table, or the section after a `\label`). The explorer takeaway has no fixed numbers. `explorer.js` builds it from the CSV rows on screen.

Set the paths with arguments or env vars: `--src` or `LC_RESULTS_SRC` (result CSV folder), `--tex` or `LC_TEX` (camera-ready tex). Run `python scripts/sync_data.py -h` for all options.

## Panel navigation

The seven sections (`#tldr`, `#problem`, `#dataset`, `#splits`, `#setup`, `#results`, `#use`) are horizontal panels, and `static/js/panels.js` slides between them. Any `#id` in a panel, such as `#multimodal`, opens that panel and scrolls to the id. Without JavaScript, or in print, the sections stack.

## Dependencies and theme

The page loads no CDN files. KaTeX and Chart.js live in `static/vendor/`. Bulma and Font Awesome are gone, and the only font is Inter.

The theme toggle saves `dark` or `light` in `localStorage` under the key `theme`. The BiSECt lab site uses the same key, so the choice carries over between the two sites. Without a saved choice, the page follows the system theme.

## Layout

```
index.html            page (tables are static HTML checked by data-tex, not read from facts.json)
static/css/site.css   tokens, light and dark theme, layout
static/css/figures.css  figure and explorer styles
static/js/panels.js   panels, sticky tab bar, hash links, previous and next buttons
static/js/facts.js    fills numbers and stat cards from data/facts.json, theme toggle, BibTeX copy
static/fonts/         Inter 300, 400, 500 and 600 (woff2) with its licence
static/vendor/        KaTeX and Chart.js, served from this repo
static/js/figures.js  figures
static/js/explorer.js results explorer
static/js/splits-demo.js  split animation
static/img/           logos, overview figure, favicon
data/facts.json       every number shown outside the explorer
data/results/         result CSVs and index.json
scripts/sync_data.py  data sync and check
```
