# Report material

- `BTP_Progress_Report.docx` / `.pdf`: the 2-page progress report (comparison with the reference paper, both locked tests, round 2).
- The figures (`fig_*.png`) and the scripts that draw them: `make_figures_v2.py` (from `../results` and `../output`), `make_figures_deck.py`, `make_figures_examples.py` (example lung crops and tiles, from `../output/patches_grid_ts2`), `make_figure_density.py`. `build_report2.js` builds the report with the `docx` package (`npm install docx image-size`); `word_pdf.ps1` renders it with Microsoft Word (Windows only).
- The figures and the report numbers come from `../results/results.csv`; every number there is checked against its log by `../src/build_results_table.py`.
- The thesis, the review deck and the plain-language handover summary are not part of this public copy.
