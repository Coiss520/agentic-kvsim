# Submission assets

These files are working-draft figures for the Track 3.2 submission.  They
contain only this project's aggregate results and no registration/private
information.

| File | Purpose |
| --- | --- |
| `architecture.svg` | Editable pipeline diagram: AgentX source → session recovery → cache/message traces → simulators/replayer → error-grid gate. |
| `architecture.png` | 1280×850 render of the architecture for slide use. |
| `local_error_grid.svg` | Editable four-policy × three-capacity error table/KPI panel generated from the current local grid. |
| `local_error_grid.png` | 1120×545 render for slide use. |

The PNGs were rendered with headless Microsoft Edge from the SVGs.  The
`local_error_grid` figure is a snapshot generated from
`submissions/error-grid.csv` and `submissions/error-grid-summary.json` on
2026-12-21; if the official grid is rerun, regenerate the figure from the new
CSV/JSON.  The current figure is local calibration (Qwen2.5-0.5B, context
40,960 override, output length 1), not an official hidden-model score.

No third-party images, fonts, or logos are embedded; the SVGs use system fonts.
