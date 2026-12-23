# Clustering Studio

A standalone professional Streamlit web application rebuilt from `textmining_clust_app.py`. The original upload is preserved as `original_source.py` for reference; start the improved app with `app.py` or `run.py`.

## Features

- Explore K-Means, Mini-batch K-Means, Agglomerative clustering, and DBSCAN.
- Keep text features sparse; reduce to bounded latent features for hierarchical clustering.
- Compare k values using a cosine silhouette curve and an inertia curve.
- Inspect a selectable Plotly map made from the fitted features, rather than a refitted plotting sample.
- Read cluster profiles, genuine average TF-IDF terms, and representative documents.
- Rename topics and search for similar documents.
- Assign new single or batch documents with fitted K-Means models.
- Compare with a reference label column using ARI/NMI without training on those labels.
- Download topic profiles, named cluster assignments, map coordinates, and settings while retaining all original input columns.

## Quick start

Use **Python 3.12 (64-bit)**. Python 3.12.16 was tested. Internet is needed for the initial Python dependency installation.

**Windows:** extract the whole folder, install Python 3.12 from [python.org](https://www.python.org/downloads/), then double-click `Start_Windows.bat`. It creates a virtual environment and installs missing base packages. Keep the console open while using the app.

**macOS / Linux:** open Terminal in this folder and run:

```bash
bash start_macos_linux.sh
```

**Manual setup (all systems):**

```bash
python -m venv .venv
```

Activate `.venv` with `.venv\Scripts\activate` on Windows Command Prompt, or `source .venv/bin/activate` on macOS/Linux. Then run:

```bash
python -m pip install -r requirements.txt
python run.py
```

Open **http://localhost:8502**. Stop with `Ctrl+C`. If the port is occupied:

```bash
python run.py --port 8602
```

You can also use `python -m streamlit run app.py --server.port 8502`. The `run.py` launcher works from any current directory; direct Streamlit commands should be run inside this app folder so its theme configuration is loaded.

## Data workflow

1. Start with the bundled **synthetic** support tickets, or open **Data workspace** and load CSV/Excel or a public HTTPS CSV URL.
2. Select the text column. The first Excel worksheet is used.
3. Choose cleaning options and edit the draft table. Click **Apply workspace** to activate changes.
4. Inspect Overview, then open **Experiments**.
5. Review outputs and export what you want to keep. Results persist during the session, but uploads and trained runs are not saved to a database.

Cleaning preserves Unicode letters and offers English, Malay, combined, custom, or no stop-word removal. Missing values are removed before string conversion. Duplicate cleaned documents are consolidated.

The demo is templated synthetic data for teaching, not a real benchmark. Its scores cannot establish real-world performance. CSV exports protect cells that look like spreadsheet formulas; an apostrophe may be added to a literal formula-like text.

Files must be smaller than 15 MB; table workspaces accept up to 20,000 rows. CSV URL loading is explicit, uses time/size limits, and rejects local/private destinations at every redirect. A hosted multiuser deployment should also enforce infrastructure-level egress restrictions against DNS rebinding.

Agglomerative clustering is limited to 2,500 documents and always uses bounded latent features; DBSCAN is limited to 4,000 documents. Silhouette uses up to 1,000 non-noise documents, retaining representatives of each cluster. It is undefined for fewer than two groups or for one document per group. DBSCAN label `-1` means noise. A 2D map can hide higher-dimensional structure; interpret it alongside terms and representative documents.

Changing your draft dataset does not change the active run until you apply the workspace. Reference-label agreement uses the exact raw dataset associated with the active workspace. Labels are aligned by source row IDs; they are never used to learn clusters.

## Deployment

A Docker configuration is included:

```bash
docker build -t clustering-studio .
docker run --rm -p 8502:8502 clustering-studio
```

Or deploy the folder to a Python host / Streamlit Community Cloud with `app.py` as the entry point and Python 3.12. This is a Python/Streamlit app and requires a running server; opening `app.py` as an HTML file will not run it. The app does not include account authentication. Use your host's access controls if the deployed workspace contains private data. The shared three-folder package includes Docker Compose to run all apps together on separate ports.

## Project files

| File / directory | Purpose |
| --- | --- |
| `app.py` | Streamlit entry point |
| `clustering_studio/app.py` | Page workflows and interactive controls |
| `clustering_studio/engine.py` | Core modeling / retrieval logic |
| `clustering_studio/text.py` | Unicode cleaning and fitted text features |
| `clustering_studio/io_utils.py` | Bounded inputs and safe exports |
| `clustering_studio/ui.py` | Shared visual components, bundled locally |
| `samples/` | Synthetic examples; no real personal records |
| `tests/` | Data, engine and Streamlit interaction checks |
| `.streamlit/config.toml` | App theme and upload limit |
| `requirements.txt` | Exact direct dependency versions used in testing |
| `run.py`, launchers | Local startup helpers |
| `Dockerfile` | Container deployment |

Each app is self-contained and has no dependency on its sibling folders.

## Validation

From this folder:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

**11 tests passed** on the tested Python 3.12 environment, including core behavior and Streamlit AppTest interactions. The shared delivery has 33 passing tests. These do not replace validation on your own data. Windows/macOS launchers and Docker configuration were inspected but not executed on those platforms. Optional RAG AI downloads and OCR are documented separately and were not run.

## Troubleshooting

- **No module named streamlit:** activate the environment and install `requirements.txt` with the same Python executable.
- **Only one class / very few documents:** choose a valid target column or add representative examples.
- **No terms remain:** lower minimum document frequency, remove fewer stop words, or check the text column.
- **Excel data is wrong:** export the desired worksheet as CSV or move it to the first worksheet.
- **PDF has no text:** it is probably scanned; run OCR first.
- **Results disappeared:** applying changed data, rebuilding the knowledge index, resetting the workspace, or ending the server session clears active results. Export them before doing so.

References: [Streamlit](https://docs.streamlit.io/) · [Scikit-learn data leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html) · [Text clustering](https://scikit-learn.org/stable/auto_examples/text/plot_document_clustering.html) · [Sentence Transformers](https://www.sbert.net/).
