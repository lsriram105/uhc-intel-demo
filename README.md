# UHC Health Intelligence · public health AI demo

A multi-page **Dash** app for the *AI in Practice* session (DOH Mindanao-wide Capacity Development
Colloquium, Davao City). It shows how predictive modelling and explainable risk scoring turn fragmented
health data into decisions, using the Zamboanga Peninsula's 71 LGUs.

> **All data is synthetic** and labelled as such on every page. LGU boundaries are real (PSA/NAMRIA);
> every number attached to them is simulated with a fixed seed. Nothing here is real IQVIA, DOH or
> PhilHealth data.

| Page | Public health question | What the AI does |
|---|---|---|
| **Overview** | – | Region map (risk score, missed TB, dengue status, service gaps, poverty) and live headline per question |
| **Discover** | Who needs care? | Validates the provider universe: 7 rules, fuzzy duplicate detection, Isolation Forest anomalies, each with a reason code. Coverage maps use clean records only |
| **Assess** | How big is the need? | Gradient boosting (Poisson) learns TB yield from 780 portable CXR + AI screening events and estimates expected vs notified cases per LGU, with an 80% range. What-if slider for case detection |
| **Anticipate** | What is coming? | Dengue early warning: endemic channel per LGU plus a 1-4 week forecast (Poisson GBM, negative-binomial range). Backtest against a naive baseline shown on the page |
| **Prioritize** | Where do we act first? | Transparent weighted risk index (you set the weights), stacked explanation per LGU, allocation of scarce teams with an optional GIDA equity floor |
| **Integrity** | Can we trust the records? | Five-step member de-duplication (mirrors the IQVIA × Artivatic.ai PhilHealth pilot): exact duplicates removed, possible matches routed to a human review queue with merge / keep / escalate |
| **Data & method** | – | Architecture, tables, guardrails |

The app runs **fully offline**: fonts, map basemap and Plotly are bundled, and maps need no tile server.
If the venue Wi-Fi fails, run it from a laptop.

---

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py                                          # http://127.0.0.1:8050
```

The first start trains the models (about 10-15 s) and caches them in `data/model_cache/`. Later starts
take a few seconds. To regenerate the synthetic data: `python scripts/generate_data.py`, then
`python scripts/train_models.py`. Tests: `pip install pytest && pytest -q`.

## Deploy to Azure

### Option A: Azure App Service (simplest)

```bash
az login
az group create --name rg-uhc-demo --location southeastasia

# from the project folder; name must be globally unique
az webapp up --name uhc-intel-demo-<yourname> --resource-group rg-uhc-demo \
  --runtime "PYTHON:3.12" --sku B2 --location southeastasia

az webapp config set --resource-group rg-uhc-demo --name uhc-intel-demo-<yourname> \
  --startup-file "bash startup.sh" --always-on true
az webapp config appsettings set --resource-group rg-uhc-demo --name uhc-intel-demo-<yourname> \
  --settings SCM_DO_BUILD_DURING_DEPLOYMENT=true WEBSITES_CONTAINER_START_TIME_LIMIT=600
az webapp restart --resource-group rg-uhc-demo --name uhc-intel-demo-<yourname>
```

Open `https://uhc-intel-demo-<yourname>.azurewebsites.net`. Re-deploy after changes with the same
`az webapp up` command, or push to GitHub with `.github/workflows/azure-webapp.yml` (instructions at
the top of that file).

* **B2** (2 cores) keeps the maps snappy for a live audience; B1 works but is slower. Scale down after the event.
* **Always On** avoids a cold start in front of the room. Open the site once beforehand anyway.
* To keep it private, add sign-in: Portal → your web app → *Authentication* → *Add identity provider* →
  *Microsoft*. Only people in your Entra ID tenant can then open it.

### Option B: container (Azure Container Apps or App Service for Containers)

```bash
az containerapp up --name uhc-intel-demo --resource-group rg-uhc-demo \
  --location southeastasia --source . --ingress external --target-port 8000
```

The `Dockerfile` installs the pinned requirements and trains the models at build time, so containers
start in seconds.

## Connecting real data later

The app reads tables only through `uhcdemo/datasource.py`. Switch backends with environment variables
(App Service → *Configuration* → *Application settings*):

| `DATA_BACKEND` | Also set | Reads |
|---|---|---|
| `local` (default) | – | `data/synthetic/*.csv` |
| `azure_blob` | `AZURE_STORAGE_ACCOUNT_URL` (managed identity) or `AZURE_STORAGE_CONNECTION_STRING`; `AZURE_STORAGE_CONTAINER`, `AZURE_STORAGE_PREFIX` | `<prefix>/<table>.parquet` or `.csv` |
| `sql` | `SQL_CONNECTION_URL` (SQLAlchemy URL, e.g. Azure SQL), `SQL_SCHEMA` | `<schema>.<table>` |

Uncomment the optional packages in `requirements.txt` for those backends. Keep the column names of the
synthetic CSVs when you map real extracts (IQVIA provider data, DOH NHFR, PIDSR, NTP, PhilHealth) onto
the six tables: `lgus`, `facilities`, `tb_screening`, `tb_notifications`, `dengue_weekly`, `members`.
Real member data must stay masked, inside an approved environment, under the Data Privacy Act.

## Project layout

```
app.py                     Dash entry point (server = app.server for gunicorn)
pages/                     One file per workspace (Dash Pages)
uhcdemo/datasource.py      Data access: local CSV | Azure Blob | SQL
uhcdemo/engine.py          Runs all models once, caches results and trained models
uhcdemo/models/            facility_quality, tb_burden, dengue_forecast, risk_index, dedup
uhcdemo/theme.py, ui.py    Colours, chart template, maps, shared components
assets/                    CSS, bundled Inter font, Plotly basemap (offline)
data/geo/                  Zamboanga Peninsula LGU boundaries (71 LGUs)
data/synthetic/            Generated tables + manifest.json
scripts/                   generate_data.py, train_models.py, prepare_geo.py
startup.sh, Dockerfile     Azure start command / container build
```

## Credits and licences

* LGU boundaries: PSA/NAMRIA via [faeldon/philippines-json-maps](https://github.com/faeldon/philippines-json-maps) (MIT)
* Inter font: SIL Open Font License (`assets/fonts/LICENSE-OFL.txt`)
* World basemap: Natural Earth via sane-topojson (`assets/topojson/LICENSE`)
* Icons: drawn in the style of Lucide (ISC)
