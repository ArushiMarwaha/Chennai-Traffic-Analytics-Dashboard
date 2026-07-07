# CUMTA Live Dashboard — Setup & Deployment Guide

## 1. What changed
The CSV file-uploader was replaced with a live PostgreSQL data layer. Three new pieces sit at the top of `app_dashboard_t2.py`, right after the CSS block:

- `get_db_engine()` — a `@st.cache_resource` pooled SQLAlchemy engine (`psycopg2` driver), with `pool_pre_ping` and a `SELECT 1` health check so bad credentials fail immediately instead of hanging.
- `load_telemetry_data(window_label)` — a `@st.cache_data` (15-min TTL) function that runs one joined SQL query across `segments_ref`, `freeflow_baseline`, `routes_results`, `aqi_results`, `weather_results`, and `elevation_results`, filtered by the sidebar's rolling window, and reshapes the result into **the exact same column names** the original CSV build used (`segment_uid`, `corridor_name`, `travel_time_index_tti`, `indexes_aqi`, etc.).
- `fetch_last_sync_timestamp()` — powers the sidebar's "Last Sync Database Timestamp" line, checking `collection_cycles` → `pipeline_checkpoint` → newest `routes_results` row, in that order.

Everything below that (all 11 diagnostic tabs, every chart, every formula) is **untouched** — it was already written against those column names, so it works unmodified against live data.

## 2. Schema assumptions to double-check
Your spec described 8 of the 9 tables in detail; a couple of fields I had to guess the exact name for. Before running against your real warehouse, open `_TELEMETRY_QUERY_TEMPLATE` in the script and confirm:

| Assumed column | Table | If your real column differs |
|---|---|---|
| `el.elevation_gradient` | `elevation_results` | Swap in your actual slope/gradient column name |
| `aq.collected_at_utc`, `w.collected_at_utc` | `aqi_results`, `weather_results` | Used to time-align these feeds to `routes_results` via `date_trunc('hour', ...)` |
| `pipeline_checkpoint.updated_at` | `pipeline_checkpoint` | Used only as a fallback for the sync-timestamp indicator; the primary source is `collection_cycles` |

`shapefile_segment_name` isn't a column in your schema, so it's derived as `UPPER(corridor_name) || '_' || sequence_order (zero-padded)` — this matches the naming pattern the original hypothesis tabs already parse (e.g. `..._002`, `..._018`).

Fields like `direction_track`, `network_layer_type`, `road_width_lanes`, `nearest_signal_dist_meters` aren't in your 9-table schema at all — the original script already synthesizes these downstream when absent, so that logic was left alone rather than invented on the SQL side.

## 3. Connect to your local PostgreSQL

**Option A — Streamlit secrets (recommended):**
Create `.streamlit/secrets.toml` next to the script:

```toml
[postgres]
host = "localhost"
port = "5432"
dbname = "cumta_traffic"
user = "postgres"
password = "your_local_password"
```

**Option B — environment variables:**

```bash
export PG_HOST=localhost
export PG_PORT=5432
export PG_DBNAME=cumta_traffic
export PG_USER=postgres
export PG_PASSWORD=your_local_password
```

## 4. Run it

```bash
pip install -r requirements.txt
streamlit run app_dashboard_t2.py
```

Use the sidebar's **🔄 Refresh Operations Dashboard** button any time to bypass the 15-minute cache and force a fresh query; the rolling-window dropdown (30/45/60 days/Lifetime) re-filters every tab.

## 5. Deploy
See `setup_and_deploy_flow.mermaid` for the full visual flow. Short version:
- **Streamlit Community Cloud**: push to GitHub, connect the repo, paste the same `[postgres]` block into the app's *Secrets* panel, and point `host` at a publicly reachable Postgres instance (e.g. a managed DB like RDS, Supabase, or Neon — a laptop's `localhost` won't be reachable from the cloud).
- **Docker / VM**: build an image with `requirements.txt`, pass `PG_*` as environment variables at `docker run` time, and make sure the DB's firewall/security group allows inbound traffic from wherever the app runs.
