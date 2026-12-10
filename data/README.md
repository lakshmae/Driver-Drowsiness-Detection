# Data Directory

Raw datasets are excluded from Git via `.gitignore` and stored under `data/raw/`:

| Dataset | Archive | Target Path | Purpose |
|---|---|---|---|
| **MRL Eye Dataset** | `archive (7).zip` | `data/raw/mrl/` | Primary CNN eye-state training, validation, and testing (`84,898` PNG images) |
| **CEW Dataset** | `archive (5).zip` | `data/raw/cew/` | Facial image inspection & eye-crop verification (`1,192` images) |
| **Simuletic DMS Dataset** | `archive (6).zip` | `data/raw/dms/` | Labeled video sequences, frame-level eye-state evaluation, and live/video demo |

Run extraction & inspection:

```powershell
python scripts/extract_datasets.py
python scripts/inspect_datasets.py
```
