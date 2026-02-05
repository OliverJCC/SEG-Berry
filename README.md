# SEG-Berry

App Streamlit para segmentación y medición de área (ANTES/DESPUÉS) usando MobileSAM + ROI por 4 ArUco (40mm).

## Estructura
- `app/app.py`: app principal
- `external/MobileSAM`: submódulo
- `weights/mobile_sam.pt`: checkpoint (no versionado)
- `data/`: salidas generadas (no versionadas)

## Setup (Windows)
```bat
python -m venv venv
.\venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt

git submodule update --init --recursive
pip install -e external/MobileSAM
