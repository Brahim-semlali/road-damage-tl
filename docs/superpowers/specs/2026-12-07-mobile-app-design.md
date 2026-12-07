# Mobile app (React Native) — design

**Status:** approved 2026-12-07 (approach A: phone app + API on the PC).

## Why
Show the project on a phone: take a photo of a road and get its condition, as in the Streamlit demo, for the
meeting with the supervisor. Must work on iPhone and Android without a Mac.

## Approaches
- **A. Expo app + FastAPI server on the PC (chosen).** The phone sends the photo over the local Wi-Fi; the
  server reuses `app/inference.py`, `app/interpret.py` and `src/data/road_mask.py` (5 models, road-only mode,
  Grad-CAM, interpretation). Runs in Expo Go on iOS and Android.
- B. On-device ONNX: offline, but no Grad-CAM, no road segmentation without a new export, NFNet too large, needs
  a native build (Android Studio / Mac). Kept as a perspective.

## Design
- `api/server.py` (FastAPI, `python -m api.server`, host 0.0.0.0, port 8000, CORS open for Expo web):
  - `GET /health` → available models (road / full), default model per mode (best test F1).
  - `POST /predict` (multipart `image`, `model`, `road_only`) → label, probabilities, ms, road fraction,
    interpretation lines, Grad-CAM overlay and road view as base64 JPEG.
  - `POST /compare` (`image`, `road_only`) → one entry per model + comparison interpretation.
  - Models loaded once and cached; one lock around inference (single CPU).
- `mobile/` (Expo, TypeScript, no navigation library): tabs **Diagnostic**, **Comparer**, **Réglages**.
  Photo from camera or gallery (`expo-image-picker`); server address and road-only switch saved on the phone
  (`AsyncStorage`). UI in French; interpretation sentences come from the server (English, as in Streamlit).
- Tests: API with FastAPI TestClient on a tiny scratch run and a fake road segmenter.

## Left to the builder
Styling, error messages, image size sent (JPEG quality 0.7).
