# Road Damage — mobile app (React Native / Expo)

Take a photo of a road with a phone (iPhone or Android) and get its condition from the project's models.
The phone sends the photo to the API running on the PC (`api/server.py`), which uses the same models,
road-only mode, Grad-CAM and interpretation as the Streamlit demo.

**Demo video:** [`demo/road_damage_mobile_demo.mp4`](demo/road_damage_mobile_demo.mp4)

```
📱 Expo app ──photo──► 💻 FastAPI on the PC (same Wi-Fi) ──► 5 models + road segmentation + Grad-CAM
```

Screens: **Diagnostic** (one model, ★ = best test F1 in the current mode: class, confidence, severity scale,
probabilities, road-only view, Grad-CAM, interpretation), **Comparer** (the 5 models, vote bar, agreement or
"No majority"), **Réglages** (theme, language, road-only switch, server address).

- **Light / dark mode:** Auto (follows the phone), Light or Dark — also the sun/moon button in the header.
- **French / English:** the whole interface and the interpretation sentences (built on the phone from the
  server's numbers, with the same rules as `app/interpret.py`) — also the FR/EN button in the header.

## Run it

1. **API on the PC** (project root, with the trained runs in `models/` and `models_road/`):
   ```powershell
   .venv\Scripts\python.exe -m api.server
   ```
   The first time, allow Python on **private networks** when the Windows firewall asks.
2. **App** (in `mobile/`, Node 20+):
   ```powershell
   npm install
   npx expo start
   ```
3. **Phone:** install **Expo Go** (App Store / Play Store), connect to the **same Wi-Fi** as the PC and scan
   the QR code (iPhone: Camera app; Android: Expo Go). On iPhone, allow *Local network* for Expo Go.
4. In **Réglages**, set the server address to `http://<PC IPv4>:8000` (`ipconfig` → IPv4 address) and press
   *Enregistrer et tester*.

`npx expo start --web` runs the same app in a browser (use `http://localhost:8000` as server).

## Code

- `App.tsx` — gradient header (language and theme buttons) and bottom tabs.
- `src/screens.tsx` — Diagnostic, Comparer, Réglages.
- `src/api.ts` — calls to `/health`, `/predict-json`, `/compare-json` (photo sent as base64 JSON).
- `src/components.tsx` — photo picker, class badge, severity scale, probability bars, segmented control…
- `src/i18n.ts` — French / English texts and interpretation rules.
- `src/theme.ts` — light and dark palettes, class colours.
- `src/settings.tsx` — server address, road-only switch, theme and language, saved on the phone.
