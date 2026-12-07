# Road Damage — mobile app (React Native / Expo)

Take a photo of a road with a phone (iPhone or Android) and get its condition from the project's models.
The phone sends the photo to the API running on the PC (`api/server.py`), which uses the same models,
road-only mode, Grad-CAM and interpretation as the Streamlit demo.

```
📱 Expo app ──photo──► 💻 FastAPI on the PC (same Wi-Fi) ──► 5 models + road segmentation + Grad-CAM
```

Screens: **Diagnostic** (one model, ★ = best test F1 in the current mode), **Comparer** (the 5 models,
agreement or "No majority"), **Réglages** (server address, road-only switch).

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

- `App.tsx` — header and bottom tabs.
- `src/screens.tsx` — Diagnostic, Comparer, Réglages.
- `src/api.ts` — calls to `/health`, `/predict`, `/compare`.
- `src/components.tsx` — photo picker, class badge, probability bars, images, interpretation text.
- `src/settings.tsx` — server address and road-only switch, saved on the phone.
