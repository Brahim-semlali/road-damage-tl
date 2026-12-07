import type { CompareResult, ModelResult, PredictResult } from './api';
import { Lang, useSettings } from './settings';

const fr = {
  appTitle: 'Road Damage',
  appSubtitle: "État des routes par transfer learning",
  tabDiagnostic: 'Diagnostic',
  tabCompare: 'Comparer',
  tabSettings: 'Réglages',
  modeRoadTrained: 'Route seule · modèles entraînés sur la route',
  modeRoadFull: 'Route seule · modèles « image entière »',
  modeFull: 'Image entière',
  model: 'Modèle',
  bestHint: '★ meilleur F1 sur le jeu de test dans ce mode',
  pickTitle: 'Analyser une route',
  pickHint: "Prenez une photo de la chaussée ou choisissez-en une dans la galerie.",
  camera: 'Appareil photo',
  gallery: 'Galerie',
  change: 'Changer de photo',
  analysing: 'Analyse en cours…',
  analysingHint: 'Le premier appel charge les modèles sur le PC (≈ 10 s).',
  comparing: 'Les modèles analysent la photo…',
  confidence: 'confiance',
  probabilities: 'Probabilités',
  whatModelSees: 'Ce que voit le modèle',
  whatModelsSee: 'Ce que voient les modèles',
  roadOnlyView: 'Route seule',
  gradcam: 'Grad-CAM',
  gradcamHint: 'En rouge : les zones qui ont le plus compté dans la décision.',
  interpretation: 'Interprétation',
  severity: 'Gravité',
  votes: 'Votes des modèles',
  models: 'Modèles',
  error: 'Erreur',
  permDenied: 'Permission refusée',
  permCamera: "L'accès à l'appareil photo est nécessaire.",
  permPhotos: "L'accès aux photos est nécessaire.",
  unreadable: 'Photo illisible',
  unreadableMsg: 'Impossible de lire cette photo. Essayez-en une autre.',
  timeout: 'Le serveur ne répond pas (délai dépassé).',
  unreachable: "Serveur injoignable. Vérifiez l'adresse, le Wi-Fi et que l'API tourne sur le PC.",
  appearance: 'Apparence',
  themeSystem: 'Auto',
  themeLight: 'Clair',
  themeDark: 'Sombre',
  language: 'Langue',
  server: 'Serveur (PC)',
  saveTest: 'Enregistrer et tester',
  testing: 'Test…',
  connected: (full: number, road: number) => `Connecté : ${full} modèles « image entière », ${road} modèles « route seule ».`,
  roadOnly: 'Route seule',
  roadOnlyHint: 'Masque le ciel et le décor avant la classification (corrige le biais du dataset).',
  howToRun: 'Lancer le serveur sur le PC',
  howToRunBody: 'Dans le dossier du projet :',
  howToRunNote: "Le téléphone et le PC doivent être sur le même Wi-Fi. Adresse du PC : commande ipconfig (Adresse IPv4).",
  classes: { good: 'Bon état', satisfactory: 'Satisfaisant', poor: 'Mauvais', very_poor: 'Très mauvais' } as Record<string, string>,
  strategies: { 'partial fine-tuning': 'fine-tuning partiel', 'full fine-tuning': 'fine-tuning complet', 'feature extraction': 'extraction de caractéristiques' } as Record<string, string>,
  levels: { high: 'élevée', moderate: 'moyenne', low: 'faible' },
  // interpretation
  iMain: (c: string, lvl: string, p: string) => `Le modèle classe cette route **${c}** avec une **confiance ${lvl}** (${p}).`,
  iSecond: (c: string, p: string) => `Deuxième classe la plus probable : **${c}** (${p}). `,
  iPoorSat: "Poor et Satisfactory viennent de la même source d'images et sont la confusion la plus fréquente : vérifiez la photo.",
  iUnclear: "La décision n'est pas tranchée.",
  iFocusLow: (p: string) => `Seulement ${p} de l'attention Grad-CAM est dans la moitié basse de l'image : le modèle regarde aussi le haut (ciel, bâtiments, végétation). Prudence (biais du dataset).`,
  iFocusOk: (p: string) => `${p} de l'attention Grad-CAM est dans la moitié basse de l'image, là où se trouve la route : la décision repose surtout sur la chaussée.`,
  iRoad: (p: string) => `Les modèles ne voient que la route (${p} des pixels) ; ciel, bâtiments et bas-côtés sont masqués.`,
  iRoadFallback: (p: string) => `Peu de route détectée (${p} des pixels, gros plan ?) : les modèles voient la moitié basse de l'image.`,
  iAll: (n: number, c: string, lo: string, hi: string) => `**Les ${n} modèles sont d'accord : ${c}** (confiance ${lo}–${hi}).`,
  iMajority: (k: number, n: number, c: string) => `**${k}/${n} modèles prédisent ${c}**`,
  iOthers: (m: string, c: string) => `${m} prédit ${c}`,
  iNoMajority: '**Pas de majorité :** ',
  colon: ' :',
  iNoMajorityEnd: ". Les modèles ne sont pas d'accord : la route est sans doute entre deux niveaux, ou différente des images d'entraînement. Vérifiez la photo.",
  iFastest: (m: string, ms: string) => `Modèle le plus rapide donnant la réponse majoritaire : **${m}** (${ms} ms sur CPU).`,
  iLowFocus: (ms: string) => `Regardent surtout hors de la route (focus < 50 %) : ${ms}.`,
};

const en: typeof fr = {
  appTitle: 'Road Damage',
  appSubtitle: 'Road condition with transfer learning',
  tabDiagnostic: 'Diagnostic',
  tabCompare: 'Compare',
  tabSettings: 'Settings',
  modeRoadTrained: 'Road only · road-trained models',
  modeRoadFull: 'Road only · full-image models',
  modeFull: 'Full image',
  model: 'Model',
  bestHint: '★ best test F1 in this mode',
  pickTitle: 'Analyse a road',
  pickHint: 'Take a photo of the road surface or pick one from your gallery.',
  camera: 'Camera',
  gallery: 'Gallery',
  change: 'Change photo',
  analysing: 'Analysing…',
  analysingHint: 'The first call loads the models on the PC (≈ 10 s).',
  comparing: 'The models are analysing the photo…',
  confidence: 'confidence',
  probabilities: 'Probabilities',
  whatModelSees: 'What the model sees',
  whatModelsSee: 'What the models see',
  roadOnlyView: 'Road only',
  gradcam: 'Grad-CAM',
  gradcamHint: 'In red: the regions that mattered most for the decision.',
  interpretation: 'Interpretation',
  severity: 'Severity',
  votes: 'Model votes',
  models: 'Models',
  error: 'Error',
  permDenied: 'Permission denied',
  permCamera: 'Camera access is required.',
  permPhotos: 'Photo library access is required.',
  unreadable: 'Unreadable photo',
  unreadableMsg: 'This photo could not be read. Try another one.',
  timeout: 'The server does not answer (timeout).',
  unreachable: 'Server unreachable. Check the address, the Wi-Fi and that the API is running on the PC.',
  appearance: 'Appearance',
  themeSystem: 'Auto',
  themeLight: 'Light',
  themeDark: 'Dark',
  language: 'Language',
  server: 'Server (PC)',
  saveTest: 'Save and test',
  testing: 'Testing…',
  connected: (full: number, road: number) => `Connected: ${full} full-image models, ${road} road-only models.`,
  roadOnly: 'Road only',
  roadOnlyHint: 'Hides the sky and surroundings before classifying (fixes the dataset bias).',
  howToRun: 'Start the server on the PC',
  howToRunBody: 'In the project folder:',
  howToRunNote: 'The phone and the PC must be on the same Wi-Fi. PC address: ipconfig command (IPv4 address).',
  classes: { good: 'Good', satisfactory: 'Satisfactory', poor: 'Poor', very_poor: 'Very poor' },
  strategies: {},
  levels: { high: 'high', moderate: 'moderate', low: 'low' },
  iMain: (c, lvl, p) => `The model classifies this road as **${c}** with **${lvl} confidence** (${p}).`,
  iSecond: (c, p) => `Second most likely class: **${c}** (${p}). `,
  iPoorSat: 'Poor and Satisfactory images come from the same source and are the most frequent confusion: check the photo visually.',
  iUnclear: 'The decision is not clear-cut.',
  iFocusLow: (p) => `Only ${p} of the Grad-CAM attention is in the lower half of the image: the model also relies on the upper part (sky, buildings, vegetation). Treat this prediction with caution (dataset bias).`,
  iFocusOk: (p) => `${p} of the Grad-CAM attention is in the lower half of the image, where the road usually is: the decision is mainly based on the road.`,
  iRoad: (p) => `The models only see the road region (${p} of the pixels are road); sky, buildings and roadside are hidden.`,
  iRoadFallback: (p) => `Little road found (${p} of the pixels, close-up photo?): the models see the bottom half of the image.`,
  iAll: (n, c, lo, hi) => `**All ${n} models agree: ${c}** (confidence ${lo}–${hi}).`,
  iMajority: (k, n, c) => `**${k}/${n} models predict ${c}**`,
  iOthers: (m, c) => `${m} predicts ${c}`,
  iNoMajority: '**No majority:** ',
  colon: ':',
  iNoMajorityEnd: '. The models disagree: the road is probably between two condition levels, or unlike the training images. Check the photo visually.',
  iFastest: (m, ms) => `Fastest model giving the majority answer: **${m}** (${ms} ms on CPU).`,
  iLowFocus: (ms) => `Looking mostly outside the road (road focus < 50%): ${ms}.`,
};

export type Strings = typeof fr;
const STRINGS: Record<Lang, Strings> = { fr, en };

export function useT(): Strings {
  return STRINGS[useSettings().settings.lang];
}

const p0 = (x: number) => `${Math.round(x * 100)} %`;
const HIGH = 0.8, MODERATE = 0.6, FOCUS_LOW = 0.5;

/** "AlexNet (partial fine-tuning)" → short name and translated strategy. */
export function modelName(label: string, t: Strings, withStrategy = true) {
  const m = label.match(/^(.*?)(?: \((.*)\))?$/);
  const name = m?.[1] ?? label;
  if (!withStrategy || !m?.[2]) return name;
  return `${name} (${t.strategies[m[2]] ?? m[2]})`;
}

function roadLine(r: { road_fraction: number | null; fallback: boolean | null }, t: Strings) {
  if (r.road_fraction == null) return [];
  return [r.fallback ? t.iRoadFallback(p0(r.road_fraction)) : t.iRoad(p0(r.road_fraction))];
}

/** Same rules as app/interpret.py, written in the app's language. */
export function explainPrediction(r: PredictResult, t: Strings): string[] {
  const ranked = Object.entries(r.probs).sort((a, b) => b[1] - a[1]);
  const [[c1, p1], [c2, p2]] = ranked;
  const lvl = p1 >= HIGH ? t.levels.high : p1 >= MODERATE ? t.levels.moderate : t.levels.low;
  const lines = [t.iMain(t.classes[c1], lvl, p0(p1))];
  if (p1 < HIGH) {
    const pair = new Set([c1, c2]);
    lines.push(t.iSecond(t.classes[c2], p0(p2)) + (pair.has('poor') && pair.has('satisfactory') ? t.iPoorSat : t.iUnclear));
  }
  if (r.road_focus != null) lines.push(r.road_focus < FOCUS_LOW ? t.iFocusLow(p0(r.road_focus)) : t.iFocusOk(p0(r.road_focus)));
  return [...lines, ...roadLine(r, t)];
}

export function voteCounts(preds: ModelResult[]) {
  const counts: Record<string, number> = {};
  preds.forEach((p) => (counts[p.label] = (counts[p.label] ?? 0) + 1));
  return Object.entries(counts).sort((a, b) => b[1] - a[1]);
}

export function explainComparison(r: CompareResult, t: Strings): string[] {
  const preds = r.predictions;
  const name = (p: ModelResult) => modelName(p.model_label, t, false);
  const counts = voteCounts(preds);
  const low = preds.filter((p) => p.road_focus != null && p.road_focus < FOCUS_LOW).map(name);
  const lowLine = low.length ? [t.iLowFocus(low.join(', '))] : [];
  if (counts.length > 1 && counts[0][1] === counts[1][1]) {
    const parts = counts.map(([c, k]) => `${t.classes[c]} (${k}${t.colon} ${preds.filter((p) => p.label === c).map(name).join(', ')})`);
    return [t.iNoMajority + parts.join(', ') + t.iNoMajorityEnd, ...lowLine, ...roadLine(r, t)];
  }
  const top = counts[0][0];
  const agree = preds.filter((p) => p.label === top);
  const others = preds.filter((p) => p.label !== top);
  const first = others.length
    ? t.iMajority(agree.length, preds.length, t.classes[top]) + ' ; ' + others.map((p) => t.iOthers(name(p), t.classes[p.label])).join(', ') + '.'
    : t.iAll(preds.length, t.classes[top], p0(Math.min(...agree.map((p) => p.probs[top]))), p0(Math.max(...agree.map((p) => p.probs[top]))));
  const fastest = agree.reduce((a, b) => (b.ms < a.ms ? b : a));
  return [first, t.iFastest(name(fastest), fastest.ms.toFixed(0)), ...lowLine, ...roadLine(r, t)];
}
