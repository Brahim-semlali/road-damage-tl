import { useEffect, useState } from 'react';
import { ScrollView, Switch, Text, TextInput, View } from 'react-native';
import { api, CompareResult, Health, PredictResult } from './api';
import {
  B64Image, Button, Card, Chip, ClassBadge, ErrorBox, Loading, Photo, PhotoPicker, ProbBars, RichText, styles,
} from './components';
import { useSettings } from './settings';
import { colors, pct } from './theme';

/** Models offered by the server in the current mode (road-trained when "road only" is on). */
function useModels() {
  const { settings } = useSettings();
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    setError(null);
    api.health(settings.serverUrl)
      .then((h) => alive && setHealth(h))
      .catch((e) => alive && (setHealth(null), setError(e.message)));
    return () => { alive = false; };
  }, [settings.serverUrl]);
  const road = settings.roadOnly && !!health?.models.road.length;
  return {
    error,
    models: health ? (road ? health.models.road : health.models.full) : [],
    defaultModel: health ? (road ? health.default.road : health.default.full) : null,
    roadTrained: road,
  };
}

function ModeNote({ roadTrained }: { roadTrained: boolean }) {
  const { settings } = useSettings();
  const text = !settings.roadOnly
    ? 'Mode image entière (modèles entraînés sur la photo complète).'
    : roadTrained
      ? 'Mode route seule : le ciel et le décor sont masqués, modèles entraînés sur la route seule.'
      : 'Mode route seule avec les modèles « image entière » (aucun modèle route seule sur le serveur).';
  return <Text style={[styles.muted, { marginBottom: 12 }]}>{text}</Text>;
}

export function DiagnosticScreen() {
  const { settings } = useSettings();
  const { models, defaultModel, roadTrained, error: healthError } = useModels();
  const [model, setModel] = useState<string | null>(null);
  const [photo, setPhoto] = useState<Photo | null>(null);
  const [result, setResult] = useState<PredictResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => { if (!model || !models.some((m) => m.key === model)) setModel(defaultModel); }, [defaultModel, models]);

  async function analyse(p = photo, m = model) {
    if (!p) return;
    setBusy(true); setError(null); setResult(null);
    try {
      setResult(await api.predict(settings.serverUrl, p.uri, p.mimeType, m, settings.roadOnly));
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <ScrollView contentContainerStyle={{ padding: 16 }}>
      <ModeNote roadTrained={roadTrained} />
      {healthError && <ErrorBox message={healthError} />}
      {models.length > 0 && (
        <Card>
          <Text style={styles.h2}>Modèle</Text>
          <View style={{ flexDirection: 'row', flexWrap: 'wrap' }}>
            {models.map((m) => (
              <Chip key={m.key} label={m.label.replace(/ \(.*\)/, '') + (m.key === defaultModel ? ' ★' : '')}
                active={m.key === model} onPress={() => { setModel(m.key); if (photo) analyse(photo, m.key); }} />
            ))}
          </View>
          <Text style={styles.muted}>★ meilleur F1 sur le jeu de test dans ce mode</Text>
        </Card>
      )}
      <PhotoPicker photo={photo} onPick={(p) => { setPhoto(p); analyse(p); }} />
      {busy && <Loading text="Analyse en cours… (le premier appel charge les modèles)" />}
      {error && <ErrorBox message={error} />}
      {result && <PredictView r={result} />}
    </ScrollView>
  );
}

function PredictView({ r }: { r: PredictResult }) {
  return (
    <>
      <Card>
        <Text style={styles.muted}>{r.model_label}</Text>
        <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginVertical: 10 }}>
          <ClassBadge label={r.label} big />
          <View style={{ alignItems: 'flex-end' }}>
            <Text style={{ color: colors.ink, fontSize: 26, fontWeight: '800' }}>{pct(r.confidence)}</Text>
            <Text style={styles.muted}>confiance · {r.ms.toFixed(0)} ms</Text>
          </View>
        </View>
        <ProbBars probs={r.probs} />
      </Card>
      <Card>
        <Text style={styles.h2}>Ce que voit le modèle</Text>
        <View style={{ flexDirection: 'row', gap: 10 }}>
          {r.road_view && <B64Image b64={r.road_view} caption="Route seule" ratio={1} />}
          <B64Image b64={r.overlay} caption="Grad-CAM (zones décisives)" ratio={1} />
        </View>
      </Card>
      <Card>
        <Text style={styles.h2}>Interprétation</Text>
        {r.interpretation.map((l, i) => <RichText key={i} text={l} style={{ marginBottom: 8 }} />)}
      </Card>
    </>
  );
}

export function CompareScreen() {
  const { settings } = useSettings();
  const { roadTrained, error: healthError } = useModels();
  const [photo, setPhoto] = useState<Photo | null>(null);
  const [result, setResult] = useState<CompareResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function run(p: Photo) {
    setPhoto(p); setBusy(true); setError(null); setResult(null);
    try {
      setResult(await api.compare(settings.serverUrl, p.uri, p.mimeType, settings.roadOnly));
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <ScrollView contentContainerStyle={{ padding: 16 }}>
      <ModeNote roadTrained={roadTrained} />
      {healthError && <ErrorBox message={healthError} />}
      <PhotoPicker photo={photo} onPick={run} />
      {busy && <Loading text="Les 5 modèles analysent la photo…" />}
      {error && <ErrorBox message={error} />}
      {result && (
        <>
          <Card style={{ borderColor: colors.accent }}>
            <Text style={styles.h2}>Interprétation</Text>
            {result.interpretation.map((l, i) => <RichText key={i} text={l} style={{ marginBottom: 8 }} />)}
          </Card>
          {result.road_view && (
            <Card>
              <Text style={styles.h2}>Ce que voient les modèles</Text>
              <B64Image b64={result.road_view} ratio={16 / 9} />
            </Card>
          )}
          {result.predictions.map((p) => (
            <Card key={p.model}>
              <View style={{ flexDirection: 'row', gap: 12 }}>
                <View style={{ width: 120 }}><B64Image b64={p.overlay} ratio={1} /></View>
                <View style={{ flex: 1, gap: 6 }}>
                  <Text style={{ color: colors.ink, fontWeight: '700' }}>{p.model_label}</Text>
                  <ClassBadge label={p.label} />
                  <Text style={styles.muted}>{pct(p.confidence)} de confiance · {p.ms.toFixed(0)} ms</Text>
                </View>
              </View>
            </Card>
          ))}
        </>
      )}
    </ScrollView>
  );
}

export function SettingsScreen() {
  const { settings, update } = useSettings();
  const [url, setUrl] = useState(settings.serverUrl);
  const [status, setStatus] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);

  useEffect(() => setUrl(settings.serverUrl), [settings.serverUrl]);

  async function test() {
    update({ serverUrl: url.trim() });
    setChecking(true); setStatus(null);
    try {
      const h = await api.health(url);
      setStatus(`✅ Connecté : ${h.models.full.length} modèles « image entière », ${h.models.road.length} modèles « route seule ».`);
    } catch (e: any) {
      setStatus('❌ ' + e.message);
    } finally {
      setChecking(false);
    }
  }

  return (
    <ScrollView contentContainerStyle={{ padding: 16 }}>
      <Card>
        <Text style={styles.h2}>Serveur (PC)</Text>
        <TextInput
          value={url}
          onChangeText={setUrl}
          autoCapitalize="none"
          autoCorrect={false}
          keyboardType="url"
          placeholder="http://192.168.0.108:8000"
          placeholderTextColor={colors.muted}
          style={{ color: colors.ink, borderWidth: 1, borderColor: colors.line, borderRadius: 10, padding: 12, marginBottom: 12, fontSize: 15 }}
        />
        <Button title={checking ? 'Test…' : 'Enregistrer et tester'} onPress={test} disabled={checking} />
        {status && <Text style={[styles.body, { marginTop: 12 }]}>{status}</Text>}
      </Card>
      <Card>
        <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }}>
          <View style={{ flex: 1, paddingRight: 12 }}>
            <Text style={styles.h2}>Route seule</Text>
            <Text style={styles.muted}>Masque le ciel et le décor avant la classification (corrige le biais du dataset).</Text>
          </View>
          <Switch value={settings.roadOnly} onValueChange={(v) => update({ roadOnly: v })}
            trackColor={{ true: colors.accent, false: colors.line }} />
        </View>
      </Card>
      <Card>
        <Text style={styles.h2}>Lancer le serveur sur le PC</Text>
        <Text style={styles.body}>Dans le dossier du projet :</Text>
        <Text style={[styles.body, { fontFamily: 'monospace', color: colors.accent, marginVertical: 8 }]}>
          .venv\Scripts\python.exe -m api.server
        </Text>
        <Text style={styles.muted}>Le téléphone et le PC doivent être sur le même Wi-Fi. Adresse du PC : commande ipconfig (Adresse IPv4).</Text>
      </Card>
    </ScrollView>
  );
}
