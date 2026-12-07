import { Ionicons } from '@expo/vector-icons';
import { useEffect, useState } from 'react';
import { ScrollView, Switch, Text, TextInput, View } from 'react-native';
import { api, CompareResult, Health, ModelResult, PredictResult } from './api';
import {
  B64Image, Button, Card, Chip, ClassBadge, ErrorBox, errorText, Loading, Photo, PhotoPicker, ProbBars, RichText,
  SectionTitle, Segmented, SeverityScale, useStyles,
} from './components';
import { explainComparison, explainPrediction, modelName, useT, voteCounts } from './i18n';
import { Lang, ThemeMode, useSettings } from './settings';
import { classColor, pct, usePalette } from './theme';

const SCROLL = { padding: 16, paddingBottom: 32 };

/** Models offered by the server in the current mode (road-trained when "road only" is on). */
function useModels() {
  const { settings } = useSettings();
  const t = useT();
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    setError(null);
    api.health(settings.serverUrl)
      .then((h) => alive && setHealth(h))
      .catch((e) => alive && (setHealth(null), setError(errorText(e, t))));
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

function ModePill({ roadTrained }: { roadTrained: boolean }) {
  const { settings } = useSettings();
  const t = useT();
  const p = usePalette();
  const text = !settings.roadOnly ? t.modeFull : roadTrained ? t.modeRoadTrained : t.modeRoadFull;
  return (
    <View style={{ flexDirection: 'row', alignItems: 'center', gap: 6, alignSelf: 'flex-start', backgroundColor: p.accentSoft,
      borderRadius: 999, paddingHorizontal: 12, paddingVertical: 6, marginBottom: 14 }}>
      <Ionicons name={settings.roadOnly ? 'git-branch' : 'image'} size={14} color={p.accent} />
      <Text style={{ color: p.accent, fontSize: 12, fontWeight: '700' }}>{text}</Text>
    </View>
  );
}

function Interpretation({ lines }: { lines: string[] }) {
  const t = useT();
  const p = usePalette();
  return (
    <Card style={{ borderColor: p.accent, borderWidth: 1.5 }}>
      <SectionTitle icon="bulb" title={t.interpretation} />
      {lines.map((l, i) => (
        <View key={i} style={{ flexDirection: 'row', gap: 10, marginBottom: 8 }}>
          <View style={{ width: 6, height: 6, borderRadius: 3, backgroundColor: p.accent, marginTop: 8 }} />
          <RichText text={l} style={{ flex: 1 }} />
        </View>
      ))}
    </Card>
  );
}

// ---------------------------------------------------------------- Diagnostic
export function DiagnosticScreen() {
  const { settings } = useSettings();
  const t = useT();
  const { models, defaultModel, roadTrained, error: healthError } = useModels();
  const s = useStyles();
  const [model, setModel] = useState<string | null>(null);
  const [photo, setPhoto] = useState<Photo | null>(null);
  const [result, setResult] = useState<PredictResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => { if (!model || !models.some((m) => m.key === model)) setModel(defaultModel); }, [defaultModel, models]);

  async function analyse(ph = photo, m = model) {
    if (!ph) return;
    setBusy(true); setError(null); setResult(null);
    try {
      setResult(await api.predict(settings.serverUrl, ph.base64, m, settings.roadOnly));
    } catch (e) {
      setError(errorText(e, t));
    } finally {
      setBusy(false);
    }
  }

  return (
    <ScrollView contentContainerStyle={SCROLL}>
      <ModePill roadTrained={roadTrained} />
      {healthError && <ErrorBox message={healthError} />}
      {models.length > 0 && (
        <Card>
          <SectionTitle icon="hardware-chip" title={t.model} />
          <View style={{ flexDirection: 'row', flexWrap: 'wrap' }}>
            {models.map((m) => (
              <Chip key={m.key} label={modelName(m.label, t, false) + (m.key === defaultModel ? ' ★' : '')}
                active={m.key === model} onPress={() => { setModel(m.key); if (photo) analyse(photo, m.key); }} />
            ))}
          </View>
          <Text style={s.muted}>{t.bestHint}</Text>
        </Card>
      )}
      <PhotoPicker photo={photo} onPick={(ph) => { setPhoto(ph); analyse(ph); }} />
      {busy && <Loading text={t.analysing} hint={t.analysingHint} />}
      {error && <ErrorBox message={error} />}
      {result && <PredictView r={result} />}
    </ScrollView>
  );
}

function PredictView({ r }: { r: PredictResult }) {
  const t = useT();
  const p = usePalette();
  const s = useStyles();
  const c = classColor(r.label, p);
  return (
    <>
      <Card style={{ borderLeftWidth: 5, borderLeftColor: c }}>
        <Text style={s.muted}>{modelName(r.model_label, t)}</Text>
        <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginVertical: 12 }}>
          <ClassBadge label={r.label} big />
          <View style={{ alignItems: 'flex-end' }}>
            <Text style={{ color: c, fontSize: 30, fontWeight: '900' }}>{pct(r.confidence)}</Text>
            <Text style={s.muted}>{t.confidence} · {r.ms.toFixed(0)} ms</Text>
          </View>
        </View>
        <SeverityScale label={r.label} />
      </Card>
      <Card>
        <SectionTitle icon="stats-chart" title={t.probabilities} />
        <ProbBars probs={r.probs} />
      </Card>
      <Card>
        <SectionTitle icon="eye" title={t.whatModelSees} />
        <View style={{ flexDirection: 'row', gap: 10 }}>
          {r.road_view && <B64Image b64={r.road_view} caption={t.roadOnlyView} />}
          <B64Image b64={r.overlay} caption={t.gradcam} />
        </View>
        <Text style={[s.muted, { marginTop: 10, textAlign: 'center' }]}>{t.gradcamHint}</Text>
      </Card>
      <Interpretation lines={explainPrediction(r, t)} />
    </>
  );
}

// ---------------------------------------------------------------- Compare
export function CompareScreen() {
  const { settings } = useSettings();
  const t = useT();
  const { roadTrained, defaultModel, error: healthError } = useModels();
  const [photo, setPhoto] = useState<Photo | null>(null);
  const [result, setResult] = useState<CompareResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function run(ph: Photo) {
    setPhoto(ph); setBusy(true); setError(null); setResult(null);
    try {
      setResult(await api.compare(settings.serverUrl, ph.base64, settings.roadOnly));
    } catch (e) {
      setError(errorText(e, t));
    } finally {
      setBusy(false);
    }
  }

  return (
    <ScrollView contentContainerStyle={SCROLL}>
      <ModePill roadTrained={roadTrained} />
      {healthError && <ErrorBox message={healthError} />}
      <PhotoPicker photo={photo} onPick={run} />
      {busy && <Loading text={t.comparing} hint={t.analysingHint} />}
      {error && <ErrorBox message={error} />}
      {result && (
        <>
          <VotesCard preds={result.predictions} />
          <Interpretation lines={explainComparison(result, t)} />
          {result.road_view && (
            <Card>
              <SectionTitle icon="eye" title={t.whatModelsSee} />
              <B64Image b64={result.road_view} ratio={16 / 9} />
            </Card>
          )}
          <Card>
            <SectionTitle icon="layers" title={t.models} />
            {result.predictions.map((m, i) => (
              <ModelRow key={m.model} m={m} best={m.model === defaultModel} last={i === result.predictions.length - 1} />
            ))}
          </Card>
        </>
      )}
    </ScrollView>
  );
}

function VotesCard({ preds }: { preds: ModelResult[] }) {
  const t = useT();
  const p = usePalette();
  const counts = voteCounts(preds);
  return (
    <Card>
      <SectionTitle icon="people" title={t.votes} />
      <View style={{ flexDirection: 'row', height: 16, borderRadius: 8, overflow: 'hidden', gap: 2 }}>
        {counts.map(([c, k]) => <View key={c} style={{ flex: k, backgroundColor: classColor(c, p) }} />)}
      </View>
      <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 12 }}>
        {counts.map(([c, k]) => (
          <View key={c} style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>
            <ClassBadge label={c} />
            <Text style={{ color: p.ink, fontWeight: '800' }}>× {k}</Text>
          </View>
        ))}
      </View>
    </Card>
  );
}

function ModelRow({ m, best, last }: { m: ModelResult; best: boolean; last: boolean }) {
  const t = useT();
  const p = usePalette();
  const s = useStyles();
  const c = classColor(m.label, p);
  return (
    <View style={{ flexDirection: 'row', gap: 12, paddingVertical: 12, borderBottomWidth: last ? 0 : 1, borderBottomColor: p.line }}>
      <View style={{ width: 92 }}><B64Image b64={m.overlay} /></View>
      <View style={{ flex: 1, gap: 6 }}>
        <Text style={{ color: p.ink, fontWeight: '800', fontSize: 15 }}>{modelName(m.model_label, t, false)}{best ? ' ★' : ''}</Text>
        <ClassBadge label={m.label} />
        <View style={{ height: 6, backgroundColor: p.surface2, borderRadius: 3, overflow: 'hidden' }}>
          <View style={{ height: '100%', width: `${m.confidence * 100}%`, backgroundColor: c }} />
        </View>
        <Text style={s.muted}>{pct(m.confidence)} {t.confidence} · {m.ms.toFixed(0)} ms</Text>
      </View>
    </View>
  );
}

// ---------------------------------------------------------------- Settings
export function SettingsScreen() {
  const { settings, update } = useSettings();
  const t = useT();
  const p = usePalette();
  const s = useStyles();
  const [url, setUrl] = useState(settings.serverUrl);
  const [status, setStatus] = useState<{ ok: boolean; text: string } | null>(null);
  const [checking, setChecking] = useState(false);

  useEffect(() => setUrl(settings.serverUrl), [settings.serverUrl]);

  async function test() {
    update({ serverUrl: url.trim() });
    setChecking(true); setStatus(null);
    try {
      const h = await api.health(url);
      setStatus({ ok: true, text: t.connected(h.models.full.length, h.models.road.length) });
    } catch (e) {
      setStatus({ ok: false, text: errorText(e, t) });
    } finally {
      setChecking(false);
    }
  }

  return (
    <ScrollView contentContainerStyle={SCROLL}>
      <Card>
        <SectionTitle icon="color-palette" title={t.appearance} />
        <Segmented<ThemeMode> value={settings.theme} onChange={(v) => update({ theme: v })} options={[
          { value: 'system', label: t.themeSystem, icon: 'phone-portrait' },
          { value: 'light', label: t.themeLight, icon: 'sunny' },
          { value: 'dark', label: t.themeDark, icon: 'moon' },
        ]} />
      </Card>
      <Card>
        <SectionTitle icon="language" title={t.language} />
        <Segmented<Lang> value={settings.lang} onChange={(v) => update({ lang: v })} options={[
          { value: 'fr', label: 'Français' },
          { value: 'en', label: 'English' },
        ]} />
      </Card>
      <Card>
        <SectionTitle icon="git-branch" title={t.roadOnly}
          right={<Switch value={settings.roadOnly} onValueChange={(v) => update({ roadOnly: v })}
            trackColor={{ true: p.accent, false: p.line }} thumbColor="#fff" />} />
        <Text style={s.muted}>{t.roadOnlyHint}</Text>
      </Card>
      <Card>
        <SectionTitle icon="server" title={t.server} />
        <TextInput value={url} onChangeText={setUrl} autoCapitalize="none" autoCorrect={false} keyboardType="url"
          placeholder="http://192.168.0.108:8000" placeholderTextColor={p.muted}
          style={{ color: p.ink, backgroundColor: p.surface2, borderWidth: 1, borderColor: p.line, borderRadius: 12,
            padding: 13, marginBottom: 12, fontSize: 15 }} />
        <Button title={checking ? t.testing : t.saveTest} icon="pulse" onPress={test} disabled={checking} />
        {status && (
          <View style={{ flexDirection: 'row', gap: 8, marginTop: 12, alignItems: 'flex-start' }}>
            <Ionicons name={status.ok ? 'checkmark-circle' : 'close-circle'} size={20} color={status.ok ? p.success : p.danger} />
            <Text style={[s.body, { flex: 1 }]}>{status.text}</Text>
          </View>
        )}
      </Card>
      <Card>
        <SectionTitle icon="terminal" title={t.howToRun} />
        <Text style={s.body}>{t.howToRunBody}</Text>
        <View style={{ backgroundColor: p.surface2, borderRadius: 10, padding: 12, marginVertical: 10 }}>
          <Text style={{ fontFamily: 'monospace', color: p.accent, fontSize: 13 }}>.venv\Scripts\python.exe -m api.server</Text>
        </View>
        <Text style={s.muted}>{t.howToRunNote}</Text>
      </Card>
    </ScrollView>
  );
}
