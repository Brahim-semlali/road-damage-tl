import { Ionicons } from '@expo/vector-icons';
import * as ImagePicker from 'expo-image-picker';
import { ReactNode, useMemo } from 'react';
import { ActivityIndicator, Alert, Image, Platform, Pressable, StyleSheet, Text, View } from 'react-native';
import { ApiError } from './api';
import { Strings, useT } from './i18n';
import { CLASS_ORDER, classColor, Palette, usePalette } from './theme';

export type Photo = { uri: string; base64: string; width: number; height: number };
type IconName = keyof typeof Ionicons.glyphMap;

export function makeStyles(p: Palette) {
  return StyleSheet.create({
    body: { color: p.ink, fontSize: 15, lineHeight: 22 },
    muted: { color: p.muted, fontSize: 13, lineHeight: 18 },
    h2: { color: p.ink, fontSize: 17, fontWeight: '800' },
    card: {
      backgroundColor: p.surface, borderColor: p.line, borderWidth: 1, borderRadius: 20, padding: 16, marginBottom: 14,
      shadowColor: p.shadow, shadowOpacity: p.dark ? 0.35 : 0.08, shadowRadius: 14, shadowOffset: { width: 0, height: 6 },
      elevation: 3,
    },
    img: { width: '100%', borderRadius: 14, backgroundColor: p.surface2 },
    caption: { color: p.muted, fontSize: 12, textAlign: 'center', marginTop: 6, fontWeight: '600' },
  });
}

export function useStyles() {
  const p = usePalette();
  return useMemo(() => makeStyles(p), [p]);
}

/** Text with **bold** segments. */
export function RichText({ text, style }: { text: string; style?: any }) {
  const p = usePalette();
  const s = useStyles();
  const parts = text.split(/(\*\*[^*]+\*\*)/g).filter(Boolean);
  return (
    <Text style={[s.body, style]}>
      {parts.map((x, i) =>
        x.startsWith('**') ? <Text key={i} style={{ fontWeight: '800', color: p.ink }}>{x.slice(2, -2)}</Text> : x,
      )}
    </Text>
  );
}

export function Card({ children, style }: { children: ReactNode; style?: any }) {
  const s = useStyles();
  return <View style={[s.card, style]}>{children}</View>;
}

export function SectionTitle({ icon, title, right }: { icon: IconName; title: string; right?: ReactNode }) {
  const p = usePalette();
  const s = useStyles();
  return (
    <View style={{ flexDirection: 'row', alignItems: 'center', marginBottom: 12, gap: 8 }}>
      <View style={{ width: 30, height: 30, borderRadius: 10, backgroundColor: p.accentSoft, alignItems: 'center', justifyContent: 'center' }}>
        <Ionicons name={icon} size={17} color={p.accent} />
      </View>
      <Text style={[s.h2, { flex: 1 }]}>{title}</Text>
      {right}
    </View>
  );
}

export function Button({ title, icon, onPress, disabled, kind = 'primary' }: {
  title: string; icon?: IconName; onPress: () => void; disabled?: boolean; kind?: 'primary' | 'outline';
}) {
  const p = usePalette();
  const primary = kind === 'primary';
  return (
    <Pressable
      onPress={onPress}
      disabled={disabled}
      style={({ pressed }) => ({
        flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 8,
        backgroundColor: primary ? p.accent : 'transparent', borderWidth: primary ? 0 : 1.5, borderColor: p.accent,
        borderRadius: 14, paddingVertical: 13, paddingHorizontal: 14, opacity: pressed || disabled ? 0.6 : 1,
        transform: [{ scale: pressed ? 0.98 : 1 }],
      })}>
      {icon && <Ionicons name={icon} size={18} color={primary ? p.accentInk : p.accent} />}
      <Text style={{ color: primary ? p.accentInk : p.accent, fontWeight: '800', fontSize: 15 }}>{title}</Text>
    </Pressable>
  );
}

/** Segmented control: one choice among a few. */
export function Segmented<T extends string>({ value, options, onChange }: {
  value: T; options: { value: T; label: string; icon?: IconName }[]; onChange: (v: T) => void;
}) {
  const p = usePalette();
  return (
    <View style={{ flexDirection: 'row', backgroundColor: p.surface2, borderRadius: 14, padding: 4, gap: 4 }}>
      {options.map((o) => {
        const on = o.value === value;
        return (
          <Pressable key={o.value} onPress={() => onChange(o.value)}
            style={{ flex: 1, flexDirection: 'row', gap: 6, alignItems: 'center', justifyContent: 'center', paddingVertical: 9,
              borderRadius: 11, backgroundColor: on ? p.surface : 'transparent', borderWidth: on ? 1 : 0, borderColor: p.line }}>
            {o.icon && <Ionicons name={o.icon} size={15} color={on ? p.accent : p.muted} />}
            <Text style={{ color: on ? p.ink : p.muted, fontWeight: on ? '800' : '600', fontSize: 13 }}>{o.label}</Text>
          </Pressable>
        );
      })}
    </View>
  );
}

export function Chip({ label, active, onPress }: { label: string; active: boolean; onPress: () => void }) {
  const p = usePalette();
  return (
    <Pressable onPress={onPress}
      style={{ borderWidth: 1.5, borderColor: active ? p.accent : p.line, backgroundColor: active ? p.accentSoft : 'transparent',
        borderRadius: 999, paddingHorizontal: 14, paddingVertical: 8, marginRight: 8, marginBottom: 8 }}>
      <Text style={{ color: active ? p.accent : p.ink, fontSize: 13, fontWeight: '700' }}>{label}</Text>
    </Pressable>
  );
}

export function ClassBadge({ label, big }: { label: string; big?: boolean }) {
  const p = usePalette();
  const t = useT();
  const c = classColor(label, p);
  return (
    <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8, alignSelf: 'flex-start', backgroundColor: c + '1f',
      borderRadius: 999, paddingHorizontal: big ? 14 : 10, paddingVertical: big ? 7 : 4 }}>
      <View style={{ width: big ? 10 : 8, height: big ? 10 : 8, borderRadius: 5, backgroundColor: c }} />
      <Text style={{ color: c, fontWeight: '800', fontSize: big ? 18 : 13 }}>{t.classes[label] ?? label}</Text>
    </View>
  );
}

/** Four-step scale Good → Very poor with the predicted step highlighted. */
export function SeverityScale({ label }: { label: string }) {
  const p = usePalette();
  const t = useT();
  const idx = CLASS_ORDER.indexOf(label as any);
  return (
    <View>
      <View style={{ flexDirection: 'row', gap: 5 }}>
        {CLASS_ORDER.map((c, i) => (
          <View key={c} style={{ flex: 1, height: i === idx ? 10 : 6, marginTop: i === idx ? 0 : 2, borderRadius: 5,
            backgroundColor: classColor(c, p), opacity: i === idx ? 1 : 0.25 }} />
        ))}
      </View>
      <View style={{ flexDirection: 'row', marginTop: 6 }}>
        {CLASS_ORDER.map((c, i) => (
          <Text key={c} style={{ flex: 1, textAlign: 'center', fontSize: 10.5, color: i === idx ? classColor(c, p) : p.muted,
            fontWeight: i === idx ? '800' : '500' }}>{t.classes[c]}</Text>
        ))}
      </View>
    </View>
  );
}

export function ProbBars({ probs }: { probs: Record<string, number> }) {
  const p = usePalette();
  const t = useT();
  return (
    <View style={{ gap: 9 }}>
      {CLASS_ORDER.filter((k) => k in probs).map((k) => (
        <View key={k} style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}>
          <Text style={{ color: p.muted, width: 96, fontSize: 13 }}>{t.classes[k]}</Text>
          <View style={{ flex: 1, height: 10, backgroundColor: p.surface2, borderRadius: 5, overflow: 'hidden' }}>
            <View style={{ height: '100%', borderRadius: 5, width: `${Math.max(1.5, probs[k] * 100)}%`, backgroundColor: classColor(k, p) }} />
          </View>
          <Text style={{ color: p.ink, width: 42, textAlign: 'right', fontWeight: '700', fontSize: 13 }}>{Math.round(probs[k] * 100)} %</Text>
        </View>
      ))}
    </View>
  );
}

export function B64Image({ b64, caption, ratio = 1 }: { b64: string; caption?: string; ratio?: number }) {
  const s = useStyles();
  return (
    <View style={{ flex: 1 }}>
      <Image source={{ uri: `data:image/jpeg;base64,${b64}` }} style={[s.img, { aspectRatio: ratio }]} resizeMode="cover" />
      {caption ? <Text style={s.caption}>{caption}</Text> : null}
    </View>
  );
}

export function Loading({ text, hint }: { text: string; hint?: string }) {
  const p = usePalette();
  const s = useStyles();
  return (
    <Card style={{ alignItems: 'center', gap: 10, paddingVertical: 26 }}>
      <ActivityIndicator color={p.accent} size="large" />
      <Text style={{ color: p.ink, fontWeight: '700' }}>{text}</Text>
      {hint && <Text style={[s.muted, { textAlign: 'center' }]}>{hint}</Text>}
    </Card>
  );
}

export function errorText(e: unknown, t: Strings) {
  if (e instanceof ApiError) return e.kind === 'timeout' ? t.timeout : e.kind === 'unreachable' ? t.unreachable : e.message;
  return String((e as any)?.message ?? e);
}

export function ErrorBox({ message }: { message: string }) {
  const p = usePalette();
  const t = useT();
  const s = useStyles();
  return (
    <Card style={{ borderColor: p.danger, flexDirection: 'row', gap: 12 }}>
      <Ionicons name="alert-circle" size={22} color={p.danger} />
      <View style={{ flex: 1 }}>
        <Text style={{ color: p.danger, fontWeight: '800', marginBottom: 4 }}>{t.error}</Text>
        <Text style={s.body}>{message}</Text>
      </View>
    </Card>
  );
}

/** Empty state with camera / gallery buttons, then the chosen photo. */
export function PhotoPicker({ photo, onPick }: { photo: Photo | null; onPick: (p: Photo) => void }) {
  const p = usePalette();
  const t = useT();
  const s = useStyles();

  async function pick(camera: boolean) {
    const perm = camera ? await ImagePicker.requestCameraPermissionsAsync() : await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (!perm.granted && Platform.OS !== 'web') {
      Alert.alert(t.permDenied, camera ? t.permCamera : t.permPhotos);
      return;
    }
    const options: ImagePicker.ImagePickerOptions = { mediaTypes: ['images'], quality: 0.6, base64: true };
    const r = camera ? await ImagePicker.launchCameraAsync(options) : await ImagePicker.launchImageLibraryAsync(options);
    if (!r.canceled && r.assets?.[0]) {
      const a = r.assets[0];
      if (!a.base64) return Alert.alert(t.unreadable, t.unreadableMsg);
      onPick({ uri: a.uri, base64: a.base64, width: a.width, height: a.height });
    }
  }

  const buttons = (
    <View style={{ flexDirection: 'row', gap: 10 }}>
      {Platform.OS !== 'web' && <View style={{ flex: 1 }}><Button title={t.camera} icon="camera" onPress={() => pick(true)} /></View>}
      <View style={{ flex: 1 }}>
        <Button title={t.gallery} icon="images" kind={Platform.OS === 'web' ? 'primary' : 'outline'} onPress={() => pick(false)} />
      </View>
    </View>
  );

  if (!photo)
    return (
      <Card>
        <View style={{ borderWidth: 2, borderStyle: 'dashed', borderColor: p.line, borderRadius: 16, alignItems: 'center',
          paddingVertical: 28, paddingHorizontal: 16, marginBottom: 14, backgroundColor: p.surface2 }}>
          <View style={{ width: 64, height: 64, borderRadius: 32, backgroundColor: p.accentSoft, alignItems: 'center', justifyContent: 'center', marginBottom: 12 }}>
            <Ionicons name="scan" size={32} color={p.accent} />
          </View>
          <Text style={[s.h2, { marginBottom: 6 }]}>{t.pickTitle}</Text>
          <Text style={[s.muted, { textAlign: 'center' }]}>{t.pickHint}</Text>
        </View>
        {buttons}
      </Card>
    );

  return (
    <Card>
      <Image source={{ uri: photo.uri }}
        style={[s.img, { marginBottom: 12, aspectRatio: photo.width && photo.height ? Math.max(0.75, photo.width / photo.height) : 4 / 3 }]} />
      {buttons}
    </Card>
  );
}
