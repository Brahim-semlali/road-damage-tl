import * as ImagePicker from 'expo-image-picker';
import { ReactNode } from 'react';
import { ActivityIndicator, Alert, Image, Platform, Pressable, StyleSheet, Text, View } from 'react-native';
import { CLASS_ORDER, CLASSES, colors, pct } from './theme';

export type Photo = { uri: string; base64: string; width: number; height: number };

/** Text with **bold** segments, as sent by the server's interpretation. */
export function RichText({ text, style }: { text: string; style?: any }) {
  const parts = text.split(/(\*\*[^*]+\*\*)/g).filter(Boolean);
  return (
    <Text style={[styles.body, style]}>
      {parts.map((p, i) =>
        p.startsWith('**') ? (
          <Text key={i} style={{ fontWeight: '800', color: '#fff' }}>
            {p.slice(2, -2)}
          </Text>
        ) : (
          p
        ),
      )}
    </Text>
  );
}

export function Card({ children, style }: { children: ReactNode; style?: any }) {
  return <View style={[styles.card, style]}>{children}</View>;
}

export function Button({ title, onPress, disabled, kind = 'primary' }: {
  title: string; onPress: () => void; disabled?: boolean; kind?: 'primary' | 'ghost';
}) {
  return (
    <Pressable
      onPress={onPress}
      disabled={disabled}
      style={({ pressed }) => [
        styles.btn,
        kind === 'ghost' && styles.btnGhost,
        (pressed || disabled) && { opacity: 0.6 },
      ]}>
      <Text style={[styles.btnText, kind === 'ghost' && { color: colors.accent }]}>{title}</Text>
    </Pressable>
  );
}

export function Chip({ label, active, onPress }: { label: string; active: boolean; onPress: () => void }) {
  return (
    <Pressable onPress={onPress} style={[styles.chip, active && styles.chipOn]}>
      <Text style={[styles.chipText, active && { color: '#04121f' }]}>{label}</Text>
    </Pressable>
  );
}

export function ClassBadge({ label, big }: { label: string; big?: boolean }) {
  const c = CLASSES[label] ?? { fr: label, en: label, color: colors.accent };
  return (
    <View style={[styles.badge, { backgroundColor: c.color + '26', borderColor: c.color }]}>
      <Text style={[styles.badgeText, { color: c.color }, big && { fontSize: 22 }]}>{c.fr}</Text>
      <Text style={[styles.badgeSub, { color: c.color }]}>{c.en}</Text>
    </View>
  );
}

export function ProbBars({ probs }: { probs: Record<string, number> }) {
  return (
    <View style={{ gap: 8 }}>
      {CLASS_ORDER.filter((k) => k in probs).map((k) => (
        <View key={k} style={styles.barRow}>
          <Text style={styles.barLabel}>{CLASSES[k].fr}</Text>
          <View style={styles.track}>
            <View style={[styles.fill, { width: `${Math.max(1, probs[k] * 100)}%`, backgroundColor: CLASSES[k].color }]} />
          </View>
          <Text style={styles.barVal}>{(probs[k] * 100).toFixed(0)} %</Text>
        </View>
      ))}
    </View>
  );
}

export function B64Image({ b64, caption, ratio = 1 }: { b64: string; caption?: string; ratio?: number }) {
  return (
    <View style={{ flex: 1 }}>
      <Image source={{ uri: `data:image/jpeg;base64,${b64}` }} style={[styles.img, { aspectRatio: ratio }]} resizeMode="cover" />
      {caption ? <Text style={styles.caption}>{caption}</Text> : null}
    </View>
  );
}

export function Loading({ text }: { text: string }) {
  return (
    <Card style={{ alignItems: 'center', gap: 10 }}>
      <ActivityIndicator color={colors.accent} size="large" />
      <Text style={styles.muted}>{text}</Text>
    </Card>
  );
}

export function ErrorBox({ message }: { message: string }) {
  return (
    <Card style={{ borderColor: colors.danger }}>
      <Text style={{ color: colors.danger, fontWeight: '700', marginBottom: 4 }}>Erreur</Text>
      <Text style={styles.body}>{message}</Text>
    </Card>
  );
}

/** Camera / gallery buttons and the chosen photo. */
export function PhotoPicker({ photo, onPick }: { photo: Photo | null; onPick: (p: Photo) => void }) {
  async function pick(camera: boolean) {
    const perm = camera
      ? await ImagePicker.requestCameraPermissionsAsync()
      : await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (!perm.granted && Platform.OS !== 'web') {
      Alert.alert('Permission refusée', camera ? "L'accès à l'appareil photo est nécessaire." : "L'accès aux photos est nécessaire.");
      return;
    }
    const options: ImagePicker.ImagePickerOptions = { mediaTypes: ['images'], quality: 0.6, base64: true };
    const r = camera ? await ImagePicker.launchCameraAsync(options) : await ImagePicker.launchImageLibraryAsync(options);
    if (!r.canceled && r.assets?.[0]) {
      const a = r.assets[0];
      if (!a.base64) {
        Alert.alert('Photo illisible', "Impossible de lire cette photo. Essayez-en une autre.");
        return;
      }
      onPick({ uri: a.uri, base64: a.base64, width: a.width, height: a.height });
    }
  }
  return (
    <Card>
      <View style={{ flexDirection: 'row', gap: 10 }}>
        {Platform.OS !== 'web' && <View style={{ flex: 1 }}><Button title="📷  Prendre une photo" onPress={() => pick(true)} /></View>}
        <View style={{ flex: 1 }}><Button title="🖼️  Galerie" kind={Platform.OS === 'web' ? 'primary' : 'ghost'} onPress={() => pick(false)} /></View>
      </View>
      {photo && (
        <Image
          source={{ uri: photo.uri }}
          style={[styles.img, { marginTop: 12, aspectRatio: photo.width && photo.height ? photo.width / photo.height : 4 / 3 }]}
        />
      )}
    </Card>
  );
}

export const styles = StyleSheet.create({
  body: { color: colors.ink, fontSize: 15, lineHeight: 22 },
  muted: { color: colors.muted, fontSize: 13 },
  h2: { color: colors.ink, fontSize: 18, fontWeight: '800', marginBottom: 10 },
  card: { backgroundColor: colors.panel, borderColor: colors.line, borderWidth: 1, borderRadius: 14, padding: 14, marginBottom: 14 },
  btn: { backgroundColor: colors.accent, borderRadius: 10, paddingVertical: 12, alignItems: 'center' },
  btnGhost: { backgroundColor: 'transparent', borderWidth: 1, borderColor: colors.accent },
  btnText: { color: '#04121f', fontWeight: '800', fontSize: 15 },
  chip: { borderWidth: 1, borderColor: colors.line, borderRadius: 999, paddingHorizontal: 12, paddingVertical: 7, marginRight: 8, marginBottom: 8 },
  chipOn: { backgroundColor: colors.accent, borderColor: colors.accent },
  chipText: { color: colors.ink, fontSize: 13, fontWeight: '600' },
  badge: { borderWidth: 1, borderRadius: 12, paddingHorizontal: 14, paddingVertical: 8, alignSelf: 'flex-start' },
  badgeText: { fontWeight: '800', fontSize: 17 },
  badgeSub: { fontSize: 11, opacity: 0.85 },
  barRow: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  barLabel: { color: colors.muted, width: 92, fontSize: 13 },
  track: { flex: 1, height: 12, backgroundColor: '#0b121d', borderRadius: 6, overflow: 'hidden' },
  fill: { height: '100%', borderRadius: 6 },
  barVal: { color: colors.ink, width: 44, textAlign: 'right', fontWeight: '700', fontSize: 13 },
  img: { width: '100%', borderRadius: 10, backgroundColor: '#000' },
  caption: { color: colors.muted, fontSize: 11, textAlign: 'center', marginTop: 4 },
});

export { pct };
