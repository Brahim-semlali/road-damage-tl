import { Ionicons } from '@expo/vector-icons';
import { LinearGradient } from 'expo-linear-gradient';
import { StatusBar } from 'expo-status-bar';
import { useState } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';
import { useT } from './src/i18n';
import { CompareScreen, DiagnosticScreen, SettingsScreen } from './src/screens';
import { SettingsProvider, useSettings } from './src/settings';
import { usePalette } from './src/theme';

const TABS = [
  { key: 'diag', icon: 'scan', label: 'tabDiagnostic', Screen: DiagnosticScreen },
  { key: 'cmp', icon: 'git-compare', label: 'tabCompare', Screen: CompareScreen },
  { key: 'set', icon: 'settings', label: 'tabSettings', Screen: SettingsScreen },
] as const;

export default function App() {
  return (
    <SettingsProvider>
      <Shell />
    </SettingsProvider>
  );
}

function Shell() {
  const [tab, setTab] = useState<(typeof TABS)[number]['key']>('diag');
  const p = usePalette();
  const t = useT();
  const { settings, update } = useSettings();
  const nextTheme = p.dark ? 'light' : 'dark';

  return (
    <View style={[s.root, { backgroundColor: p.bg }]}>
      <StatusBar style={p.dark ? 'light' : 'light'} />
      <LinearGradient colors={p.gradient} start={{ x: 0, y: 0 }} end={{ x: 0.2, y: 1 }} style={s.header}>
        <View style={{ flexDirection: 'row', alignItems: 'center' }}>
          <View style={s.logo}>
            <Ionicons name="car-sport" size={22} color="#fff" />
          </View>
          <View style={{ flex: 1, marginLeft: 12 }}>
            <Text style={s.title}>{t.appTitle}</Text>
            <Text style={s.subtitle}>{t.appSubtitle}</Text>
          </View>
          <Pressable onPress={() => update({ lang: settings.lang === 'fr' ? 'en' : 'fr' })} style={s.pill}
            accessibilityLabel="language">
            <Text style={s.pillText}>{settings.lang === 'fr' ? 'FR' : 'EN'}</Text>
          </Pressable>
          <Pressable onPress={() => update({ theme: nextTheme })} style={[s.pill, { marginLeft: 8 }]} accessibilityLabel="theme">
            <Ionicons name={p.dark ? 'sunny' : 'moon'} size={17} color="#fff" />
          </Pressable>
        </View>
      </LinearGradient>

      <View style={{ flex: 1 }}>
        {TABS.map(({ key, Screen }) => (
          // screens stay mounted so a result is kept when switching tabs
          <View key={key} style={[StyleSheet.absoluteFill, { display: tab === key ? 'flex' : 'none' }]}>
            <Screen />
          </View>
        ))}
      </View>

      <View style={[s.tabbar, { backgroundColor: p.surface, borderTopColor: p.line }]}>
        {TABS.map((x) => {
          const on = tab === x.key;
          return (
            <Pressable key={x.key} onPress={() => setTab(x.key)} style={s.tab}>
              <View style={[s.tabIcon, on && { backgroundColor: p.accentSoft }]}>
                <Ionicons name={on ? x.icon : (`${x.icon}-outline` as any)} size={22} color={on ? p.accent : p.muted} />
              </View>
              <Text style={[s.tabText, { color: on ? p.accent : p.muted }, on && { fontWeight: '800' }]}>{t[x.label]}</Text>
            </Pressable>
          );
        })}
      </View>
    </View>
  );
}

const s = StyleSheet.create({
  root: { flex: 1 },
  header: { paddingHorizontal: 18, paddingTop: 54, paddingBottom: 18, borderBottomLeftRadius: 24, borderBottomRightRadius: 24 },
  logo: { width: 44, height: 44, borderRadius: 14, backgroundColor: 'rgba(255,255,255,0.18)', alignItems: 'center', justifyContent: 'center' },
  title: { color: '#fff', fontSize: 22, fontWeight: '900', letterSpacing: 0.2 },
  subtitle: { color: 'rgba(255,255,255,0.82)', fontSize: 12.5, marginTop: 2 },
  pill: { minWidth: 40, height: 34, paddingHorizontal: 10, borderRadius: 17, backgroundColor: 'rgba(255,255,255,0.18)',
    borderWidth: 1, borderColor: 'rgba(255,255,255,0.35)', alignItems: 'center', justifyContent: 'center' },
  pillText: { color: '#fff', fontWeight: '900', fontSize: 13 },
  tabbar: { flexDirection: 'row', borderTopWidth: 1, paddingBottom: 22, paddingTop: 8 },
  tab: { flex: 1, alignItems: 'center', gap: 3 },
  tabIcon: { paddingHorizontal: 18, paddingVertical: 4, borderRadius: 14 },
  tabText: { fontSize: 11.5, fontWeight: '600' },
});
