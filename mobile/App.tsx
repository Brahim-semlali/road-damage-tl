import { StatusBar } from 'expo-status-bar';
import { useState } from 'react';
import { Pressable, SafeAreaView, StyleSheet, Text, View } from 'react-native';
import { CompareScreen, DiagnosticScreen, SettingsScreen } from './src/screens';
import { SettingsProvider } from './src/settings';
import { colors } from './src/theme';

const TABS = [
  { key: 'diag', label: 'Diagnostic', icon: '🔍', Screen: DiagnosticScreen },
  { key: 'cmp', label: 'Comparer', icon: '⚖️', Screen: CompareScreen },
  { key: 'set', label: 'Réglages', icon: '⚙️', Screen: SettingsScreen },
] as const;

export default function App() {
  const [tab, setTab] = useState<(typeof TABS)[number]['key']>('diag');
  return (
    <SettingsProvider>
      <SafeAreaView style={s.root}>
        <StatusBar style="light" />
        <View style={s.header}>
          <Text style={s.title}>🛣️ Road Damage</Text>
          <Text style={s.subtitle}>Classification de l'état des routes · Transfer Learning</Text>
        </View>
        <View style={{ flex: 1 }}>
          {TABS.map(({ key, Screen }) => (
            // screens stay mounted so a result is kept when switching tabs
            <View key={key} style={[StyleSheet.absoluteFill, { display: tab === key ? 'flex' : 'none' }]}>
              <Screen />
            </View>
          ))}
        </View>
        <View style={s.tabbar}>
          {TABS.map((t) => (
            <Pressable key={t.key} onPress={() => setTab(t.key)} style={s.tab}>
              <Text style={{ fontSize: 20, opacity: tab === t.key ? 1 : 0.5 }}>{t.icon}</Text>
              <Text style={[s.tabText, tab === t.key && { color: colors.accent }]}>{t.label}</Text>
            </Pressable>
          ))}
        </View>
      </SafeAreaView>
    </SettingsProvider>
  );
}

const s = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.bg },
  header: { paddingHorizontal: 16, paddingTop: 44, paddingBottom: 10, borderBottomWidth: 1, borderBottomColor: colors.line },
  title: { color: colors.ink, fontSize: 22, fontWeight: '800' },
  subtitle: { color: colors.muted, fontSize: 12, marginTop: 2 },
  tabbar: { flexDirection: 'row', borderTopWidth: 1, borderTopColor: colors.line, backgroundColor: colors.panel, paddingBottom: 18, paddingTop: 8 },
  tab: { flex: 1, alignItems: 'center', gap: 2 },
  tabText: { color: colors.muted, fontSize: 12, fontWeight: '600' },
});
