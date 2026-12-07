import { useColorScheme } from 'react-native';
import { useSettings } from './settings';

export type Palette = {
  dark: boolean;
  bg: string;
  surface: string;
  surface2: string;
  line: string;
  ink: string;
  muted: string;
  accent: string;
  accentInk: string;
  accentSoft: string;
  danger: string;
  success: string;
  shadow: string;
  gradient: readonly [string, string, ...string[]];
};

const dark: Palette = {
  dark: true,
  bg: '#0b1220',
  surface: '#121c2e',
  surface2: '#18253b',
  line: '#24344f',
  ink: '#eaf1fb',
  muted: '#93a4bd',
  accent: '#4cc3ff',
  accentInk: '#03131f',
  accentSoft: 'rgba(76,195,255,0.14)',
  danger: '#ff6b6b',
  success: '#3ecf8e',
  shadow: '#000000',
  gradient: ['#123a68', '#0f5f7a', '#0c3b52'],
};

const light: Palette = {
  dark: false,
  bg: '#f3f6fb',
  surface: '#ffffff',
  surface2: '#eef3fa',
  line: '#dde5f0',
  ink: '#0f1b2d',
  muted: '#5d6b80',
  accent: '#0b84d8',
  accentInk: '#ffffff',
  accentSoft: 'rgba(11,132,216,0.10)',
  danger: '#d63c3c',
  success: '#1f9e66',
  shadow: '#1b2b44',
  gradient: ['#0a5fa8', '#0b84d8', '#0f8fa3'], // stays dark enough for the white title and buttons
};

/** Condition classes, from best to worst; colours tuned for both themes. */
export const CLASS_ORDER = ['good', 'satisfactory', 'poor', 'very_poor'] as const;
export const CLASS_COLORS: Record<string, { dark: string; light: string }> = {
  good: { dark: '#3ecf8e', light: '#16935c' },
  satisfactory: { dark: '#a3d94f', light: '#5e9a12' },
  poor: { dark: '#ffb547', light: '#c97700' },
  very_poor: { dark: '#ff6b6b', light: '#d63c3c' },
};

export function classColor(label: string, p: Palette) {
  const c = CLASS_COLORS[label];
  return c ? (p.dark ? c.dark : c.light) : p.accent;
}

export function usePalette(): Palette {
  const { settings } = useSettings();
  const system = useColorScheme();
  const mode = settings.theme === 'system' ? (system === 'light' ? 'light' : 'dark') : settings.theme;
  return mode === 'light' ? light : dark;
}

export const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)} %`;
