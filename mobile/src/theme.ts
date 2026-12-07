export const colors = {
  bg: '#0f1724',
  panel: '#162236',
  panel2: '#1c2b44',
  line: '#2a3b57',
  ink: '#e8eef7',
  muted: '#9fb0c8',
  accent: '#4cc3ff',
  danger: '#ff5d5d',
};

export const CLASSES: Record<string, { fr: string; en: string; color: string }> = {
  good: { fr: 'Bon état', en: 'Good', color: '#3ecf8e' },
  satisfactory: { fr: 'Satisfaisant', en: 'Satisfactory', color: '#9bd34a' },
  poor: { fr: 'Mauvais', en: 'Poor', color: '#ffb547' },
  very_poor: { fr: 'Très mauvais', en: 'Very poor', color: '#ff5d5d' },
};

export const CLASS_ORDER = ['good', 'satisfactory', 'poor', 'very_poor'];

export const pct = (x: number) => `${(x * 100).toFixed(1)} %`;
