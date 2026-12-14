// White-primary / light-green chart palette.
export const C = {
  dark: '#356b48',
  main: '#78b98c',
  soft: '#a8d5b5',
  pale: '#dcefe1',
  bg: '#f4faf5',
  grid: '#e3ebe5',
  text: '#17231b',
  text2: '#68756c',
  neutral: '#c9d3cc',
  warm: '#d9b26a', // used sparingly for "unknown / missing"
};
// sequential greens for multi-series (6 classes)
export const CLASS_COLORS = { ACK: '#356b48', BCC: '#4f8a61', MEL: '#78b98c', NEV: '#a8d5b5', SEK: '#c7e5cf', SCC: '#8fa897' };
export const axis = { tick: { fill: C.text2, fontSize: 12 }, axisLine: { stroke: C.grid }, tickLine: false };
export const tooltipStyle = {
  contentStyle: { borderRadius: 10, border: `1px solid ${C.grid}`, boxShadow: '0 4px 16px rgba(23,35,27,0.06)', fontSize: 13 },
  cursor: { fill: C.bg },
};
