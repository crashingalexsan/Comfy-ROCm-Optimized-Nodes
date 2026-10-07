// comfyui_rdna - enlarge node input tooltips for the long per-gfx-family guidance. Targets the stable
// .node-tooltip class with !important so it survives the frontend's Vue scope hash changing.
const RDNA_TOOLTIP_CSS = `
.node-tooltip {
  max-width: min(1200px, 92vw) !important;  /* core default: 30vw */
  font-size: 15px !important;              /* core default: inherited (small) */
  line-height: 1.5 !important;
  padding: 10px 13px !important;           /* core default: 4px 8px */
}
`;

if (!document.getElementById("comfyui-rdna-tooltip-style")) {
  const el = document.createElement("style");
  el.id = "comfyui-rdna-tooltip-style";
  el.textContent = RDNA_TOOLTIP_CSS;
  document.head.appendChild(el);
}
