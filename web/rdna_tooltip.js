// comfyui_rdna - make node input tooltips bigger.
//
// The RDNA loader / optimizer inputs carry long per-gfx-family guidance in their tooltips.
// ComfyUI's widget-tooltip element (.node-tooltip) is a Vue-scoped style with max-width:30vw
// and no explicit font-size, which cramps that text. We override it on the *stable*
// .node-tooltip class with !important, so the tweak survives the frontend's scope-hash
// (data-v-xxxx) changing between versions. .node-tooltip already uses white-space:pre-wrap,
// so wrapping/newlines keep working - we only change the size.
//
// Tweak these to taste, then restart ComfyUI and hard-refresh the browser (Ctrl/Cmd+Shift+R):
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
