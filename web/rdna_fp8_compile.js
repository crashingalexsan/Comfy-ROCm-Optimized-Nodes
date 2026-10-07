// comfyui_rdna - an fp8 weight_dtype expands the torch.compile graph and the cudagraph compile modes
// break on it, so on RDNA nodes with both `weight_dtype` and `compile` widgets, snap compile to the
// no-cudagraphs mode whenever fp8 is paired with another compile-on choice.
import { app } from "../../scripts/app.js";

// Must match the COMPILE_MODES key in rdna_common.py.
const FP8_SAFE_COMPILE = "inductor (max-autotune-no-cudagraphs)";

function isFp8(v) {
  return typeof v === "string" && v.startsWith("fp8");
}

// null when nothing needs fixing; "off" is never changed.
function correctedCompile(weightDtype, compile) {
  if (isFp8(weightDtype) && compile !== "off" && compile !== FP8_SAFE_COMPILE) {
    return FP8_SAFE_COMPILE;
  }
  return null;
}

function notifyCorrection(node, fromValue) {
  const toast = app.extensionManager?.toast;
  const detail = `'${fromValue}' -> '${FP8_SAFE_COMPILE}' (the cudagraph compile modes break on the expanded fp8 graph).`;
  if (toast) {
    toast.add({ severity: "warn", summary: "RDNA: compile corrected for fp8", detail, life: 6000 });
  } else {
    console.info(`[RDNA] ${node.title || node.comfyClass}: compile corrected ${detail}`);
  }
}

app.registerExtension({
  name: "comfyui_rdna.fp8_compile_guard",
  nodeCreated(node) {
    if (!node?.comfyClass?.startsWith?.("RDNA")) return;

    const attach = () => {
      const wd = node.widgets?.find((w) => w.name === "weight_dtype");
      const cp = node.widgets?.find((w) => w.name === "compile");
      if (!wd || !cp) return false;

      const fix = (fromValue) => {
        const corrected = correctedCompile(wd.value, cp.value);
        if (corrected !== null) {
          cp.value = corrected;
          node.setDirtyCanvas?.(true, true);
          notifyCorrection(node, fromValue);
        }
      };

      // fix() sets cp.value directly (never cp.callback), so there is no recursion.
      const wrap = (widget, fromValueFn) => {
        const orig = widget.callback;
        widget.callback = function (value) {
          const r = orig ? orig.apply(this, arguments) : undefined;
          fix(fromValueFn(value));
          return r;
        };
      };
      wrap(wd, () => cp.value);
      wrap(cp, (value) => value);
      return true;
    };

    // Widgets are normally built before nodeCreated; retry once next tick if not.
    if (!attach()) setTimeout(attach, 0);
  },
});
