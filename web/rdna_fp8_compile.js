// comfyui_rdna - verify & correct the compile widget when an fp8 weight_dtype is chosen.
//
// Any fp8 weight_dtype expands the torch.compile graph (extra quant / cast / dequant ops), and the
// cudagraph compile modes (reduce-overhead / max-autotune / cudagraphs) break on that exploded graph.
// This is a general torch.compile behavior, NOT platform-specific. So the only safe compile choice for
// an fp8 model is "max-autotune-no-cudagraphs" (autotune, no cudagraph capture). Whenever a node
// exposes BOTH a `weight_dtype` and a `compile` widget, we watch them and, the moment an fp8
// weight_dtype is paired with any compile-ON choice other than the safe one, snap `compile` to it -
// live in the node UI, on input change. No model introspection.
//
// Scope: any RDNA node carrying both widgets (the DiT loaders, the checkpoint/SDXL loaders, and the
// presets). RDNA Optimize (Model)/(VAE) have no weight_dtype, so they are naturally skipped.
import { app } from "../../scripts/app.js";

// Mirror of the COMPILE_MODES key in rdna_common.py. Keep in sync with the backend choice list.
const FP8_SAFE_COMPILE = "inductor (max-autotune-no-cudagraphs)";

// Every fp8 weight_dtype (fp8_e4m3fn / fp8_e4m3fn_fast / fp8_e5m2) takes the fp8 path; the non-fp8
// options are default / fp16 / bf16 / fp32. Prefix-match so any future fp8_* variant is covered too.
function isFp8(v) {
  return typeof v === "string" && v.startsWith("fp8");
}

// Corrected compile value for an (weight_dtype, compile) pair, or null when nothing needs fixing.
// "off" is always left as-is - we fix a bad compile mode, we never turn compile on.
function correctedCompile(weightDtype, compile) {
  if (isFp8(weightDtype) && compile !== "off" && compile !== FP8_SAFE_COMPILE) {
    return FP8_SAFE_COMPILE;
  }
  return null;
}

function notifyCorrection(node, fromValue) {
  const where = node?.title || node?.comfyClass || "RDNA node";
  console.info(
    `[RDNA] ${where}: fp8 weight_dtype + compile '${fromValue}' breaks cudagraph capture - ` +
      `corrected compile to '${FP8_SAFE_COMPILE}'.`,
  );
  try {
    app.extensionManager?.toast?.add({
      severity: "warn",
      summary: "RDNA: compile corrected for fp8",
      detail: `'${fromValue}' -> '${FP8_SAFE_COMPILE}' (the cudagraph compile modes break on the expanded fp8 graph).`,
      life: 6000,
    });
  } catch (e) {
    /* toast API is optional across frontend versions */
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

      // Re-validate the pair; correct `compile` in place (and redraw) if the combo is bad.
      const fix = (fromValue) => {
        const corrected = correctedCompile(wd.value, cp.value);
        if (corrected !== null) {
          cp.value = corrected;
          node.setDirtyCanvas?.(true, true);
          notifyCorrection(node, fromValue);
        }
      };

      // Wrap both widget callbacks so a change to EITHER input re-checks the pair. We set
      // cp.value directly (never cp.callback) inside fix(), so there is no callback recursion.
      const wrap = (widget, fromValueFn) => {
        if (widget._rdnaFp8Wrapped) return;
        const orig = widget.callback;
        widget.callback = function (value) {
          const r = orig ? orig.apply(this, arguments) : undefined;
          fix(fromValueFn(value));
          return r;
        };
        widget._rdnaFp8Wrapped = true;
      };
      // weight_dtype changed -> the offending value is the (unchanged) current compile.
      wrap(wd, () => cp.value);
      // compile changed -> the offending value is the new compile the user just picked.
      wrap(cp, (value) => value);
      return true;
    };

    // Widgets are normally built before nodeCreated; retry once next tick if not yet present.
    if (!attach()) setTimeout(attach, 0);
  },
});
