// Unchanged browser JavaScript from scripts/viser_mujoco_viewer.py.
R"UMR(
<script>
(() => {
  const owner = parent.window;
  const bridgeKey = "__umrViserShortcutBridgeV1";
  if (owner[bridgeKey] && owner[bridgeKey].dispose) {
    owner[bridgeKey].dispose();
  }
  const ids = __BINDINGS__;
  const repeatable = new Set(["step_back", "step_forward", "seek_back", "seek_forward"]);
  const isEditable = (target) => {
    if (!(target instanceof parent.HTMLElement)) return false;
    const tag = target.tagName.toLowerCase();
    return tag === "input" || tag === "textarea" || tag === "select" || target.isContentEditable;
  };
  const click = (name) => {
    const element = parent.document.getElementById(ids[name]);
    if (element) element.click();
  };
  const onKeyDown = (event) => {
    if (isEditable(event.target) || isEditable(parent.document.activeElement)) return;
    let action = null;
    if ((event.ctrlKey || event.metaKey) && !event.altKey) {
      if (event.code === "KeyP") action = "snapshot";
      else if (event.code === "KeyV") action = "record";
    } else if (!event.ctrlKey && !event.metaKey && !event.altKey) {
      const keymap = {
        Space: "play",
        KeyR: "reset",
        KeyA: "step_back",
        KeyD: "step_forward",
        KeyQ: "seek_back",
        KeyE: "seek_forward",
        KeyF: "camera",
      };
      action = keymap[event.code] || null;
    }
    if (action === null || (event.repeat && !repeatable.has(action))) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    click(action);
  };
  owner.addEventListener("keydown", onKeyDown, true);
  owner[bridgeKey] = {
    dispose: () => owner.removeEventListener("keydown", onKeyDown, true),
  };
})();
</script>
)UMR"
