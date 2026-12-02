// Unchanged scripts/viser_result_folder.py browser JavaScript.
R"UMR(
<script>
(() => {
  const owner = parent.window;
  const doc = owner.document;
  const bridgeKey = "__umrResultDropdownScrollbarV1";
  if (owner[bridgeKey] && owner[bridgeKey].dispose) {
    owner[bridgeKey].dispose();
  }

  const inputId = __DROPDOWN_UUID__;
  const style = doc.createElement("style");
  style.dataset.umrResultDropdownScrollbar = "true";
  style.textContent = `
    .umr-result-clip-dropdown .mantine-ScrollArea-viewport > div {
      box-sizing: border-box !important;
      padding-bottom: 12px !important;
    }
    .umr-result-clip-dropdown [data-mantine-scrollbar][data-orientation="horizontal"] {
      display: flex !important;
      visibility: visible !important;
      opacity: 1 !important;
      pointer-events: auto !important;
      height: 10px !important;
      background: #e2e8f0 !important;
    }
    .umr-result-clip-dropdown [data-mantine-scrollbar][data-orientation="horizontal"]
      .mantine-ScrollArea-thumb {
      --thumb-opacity: 1 !important;
      min-width: 18px !important;
      opacity: 1 !important;
      background: #718096 !important;
      border: 2px solid #e2e8f0 !important;
      border-radius: 2px !important;
    }
  `;
  doc.head.appendChild(style);

  const visible = (element) => {
    if (!element) return false;
    const box = element.getBoundingClientRect();
    const css = owner.getComputedStyle(element);
    return box.width > 0 && box.height > 0 && css.display !== "none" && css.visibility !== "hidden";
  };

  let pendingOpen = false;
  const decorate = () => {
    if (!pendingOpen) return;
    const candidates = Array.from(doc.querySelectorAll(".mantine-Select-dropdown"));
    const popup = candidates.reverse().find(visible) || null;
    if (!popup) return;
    popup.classList.add("umr-result-clip-dropdown");
    pendingOpen = false;
  };

  const targetsResultInput = (target) => {
    const input = doc.getElementById(inputId);
    return !!input && target instanceof owner.Node &&
      (target === input || !!input.parentElement?.contains(target));
  };

  const requestDecoration = () => {
    pendingOpen = true;
    owner.requestAnimationFrame(decorate);
    owner.setTimeout(decorate, 0);
    owner.setTimeout(decorate, 50);
  };

  const onPointerDown = (event) => {
    if (targetsResultInput(event.target)) requestDecoration();
  };
  const onKeyDown = (event) => {
    const input = doc.getElementById(inputId);
    if (doc.activeElement === input && ["ArrowDown", "Enter", " "].includes(event.key)) {
      requestDecoration();
    }
  };

  const observer = new owner.MutationObserver(() => owner.requestAnimationFrame(decorate));
  observer.observe(doc.body, {
    childList: true,
    subtree: true,
    attributes: true,
  });
  doc.addEventListener("pointerdown", onPointerDown, true);
  doc.addEventListener("keydown", onKeyDown, true);

  owner[bridgeKey] = {
    dispose: () => {
      observer.disconnect();
      doc.removeEventListener("pointerdown", onPointerDown, true);
      doc.removeEventListener("keydown", onKeyDown, true);
      style.remove();
    },
  };
})();
</script>
)UMR"
