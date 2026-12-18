/*
 * Zoom/pan and keyboard control for the case viewer (Dash serves assets/ automatically).
 *
 * #case-viewport  fixed-size window; #case-stage holds the two images (run A / B)
 * at their natural size and is moved with a CSS transform. Both images share
 * the stage, so switching runs keeps the exact zoom and position.
 *
 *   wheel            zoom around the cursor
 *   drag             pan
 *   double-click, 0  fit to the window
 *   + / -            zoom around the centre
 *   Space            switch run (clicks #toggle-run-button)
 *
 * Dash may re-create elements, so everything is looked up by id on each event
 * and all listeners sit on document/window. Keys are caught in the capture
 * phase so a focused dropdown or button never sees the Space press; only real
 * text entry (e.g. an open dropdown's search box) keeps its keys.
 */
(function () {
  "use strict";

  const MIN_SCALE = 0.02;
  const MAX_SCALE = 40;
  const state = {
    scale: 1, tx: 0, ty: 0, width: 0, height: 0, drag: null, needsFit: false,
  };

  const $ = (id) => document.getElementById(id);

  function apply() {
    const stage = $("case-stage");
    if (!stage) return;
    stage.style.width = state.width + "px";
    stage.style.height = state.height + "px";
    stage.style.transform =
      `translate(${state.tx}px, ${state.ty}px) scale(${state.scale})`;
    stage.classList.toggle("pixelated", state.scale > 1.5);
    const zoom = $("viewer-zoom");
    if (zoom) zoom.textContent = state.width ? `${Math.round(state.scale * 100)}%` : "";
  }

  function fit() {
    const viewport = $("case-viewport");
    if (!viewport || !state.width) return;
    const vw = viewport.clientWidth;
    const vh = viewport.clientHeight;
    if (!vw || !vh) {
      // hidden (e.g. the Case tab is not shown yet): fit once it is visible
      state.needsFit = true;
      return;
    }
    state.needsFit = false;
    state.scale = Math.min(vw / state.width, vh / state.height);
    state.tx = (vw - state.width * state.scale) / 2;
    state.ty = (vh - state.height * state.scale) / 2;
    apply();
  }

  // Zoom by `factor` keeping viewport point (px, py) fixed.
  function zoomAt(factor, px, py) {
    if (!(state.scale > 0)) return;
    const scale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, state.scale * factor));
    const k = scale / state.scale;
    state.tx = px - (px - state.tx) * k;
    state.ty = py - (py - state.ty) * k;
    state.scale = scale;
    apply();
  }

  function zoomAtCentre(factor) {
    const viewport = $("case-viewport");
    if (!viewport) return;
    zoomAt(factor, viewport.clientWidth / 2, viewport.clientHeight / 2);
  }

  function inViewport(target) {
    return target instanceof Element && target.closest("#case-viewport") !== null;
  }

  const NON_TEXT_INPUTS = new Set([
    "button", "checkbox", "radio", "range", "submit", "reset", "file", "color",
  ]);

  function isTyping(target) {
    if (!(target instanceof HTMLElement)) return false;
    if (target.isContentEditable) return true;
    // an open dropdown owns the keyboard; its options live in a popover outside
    // the dropdown element, so check the page rather than the target's ancestors
    if (document.querySelector('[aria-expanded="true"]')) return true;
    if (target.closest('[role="listbox"], [role="option"], [role="menu"]')) return true;
    if (target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement) {
      return true;
    }
    return target instanceof HTMLInputElement && !NON_TEXT_INPUTS.has(target.type);
  }

  function isSpace(e) {
    return e.code === "Space" || e.key === " ";
  }

  function caseTabVisible() {
    const viewport = $("case-viewport");
    return viewport !== null && viewport.offsetParent !== null;
  }

  // A new image size (new view or case) refits; the same size (other run, other
  // slice) keeps the current zoom so the same spot can be compared.
  document.addEventListener(
    "load",
    (e) => {
      const img = e.target;
      if (!(img instanceof HTMLImageElement)) return;
      if (img.id !== "case-image-a" && img.id !== "case-image-b") return;
      const w = img.naturalWidth;
      const h = img.naturalHeight;
      if (w && h && (w !== state.width || h !== state.height)) {
        state.width = w;
        state.height = h;
        fit();
      }
    },
    true // load does not bubble; capture it
  );

  document.addEventListener(
    "wheel",
    (e) => {
      if (!inViewport(e.target) || !state.width) return;
      e.preventDefault();
      const rect = $("case-viewport").getBoundingClientRect();
      zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX - rect.left, e.clientY - rect.top);
    },
    { passive: false }
  );

  document.addEventListener("mousedown", (e) => {
    if (e.button !== 0 || !inViewport(e.target)) return;
    e.preventDefault();
    state.drag = { x: e.clientX, y: e.clientY, tx: state.tx, ty: state.ty };
    $("case-viewport").classList.add("dragging");
  });

  document.addEventListener("mousemove", (e) => {
    if (!state.drag) return;
    state.tx = state.drag.tx + (e.clientX - state.drag.x);
    state.ty = state.drag.ty + (e.clientY - state.drag.y);
    apply();
  });

  document.addEventListener("mouseup", () => {
    if (!state.drag) return;
    state.drag = null;
    const viewport = $("case-viewport");
    if (viewport) viewport.classList.remove("dragging");
  });

  document.addEventListener("dblclick", (e) => {
    if (inViewport(e.target)) fit();
  });

  window.addEventListener(
    "keydown",
    (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (isTyping(e.target) || !caseTabVisible()) return;

      if (isSpace(e)) {
        // no page scroll, no button activation, no dropdown opening
        e.preventDefault();
        e.stopPropagation();
        if (e.repeat) return; // holding Space must not flicker between runs
        const button = $("toggle-run-button");
        if (button) button.click();
        if (document.activeElement instanceof HTMLElement) {
          document.activeElement.blur();
        }
      } else if (e.key === "0") {
        fit();
      } else if (e.key === "+" || e.key === "=") {
        zoomAtCentre(1.25);
      } else if (e.key === "-" || e.key === "_") {
        zoomAtCentre(0.8);
      }
    },
    true
  );

  // A focused button fires its own click on Space keyup; suppress it.
  window.addEventListener(
    "keyup",
    (e) => {
      if (isSpace(e) && !isTyping(e.target) && caseTabVisible()) {
        e.preventDefault();
        e.stopPropagation();
      }
    },
    true
  );

  window.addEventListener("resize", () => {
    if (state.width) fit();
  });

  // Images can load while the Case tab is hidden; fit once it is shown.
  setInterval(() => {
    if (state.needsFit) fit();
  }, 250);
})();
