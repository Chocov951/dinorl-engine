(() => {
  const keywords = new Set(["fn", "let", "var", "if", "else", "return"]);
  const lexemes = /\/\/[^\n]*|[A-Za-z_][A-Za-z_0-9]*|[0-9]+(?:\.[0-9]+)?|->|&&|\|\||[<>!=]=|[(){}:;,.+*/!<>=-]/g;

  window.createDslEditor = function createDslEditor(input) {
    const container = input.parentElement;
    const layer = container.querySelector("pre");
    const catalog = Object.fromEntries(
      Object.entries(JSON.parse(container.dataset.catalog)).map(([key, names]) => [key, new Set(names)]),
    );
    let diagnostic = null;
    let marker = null;

    function syncScroll() {
      layer.scrollTop = input.scrollTop;
      layer.scrollLeft = input.scrollLeft;
    }

    function render() {
      const source = input.value;
      const fragment = document.createDocumentFragment();
      const lines = diagnostic ? source.split("\n") : [];
      const line = lines[diagnostic?.line - 1];
      // Compiler columns count Unicode characters; string indices count UTF-16 units.
      const range = line === undefined ? -1
        : lines.slice(0, diagnostic.line - 1).reduce((offset, content) => offset + content.length + 1, 0)
          + Array.from(line).slice(0, diagnostic.column - 1).join("").length;
      marker = null;

      function append(value, kind) {
        if (!value) return;
        if (!kind) {
          fragment.append(value);
          return;
        }
        const span = document.createElement("span");
        span.className = kind;
        span.textContent = value;
        fragment.append(span);
      }

      function appendMarker(value, kind = "") {
        marker = document.createElement("span");
        marker.className = `dsl-diagnostic ${kind}`.trim();
        marker.dataset.line = diagnostic.line;
        marker.dataset.column = diagnostic.column;
        marker.textContent = value || "\u00a0";
        fragment.append(marker);
      }

      function segment(start, value, kind = "") {
        const offset = range - start;
        if (offset >= 0 && offset < value.length) {
          const rest = value.slice(offset);
          const width = rest.startsWith("\n") ? 0
            : kind ? rest.length : (Array.from(rest)[0]?.length || 0);
          append(value.slice(0, offset), kind);
          appendMarker(rest.slice(0, width), kind);
          append(rest.slice(width), kind);
        } else {
          append(value, kind);
        }
      }

      let end = 0;
      let previous = "";
      for (const match of source.matchAll(lexemes)) {
        const value = match[0];
        segment(end, source.slice(end, match.index));
        end = match.index + value.length;
        let kind = "";
        if (value.startsWith("//")) kind = "dsl-comment";
        else if (previous === "." && catalog.fields.has(value)) kind = "dsl-field";
        else if (keywords.has(value)) kind = "dsl-keyword";
        else if (catalog.types.has(value)) kind = "dsl-type";
        else if (catalog.constants.has(value)) kind = "dsl-constant";
        else if (catalog.builtins.has(value)) kind = "dsl-builtin";
        else if (/^[0-9]/.test(value)) kind = "dsl-number";
        segment(match.index, value, kind);
        previous = value.startsWith("//") ? previous : value;
      }
      segment(end, source.slice(end));
      if (range === source.length) appendMarker("");
      else if (source.endsWith("\n")) fragment.append("\u200b");
      layer.replaceChildren(fragment);
      syncScroll();
    }

    function refresh() {
      diagnostic = null;
      input.removeAttribute("aria-invalid");
      render();
    }

    function mark(error) {
      if (!Number.isInteger(error.line) || error.line < 1 ||
          !Number.isInteger(error.column) || error.column < 1) return;
      diagnostic = error;
      input.setAttribute("aria-invalid", "true");
      render();
      if (marker) {
        const bounds = layer.getBoundingClientRect();
        const target = marker.getBoundingClientRect();
        if (target.top < bounds.top || target.bottom > bounds.bottom) {
          input.scrollTop += target.top - bounds.top - input.clientHeight / 3;
        }
        if (target.left < bounds.left || target.right > bounds.right) {
          input.scrollLeft += target.left - bounds.left - input.clientWidth / 3;
        }
        syncScroll();
      }
    }

    input.addEventListener("input", refresh);
    input.addEventListener("keydown", event => {
      if (event.key !== "Tab" || event.shiftKey || event.ctrlKey || event.altKey ||
          event.metaKey || event.isComposing || input.readOnly) return;
      event.preventDefault();
      // Use the browser edit command when available so Ctrl+Z can undo the insertion.
      if (document.execCommand?.("insertText", false, "\t")) return;
      input.setRangeText("\t", input.selectionStart, input.selectionEnd, "end");
      input.dispatchEvent(new Event("input", {bubbles:true}));
    });
    input.addEventListener("scroll", syncScroll, {passive: true});
    new ResizeObserver(() => {
      layer.style.width = `${input.clientWidth}px`;
      layer.style.height = `${input.clientHeight}px`;
      syncScroll();
    }).observe(input);
    container.classList.add("dsl-highlighted");
    refresh();
    return {mark, refresh};
  };
})();
