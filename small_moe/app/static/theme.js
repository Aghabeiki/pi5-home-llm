"use strict";
// Light or dark like Home Assistant, in whose page this one is shown. Opened alone, or
// if that cannot be read: like the system.
function followTheme() {
  let dark = matchMedia("(prefers-color-scheme: dark)").matches;
  try {
    if (window.parent !== window) {
      const outer = window.parent.document.documentElement;
      const probe = document.createElement("i");
      probe.style.color = window.parent.getComputedStyle(outer).getPropertyValue("--primary-background-color");
      if (probe.style.color) {
        document.documentElement.append(probe);
        const rgb = getComputedStyle(probe).color.match(/^rgba?\((\d+), (\d+), (\d+)/);
        probe.remove();
        if (rgb) dark = 0.3 * rgb[1] + 0.59 * rgb[2] + 0.11 * rgb[3] < 128;
      }
    }
  } catch (e) { /* another site's page: not readable */ }
  document.documentElement.dataset.theme = dark ? "dark" : "light";
}
followTheme();
