for (const btn of document.querySelectorAll(".bd-header .search-button-field")) {
  btn.removeAttribute("data-bs-toggle");
  btn.removeAttribute("data-bs-original-title");
  btn.removeAttribute("title");
  btn.setAttribute("aria-keyshortcuts", "Control+K Meta+K");
  // Read the platform shortcut after the theme initializes.
  document.addEventListener("DOMContentLoaded", () => {
    btn.setAttribute("aria-label", btn.textContent.trim().replace(/\s+/g, " "));
  });
}

// The theme replaces the version label after it loads versions.json.
for (const button of document.querySelectorAll(".version-switcher__button")) {
  button.removeAttribute("aria-label");
  button.setAttribute("aria-description", "Choose documentation version");
}

for (const icon of document.querySelectorAll(".theme-switch-button i")) {
  icon.removeAttribute("title");
}

for (const summary of document.querySelectorAll("li.has-children > a + details > summary")) {
  const section = summary.parentElement.previousElementSibling;
  summary.setAttribute("aria-label", "Toggle " + section.textContent.trim());
}

for (const nav of document.querySelectorAll("nav.contents.local")) {
  nav.setAttribute("aria-label", "Tutorial contents");
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelector("#search-results .search-summary")?.setAttribute("role", "status");
});
