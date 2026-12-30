// Reuse the duplicate title for the Sphinx-Gallery intro, without RST references.
for (const card of document.querySelectorAll(".sphx-glr-thumbcontainer[tooltip]")) {
  const title = card.querySelector(".sphx-glr-thumbnail-title");
  const intro = card.getAttribute("tooltip").trim();
  if (!title || !intro || intro === title.textContent.trim()) {
    continue;
  }
  title.textContent = intro
    .replace(/`<([\w-]+)_>`_/g, "$1")
    .replace(/\s*\[\d+\]_|\s*<[\w-]+>/g, "");
  title.className = "tutorial-summary";
}
