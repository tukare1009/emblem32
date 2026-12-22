// Runs before the page is drawn, so the wrong theme never flashes.
const saved = localStorage.getItem("theme");
const dark = matchMedia("(prefers-color-scheme: dark)").matches;
document.documentElement.dataset.theme = saved ?? (dark ? "dark" : "light");
