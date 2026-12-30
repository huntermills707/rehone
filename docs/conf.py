"""Settings of the site. Build it with `sphinx-build -W docs docs/_build`."""

project = "rehone"
author = "Hunter Mills"
extensions = ["myst_parser"]
exclude_patterns = [
    "_build",
    # Internal pages
    "backlog.md",
    "design-notes.md",
    "openspec-brief.md",
    "prototypes",
]
myst_heading_anchors = 3  # for links such as api.md#cvsearch

html_theme = "furo"
html_title = "rehone"
html_baseurl = "https://huntermills707.github.io/rehone/"
html_copy_source = False
html_show_copyright = False
