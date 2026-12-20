# The site

Built with [Hugo](https://gohugo.io), from the pages in `content` and the examples in this repository. To see it while changing it:

```bash
brew install hugo emscripten
make web
hugo server -s docs
```

- **Examples:** each one listed in [examples/README.md](../examples/README.md) gets a page from its README, and one for each of its source files. Nothing has to be added here.
- **Tabs:** with the line `<!-- notes -->` in its README, an example has tabs. Example is what's before that line, Notes is what's after it, and Source is the code, without `index.html`. GitHub doesn't show the line.
- **Demos:** an example with tabs and an `index.html` has a Demo tab too. Its looks, buttons and charts come from `src/web`. `make web` builds these, and without it the site has everything else.
- **Groups:** the list on the left is split into groups, which are in `hugo.toml`.
- **Opening page:** its notes are the section "What's a tensor?" of the main README.
- **Other pages:** Markdown files in `content`.

A push to `main` publishes it, with `.github/workflows/site.yml`.
