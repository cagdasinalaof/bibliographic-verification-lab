# Site build and QA notes

Static site for https://cagdasinalaof.github.io/bibliographic-verification-lab/ in English, Turkish, Simplified Chinese, Spanish and Korean. Nothing has been published.

## 1. Add the artwork (required)

| File | Status |
|---|---|
| `assets/bvl-logo.svg` | Required. Used in the header and as the browser icon. |
| `assets/manifox.png` | Required. Used once, in the support section. |
| `assets/bvl-evaluation-architecture-gold.svg` | Optional. Rebuild after adding it (see step 2). |

No stand-in logos are included. Until the files are added, the header shows the project name only and the support section shows the logo's text description.

The header background is white. If the logo is a light version made for dark backgrounds, use the dark version here.

## 2. Build (only if you change text or add the diagram)

    python3 site-src/build.py          # build, then check
    python3 site-src/build.py --check  # check only

Python 3.9 or later, no packages to install. The HTML files are already built.

- Text for each language: `site-src/content/*.json`. Edit there, not in the HTML.
- Page structure, links and metadata: `site-src/build.py`.
- When the diagram file is present, the build adds it to the Method section with a translated caption and alt text. The diagram itself was not available while these were written, so compare the wording with the picture first.
- Change `UPDATED` in `build.py` when you publish a new version. It sets the date in the sitemap.

## 3. Preview

Open `index.html` directly, or run `python3 -m http.server` in this folder and open http://localhost:8000/.

## 4. Publish

Use a `gh-pages` branch or a `/docs` folder, so site files stay apart from the software source. The address is the same either way. Copy the hidden `.nojekyll` file as well.

If you copy into the repository root, check first for existing `assets/`, `index.html`, `robots.txt` or `llms.txt`. This package has no README, LICENSE or CITATION file, so it cannot overwrite those.

`robots.txt` has no effect at this address. Crawlers read it only from the top of a domain, which here is `cagdasinalaof.github.io/robots.txt`. Submit `sitemap.xml` directly in Google Search Console and Bing Webmaster Tools.

## 5. Please confirm before publishing

These points were not spelled out in the brief:

1. Phase 2 is shown as June–July **2027**. The brief gave the months without a year.
2. The four prototype cards describe the features from their names. Check that the app matches, especially "SHA identifiers with CSV and JSON files".
3. "What happens to one case" says output outside the three labels is recorded as invalid. This follows from the TinyLlama result.
4. The 24-case repeat has no date on the page because none was given. It is labelled "Separate run".
5. The support section links to the README for transparency. The page does not say the README has a funding section.

## 6. What was checked

Browser checks used Chromium, with grey test images in place of the artwork and a font with the same widths as Georgia.

| Check | Result |
|---|---|
| No sideways scrolling: 5 languages at 16 widths, 320 to 1920 px | Pass |
| No word split across two lines, same pages and widths | Pass |
| axe-core, WCAG 2.0 to 2.2 A and AA plus best practice: 5 languages at 390 and 1280 px | 0 violations |
| Text contrast, calculated from the colour values used | Lowest 4.67:1 |
| Touch targets for menus, buttons and list links at 320, 390 and 1280 px | At least 44 px high |
| Keyboard: skip link, language menu, Escape, section links clear of the sticky header | Pass |
| Language switching with JavaScript off, and when opened from disk | Pass |
| Third-party requests while loading | None |
| Canonical, hreflang and x-default agree on all pages; JSON-LD and sitemap parse | Pass |
| Every figure and label in the four translations compared with English | Same |
| html-validate | No errors, apart from roles kept on purpose (below) |
| Worked example computed with the published rule at build time | Pass |

The roadmap table repeats its ARIA roles because some browsers drop table semantics when CSS stacks the cells on phones. html-validate reports these as redundant.

## 7. Not checked

- The translations have not been read by native speakers. Do this for Korean, Chinese and Spanish before publishing.
- External links were not opened. They are copied exactly from the brief.
- Safari, Firefox, real phones and screen readers were not tested.
- There is no social sharing image, because none was supplied. Links shared on social media will show text only.

## 8. Design choices worth knowing

- Bronze `#8C6828` on the subtle paper `#EFECE4` gives only 4.31:1, below the 4.5:1 minimum. The support section number uses the palette's darker `#7A5413`. The 3 px accent stays `#8C6828`.
- Questions come before Support, so that Support sits directly above the footer as the follow-up asked.
- Between 1024 and 1199 px the two support buttons stack. Side by side they would wrap to two lines and lose the 44 px height.
- Below 640 px the language list moves into the menu.

## Root integration

Original artwork added; five locale social cards generated from project identity. Shared root ARD referenced. Independent static QA ran 583 checks with zero failures. Live Google PSI pending.
