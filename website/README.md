# ManiMux website

English, buildless HTML/CSS/JavaScript with local fonts and pre-rendered video.
No application dependencies, robot connection, analytics, or live GPU rendering.

## Build and preview

From the repository root:

```bash
node --check website/app.js
python3 website/build.py
python3 -m http.server 18087 --bind 127.0.0.1 --directory website/dist
```

Open http://127.0.0.1:18087/. Serve the generated `website/dist/` directory,
which contains both the homepage and guide. The build validates local links,
HTML IDs, guide anchors, and repository references, and removes stale build output.

## Publication

`.github/workflows/docs.yml` builds and deploys GitHub Pages on relevant pushes to
`main`, or on manual dispatch. The public routes are:

- Homepage: https://sii-liulab.github.io/manimux/
- Guide: https://sii-liulab.github.io/manimux/guideline.html

The repository-root `guideline.html` remains the canonical documentation source.
Do not maintain a second copy inside `website/`. The build copies the guide and its
media, and converts links to repository files into GitHub links. Old homepage
anchors such as `#support` and `#install` redirect to the guide. Hashes used by the
new homepage retain their homepage meaning; `#manimux` redirects to guide overview.

The earlier private Sites preview is a separate publication. GitHub Pages is the
public deployment maintained by this workflow; no Sites credentials or identity
are needed to build it.

## Media and interaction

The opening plays a complete Grid Shot match at 1×, with a separate crop for
portrait screens. The HD encodes use the same 956 frames, with mild luma
sharpening and a single resize from the tracked source crop. Desktop uses
2400 × 1080 and portrait stacks two 1032 × 1080 crops. These are delivery
sizes, not the camera's native detail. Data Saver and playback errors use
the smaller original encodes. Scrolling keeps that player running in the middle of 24
moving tiles. The surrounding clips share one decoder. Add
`?wall=clean#gallery` for a wall without the wordmark. Reduced motion and
Data Saver start the opening paused.

Breakfast preparation and the human vs. robot match play at original speed. The wall also includes
teleoperation and different views of the same run. It does not measure policy
success. RoboGUI uses an archived screen and an offline scoring example.
The timing slider illustrates a scheduling rule. Hardware entries distinguish
available drivers, experimental adapters and examples requiring an adapter.

- `assets/media/manifest.json` lists the edits and video hashes. The build checks
  those hashes and the matching posters.
- `assets/robots/NOTICES.txt` contains model credits and license notices.
- Keep the author list and `ManiMux.pdf` in sync when updating the report.
- The previous homepage media remain at their existing URLs under `assets/`.
  The older `assets/media.json` describes those archived clips.
