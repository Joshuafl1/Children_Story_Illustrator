# Demo video script (3–5 minutes, for a non-specialist, no code)

Read the lines in `>` blockquotes **word for word**. Everything else is a stage direction — what to have on screen while you say it. No code should appear anywhere in this video.

---

### 1. The problem — 0:00–0:35
**Open:** `docs/images/evolution.jpg` (crop or cover panel 4, so only the first three "bad" panels show).

> "Picture books are one of the first ways children fall in love with reading. Parents, teachers and kids write their own stories all the time — but illustrating them is hard. AI image generators look like the obvious fix. Try it, though, and you get this: the hedgehog turns into a duck, the duck grows spines, and the hat that blew away in the story is still sitting on his head two pages later. These models redraw every character from scratch, on every single page."

### 2. What StoryBoard does — 0:35–1:00
**Open:** a title slide with the project name and a one-sentence pitch, then panel 4 of `docs/images/evolution.jpg`.

> "StoryBoard fixes that. It takes any children's story and turns it into a finished picture book, where every character looks like themselves on every page — and only changes when the story actually says so."

### 3. Live demo — 1:00–2:45
**Open:** a screen recording of the web app (`python -m storyboard.app --share`) or `notebooks/picture_book.ipynb` running in Colab. Record this ahead of time and speed up the generation wait.

While pasting the story and picking options:
> "Here's how it works for the person writing the story. You paste in your story — this one is *The Lantern Light* — pick an art style, decide whether you want the story's own words on the page or a simpler retelling for younger kids, choose a layout, and click Make My Picture Book."

While it generates (sped-up footage, voice-over continues):
> "Behind the scenes, it reads the story and plans every page, draws each character once as a reference image, then paints every page using those same references — so the characters stay themselves from the first page to the last."

When the result appears:
> "And here's the finished book."

### 4. Show the finished books — 2:45–3:45
**Open:** `docs/examples/The Lantern Light.pdf` and `docs/examples/Pip and the Red Hat.pdf`, full screen, paged through.

> "Mina, Leo and their cat Biscuit look the same in every picture. Pip loses his red hat partway through the story — you can see he's drawn without it, until he gets it back at the end. And the words on the page are clean and easy to read, set in a font designed specifically for beginning readers."

### 5. Why it matters + close — 3:45–4:15
**Open:** closing slide (optionally: the same page in two different art styles, side by side), then an end card with project name, team names and the repo link.

> "Anyone can now turn a story into a real picture book in minutes, in whatever style they choose, using free, open models that run on a single GPU. It's not perfect — objects in a scene sometimes get duplicated or swapped — but the characters finally stay themselves."

---

## Recording tips
- Record the app/notebook run ahead of time and cut the waiting; the finished books are the star, not the loading bars.
- Keep the voice-over close to natural speaking pace (~140–150 words/minute) — don't rush the verbatim lines.
- Export as MP4, save as `videos/demo.mp4`, and link it in the README.
